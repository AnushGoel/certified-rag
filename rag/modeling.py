"""
Encoders and collators.

Two details in this file caused real failures and are worth reading before
changing anything.

Pooling
-------
bge models pool the CLS token and L2-normalise. Mean pooling returns a vector
of roughly the right shape and magnitude, the loss curve looks entirely
normal, and retrieval quality collapses to near-untrained. There is no error
and no warning.

Padding side
------------
A causal LM trained with LEFT padding and no explicit `position_ids` gets the
wrong rotary positions. `modeling_qwen2.py` does:

    if cache_position is None:
        cache_position = torch.arange(0, inputs_embeds.shape[1])
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)      # attention_mask unused

so a sequence padded by k has its real tokens at positions k..n instead of
0..n-k, and k differs per example. Meanwhile `generate()` *does* derive
positions from the attention mask, so training and inference disagree.

The symptom was specific and misleading: a generator trained to either answer
or refuse learned to refuse unconditionally. Locating a cited passage by
position is impossible under corrupted positions; emitting a fixed short
string is not. The model learned the only thing that remained learnable.

Train with RIGHT padding. Generate with LEFT padding. `padded_batch` enforces
it and `assert_positions_are_correct` checks it.
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["BiEncoder", "padded_batch", "assert_positions_are_correct",
           "mask_prompt_labels"]


class BiEncoder:
    """CLS pooling then L2 normalisation, as bge was trained."""

    def __init__(self, name_or_path: str, device: str,
                 checkpointing: bool = False) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.F = torch, F
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path).to(device)
        if checkpointing:
            # Recompute activations in the backward pass instead of storing
            # them: ~30% more compute for ~70% less activation memory. Batch
            # size IS the in-batch negative count, so it is the last thing
            # that should shrink when memory runs short.
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        self.device = device

    def __call__(self, **inputs):
        # Pass the tokenizer's output through untouched. BERT-family
        # tokenizers emit token_type_ids; others do not. A fixed signature
        # raises on the first encode.
        out = self.model(**inputs)
        return self.F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)

    def encode(self, texts: list[str], prefix: str, max_len: int,
               batch: int, amp: bool = True, desc: str = ""):
        import time

        import numpy as np
        torch = self.torch
        self.model.eval()
        parts, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok([prefix + t for t in texts[i:i + batch]],
                               padding=True, truncation=True,
                               max_length=max_len, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=amp and self.device == "cuda"):
                    parts.append(self(**enc).float().cpu().numpy())
        if desc:
            from rag.common import log
            log("  encoded %d %s in %.0fs", len(texts), desc, time.time() - t0)
        return np.concatenate(parts).astype(np.float32)


# --------------------------------------------------------------------------
# collation
# --------------------------------------------------------------------------

def mask_prompt_labels(prompt_ids: Sequence[int], target_ids: Sequence[int]
                       ) -> tuple[list[int], list[int]]:
    """
    Build (input_ids, labels) with the loss restricted to the target.

    The prompt is context the model conditions on, not text it should learn
    to reproduce. HuggingFace shifts internally, so `labels[i]` is the target
    at position i and the model predicts it from position i-1.
    """
    ids = list(prompt_ids) + list(target_ids)
    labels = [-100] * len(prompt_ids) + list(target_ids)
    return ids, labels


def padded_batch(sequences: list[list[int]], labels: list[list[int]],
                 pad_id: int, side: str = "right") -> dict:
    """
    Pad a batch, defaulting to the right.

    Right padding keeps every real token at the position it would occupy
    unpadded, which is what a model computing `position_ids = arange(len)`
    requires. Left padding silently shifts them by a per-example offset.

    `side="left"` exists for generation, where the last real token must be
    last in the tensor and `generate()` derives positions from the mask.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    width = max(len(s) for s in sequences)
    ids, lab, att = [], [], []
    for s, l in zip(sequences, labels):
        pad = width - len(s)
        if side == "right":
            ids.append(list(s) + [pad_id] * pad)
            lab.append(list(l) + [-100] * pad)
            att.append([1] * len(s) + [0] * pad)
        else:
            ids.append([pad_id] * pad + list(s))
            lab.append([-100] * pad + list(l))
            att.append([0] * pad + [1] * len(s))
    import torch
    return {"input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(att),
            "labels": torch.tensor(lab)}


def assert_positions_are_correct(batch: dict) -> None:
    """
    Check that real tokens occupy the positions a default `arange` assigns.

    With right padding every sequence starts at index 0, so implicit
    positions are correct for all of them. With left padding they are not,
    and the damage is invisible: the loss falls, the gradients flow, and the
    model quietly learns whatever survives positional corruption.

    Called once per training run rather than per batch - it is a guard
    against a regression, not a hot-path check.
    """
    att = batch["attention_mask"]
    first_real = att.argmax(dim=1)
    if int(first_real.max()) != 0:
        raise AssertionError(
            "left padding detected in a training batch. Real tokens begin at "
            f"index {int(first_real.max())} for at least one example, so RoPE "
            "positions are offset by that amount while generate() computes "
            "them correctly from the mask. Use side='right' for training."
        )
