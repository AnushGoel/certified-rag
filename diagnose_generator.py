#!/usr/bin/env python3
"""
Why is the generator refusing everything?

    python src/diagnose_generator.py --out /content/drive/MyDrive/rag-smoke

Three hypotheses have already failed: shortening the answer target, moving
the citation to the end, and giving answers a shared opening token. Each was
a guess. This looks at the actual tensors instead.

It answers five questions, in the order that narrows the search fastest:

  1. What do the training examples actually look like after templating?
  2. Does the prompt overflow max_seq_length, so training saw a truncated
     context that generation does not?
  3. What is the model's probability of the refusal token at position zero,
     versus the answer prefix?
  4. Does it still refuse when the gold passage is demonstrably present?
  5. What does it generate under sampling rather than greedy decoding?

Question 3 is the decisive one. If the refusal has most of the first-token
mass, greedy decoding will take it no matter how well answering was learned.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Find run_rag.py whether this file sits at the repo root or in src/.
_here = Path(__file__).resolve()
for _candidate in (_here.parent, *_here.parents[:3]):
    if (_candidate / "run_rag.py").exists():
        sys.path.insert(0, str(_candidate))
        break
import run_rag as rr  # noqa: E402


def banner(n: int, text: str) -> None:
    print(f"\n{'=' * 72}\n  {n}. {text}\n{'=' * 72}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    cfg = json.loads(json.dumps(rr.CFG))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        rr.apply_profile(cfg, torch.cuda.get_device_properties(0).total_memory / 1024 ** 3)
    g = cfg["generator"]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g["model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ---------------------------------------------------------------- 1
    banner(1, "Training examples as the model saw them")

    chunks = pd.read_parquet(out / "data" / "chunks.parquet")
    queries = pd.read_parquet(out / "data" / "queries.parquet")
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    qtext = dict(zip(queries.query_id, queries.text))
    pairs = rr.read_jsonl(out / "remine" / "train_pairs.jsonl")

    examples, n_ctx = [], g["passages"]
    for row in pairs:
        q = qtext.get(row["query_id"])
        pos = [c for c in row["positive_chunk_ids"] if c in text_of]
        neg = [c for c in row["negative_chunk_ids"] if c in text_of]
        if not q or not pos or len(neg) < 2:
            continue
        rng = rr.keyed_rng(cfg["seed"], "gen", row["query_id"])
        all_ids = chunks.chunk_id.to_numpy()

        def distractors(k):
            n_hard = min(int(round(k * g.get("hard_distractor_fraction", 1.0))), len(neg))
            hard = [neg[int(j)] for j in sorted(rng.choice(len(neg), n_hard, replace=False))]
            easy, guard = [], 0
            while len(easy) < k - n_hard and guard < 200:
                guard += 1
                c = str(all_ids[int(rng.integers(len(all_ids)))])
                if c not in pos and c not in hard and c not in easy:
                    easy.append(c)
            return hard + easy

        unans = rng.random() < g["unanswerable_fraction"]
        if unans:
            ctx = distractors(n_ctx); rng.shuffle(ctx)
            target = g["refusal_token"]
        else:
            slot = int(rng.integers(n_ctx))
            gold = pos[int(rng.integers(len(pos)))]
            others = distractors(n_ctx - 1); rng.shuffle(others)
            ctx = others[:slot] + [gold] + others[slot:]
            extract = " ".join(text_of[gold].split()[:g["answer_words"]])
            target = f"{g.get('answer_prefix', '')}{extract} [{slot + 1}]"
        block = "\n\n".join(f"[{i+1}] {text_of[c][:g['max_passage_chars']]}"
                            for i, c in enumerate(ctx))
        examples.append({
            "prompt": rr.PROMPT.format(refusal=g["refusal_token"],
                                       passages=block, question=q),
            "target": target, "unanswerable": bool(unans)})

    for e in examples[:3]:
        kind = "REFUSAL " if e["unanswerable"] else "ANSWER  "
        print(f"\n--- {kind} target ---")
        print(f"  {e['target'][:170]}")
    n_un = sum(e["unanswerable"] for e in examples)
    print(f"\n  {len(examples)} examples, {n_un} unanswerable "
          f"({100*n_un/max(len(examples),1):.0f}%)")

    # ---------------------------------------------------------------- 2
    banner(2, "Does the prompt overflow max_seq_length?")

    lens = []
    for e in examples[:200]:
        head = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        h = len(tok(head, add_special_tokens=False)["input_ids"])
        t = len(tok(e["target"] + tok.eos_token, add_special_tokens=False)["input_ids"])
        lens.append((h, t))
    h_arr = np.array([x[0] for x in lens])
    t_arr = np.array([x[1] for x in lens])
    total = h_arr + t_arr
    over = int((total > g["max_seq_length"]).sum())
    print(f"  prompt tokens     : mean {h_arr.mean():.0f}  p95 {np.percentile(h_arr,95):.0f}  max {h_arr.max()}")
    print(f"  target tokens     : mean {t_arr.mean():.0f}  max {t_arr.max()}")
    print(f"  max_seq_length    : {g['max_seq_length']}")
    print(f"  examples over cap : {over}/{len(lens)}")
    if over:
        print("  >> TRUNCATION. Training saw a left-cut prompt that generation does")
        print("  >> not, including the instruction header. Raise max_seq_length or")
        print("  >> shorten max_passage_chars.")
    else:
        print("  >> no truncation; train and generate see the same context")

    # ---------------------------------------------------------------- 3
    banner(3, "First-token probability mass (the decisive test)")

    model = AutoModelForCausalLM.from_pretrained(
        g["model"], dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    lora = out / "generator" / "lora"
    if lora.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(lora))
    model.eval()

    refusal_id = tok(g["refusal_token"], add_special_tokens=False)["input_ids"][0]
    prefix_txt = g.get("answer_prefix") or "Answer"
    answer_id = tok(prefix_txt.strip(), add_special_tokens=False)["input_ids"][0]
    print(f"  refusal first token : {refusal_id} {tok.decode([refusal_id])!r}")
    print(f"  answer  first token : {answer_id} {tok.decode([answer_id])!r}")

    rows = []
    with torch.no_grad():
        for e in examples[:args.n]:
            msg = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
                                          tokenize=False, add_generation_prompt=True)
            enc = tok(msg, return_tensors="pt", truncation=True,
                      max_length=2048, add_special_tokens=False).to(dev)
            logits = model(**enc).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            top = torch.topk(probs, 5)
            rows.append({
                "kind": "unanswerable" if e["unanswerable"] else "answerable",
                "P(refusal)": round(float(probs[refusal_id]), 4),
                "P(answer)": round(float(probs[answer_id]), 4),
                "argmax": tok.decode([int(top.indices[0])]),
                "top5": " | ".join(f"{tok.decode([int(i)])!r}:{float(p):.2f}"
                                   for i, p in zip(top.indices, top.values)),
            })
    df = pd.DataFrame(rows)
    print()
    print(df[["kind", "P(refusal)", "P(answer)", "argmax"]].to_string(index=False))
    print("\n  top-5 candidates at position zero:")
    for r in rows:
        print(f"    {r['kind']:13s} {r['top5']}")
    ans_m = df[df.kind == "answerable"]["P(refusal)"].mean()
    un_m = df[df.kind == "unanswerable"]["P(refusal)"].mean()
    print(f"\n  mean P(refusal): answerable {ans_m:.3f} | unanswerable {un_m:.3f}"
          f" | separation {un_m - ans_m:+.3f}")
    if ans_m > 0.5:
        print("  >> Refusal owns position zero even when the answer is present.")
        print("  >> Greedy decoding cannot escape it, whatever was learned.")
    elif un_m - ans_m < 0.15:
        print("  >> Weak separation: the model is not distinguishing supported")
        print("  >> from unsupported contexts.")
    else:
        print("  >> Healthy: answerable prompts favour answering, and the two")
        print("  >> conditions separate.")

    # ---------------------------------------------------------------- 4
    banner(4, "Does it refuse when the gold passage is certainly present?")

    answerable = [e for e in examples if not e["unanswerable"]][:args.n]
    msgs = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
                                    tokenize=False, add_generation_prompt=True)
            for e in answerable]
    enc = tok(msgs, return_tensors="pt", padding=True, truncation=True,
              max_length=2048, add_special_tokens=False).to(dev)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=48, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    refused = 0
    for e, seq in zip(answerable, gen):
        ans = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        is_ref = rr.is_refusal(ans, g["refusal_token"])
        refused += is_ref
        print(f"  {'REFUSE' if is_ref else 'ANSWER'}  {ans[:95]!r}")
        print(f"          gold target was: {e['target'][:80]!r}")
    print(f"\n  refused {refused}/{len(answerable)} with the gold passage present")

    # ---------------------------------------------------------------- 5
    banner(5, "Sampling instead of greedy")

    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=48, do_sample=True,
                             temperature=0.7, top_p=0.9,
                             pad_token_id=tok.pad_token_id)
    refused_s = 0
    for seq in gen:
        ans = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        is_ref = rr.is_refusal(ans, g["refusal_token"])
        refused_s += is_ref
        print(f"  {'REFUSE' if is_ref else 'ANSWER'}  {ans[:95]!r}")
    print(f"\n  refused {refused_s}/{len(answerable)} under sampling "
          f"(greedy refused {refused}/{len(answerable)})")
    if refused_s < refused:
        print("  >> Sampling escapes it, so answering WAS learned - the refusal")
        print("  >> simply owns the argmax. This is a decoding problem.")

    # ---------------------------------------------------------------- 6
    banner(6, "Batched vs unbatched generation (the contradiction)")
    print("  Section 3 reads logits from ONE unpadded sequence. Section 4 and")
    print("  step 9 generate from a LEFT-PADDED BATCH. If those disagree on")
    print("  the same prompt, every refusal number in the project is a")
    print("  batching artefact rather than model behaviour.\n")

    one_by_one = []
    with torch.no_grad():
        for e in answerable:
            msg = tok.apply_chat_template(
                [{"role": "user", "content": e["prompt"]}],
                tokenize=False, add_generation_prompt=True)
            enc1 = tok(msg, return_tensors="pt", truncation=True,
                       max_length=2048,
                       add_special_tokens=False).to(dev)   # no padding at all
            out1 = model.generate(**enc1, max_new_tokens=48, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
            ans = tok.decode(out1[0][enc1["input_ids"].shape[1]:],
                             skip_special_tokens=True).strip()
            one_by_one.append(ans)

    ref_single = sum(rr.is_refusal(a, g["refusal_token"]) for a in one_by_one)
    for a in one_by_one:
        print(f"  {'REFUSE' if rr.is_refusal(a, g['refusal_token']) else 'ANSWER'} "
              f" {a[:92]!r}")
    print(f"\n  unbatched refused {ref_single}/{len(answerable)}")
    print(f"  batched   refused {refused}/{len(answerable)}")
    if ref_single < refused:
        print("\n  >> BATCHING ARTEFACT. Left-padded batched generation refuses")
        print("  >> more than the same prompts run singly. The model learned to")
        print("  >> answer; the batch is corrupting it. Check that generate()")
        print("  >> derives position_ids from the attention mask, or generate")
        print("  >> with batch_size 1.")
    elif ref_single == refused:
        print("\n  >> Not batching: single and batched agree, so the refusal")
        print("  >> is genuine model behaviour under greedy decoding.")

    print(f"\n{'=' * 72}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
