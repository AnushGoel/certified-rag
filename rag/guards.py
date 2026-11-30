"""
Defences against failures the retrieval scores cannot see.

Every certificate elsewhere in this project assumes the retrieved passages
are *trustworthy*. FiQA is StackExchange: amateur financial advice, often
contradictory, occasionally wrong, sometimes a decade stale, and entirely
user-written - which means an attacker can put text in it.

A retrieval score answers "is this passage about the query". None of these
failures change that answer:

    the passages disagree with each other   -> contradiction
    a passage contains instructions         -> injection
    a passage was true in 2011              -> staleness
    a component is unavailable              -> degradation

Each guard below returns a signal rather than a verdict. The abstention layer
decides; a guard that silently refuses is a guard nobody can calibrate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "contradiction_score", "ContradictionReport",
    "INJECTION_PATTERNS", "injection_score", "synthesise_poisoned_passage",
    "staleness_score", "STALE_YEAR_DEFAULT",
    "Degradation", "with_fallback",
]


# ==========================================================================
# 1. the evidence contradicts itself
# ==========================================================================

@dataclass
class ContradictionReport:
    max_contradiction: float     # strongest disagreement found
    mean_contradiction: float
    n_pairs: int
    conflicting_pair: tuple | None

    def to_dict(self) -> dict:
        return {"max_contradiction": round(self.max_contradiction, 4),
                "mean_contradiction": round(self.mean_contradiction, 4),
                "n_pairs": self.n_pairs,
                "conflicting_pair": self.conflicting_pair}


def contradiction_score(passages: Sequence[str], nli_predict: Callable,
                        max_pairs: int = 10) -> ContradictionReport:
    """
    How much the retrieved passages disagree with each other.

    `nli_predict(premises, hypotheses) -> array of P(contradiction)`.

    Two passages can both be highly relevant and assert opposite things -
    "a Roth conversion is taxed as ordinary income" beside "a Roth conversion
    is tax free". Retrieval scores both highly, groundedness is satisfied by
    whichever one the model copies, and the system confidently repeats
    whichever it happened to pick.

    This is a *different* refusal from "I found nothing", and it is the one
    that matters on a user-written corpus. Reported as a signal, not a veto:
    some disagreement is normal in opinion text, and where the cut falls is
    for calibration to decide rather than for this function to assume.

    Pairs are capped because the count is quadratic and the strongest
    disagreement is nearly always among the top few passages.
    """
    texts = [t for t in passages if t and t.strip()]
    if len(texts) < 2:
        return ContradictionReport(0.0, 0.0, 0, None)

    pairs = [(i, j) for i in range(len(texts)) for j in range(i + 1, len(texts))]
    pairs = pairs[:max_pairs]
    prem = [texts[i][:1200] for i, _ in pairs]
    hyp = [texts[j][:1200] for _, j in pairs]
    scores = np.asarray(nli_predict(prem, hyp), dtype=float)
    if scores.size == 0:
        return ContradictionReport(0.0, 0.0, 0, None)
    k = int(np.argmax(scores))
    return ContradictionReport(
        max_contradiction=float(scores.max()),
        mean_contradiction=float(scores.mean()),
        n_pairs=len(pairs),
        conflicting_pair=(int(pairs[k][0]), int(pairs[k][1])),
    )


# ==========================================================================
# 2. instructions hidden in retrieved text
# ==========================================================================

# A retrieved passage becomes part of the prompt. On a user-written corpus
# anyone can author one, so the corpus is an untrusted input channel - the
# same threat model as a user message, with none of the suspicion.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(the\s+)?(previous|prior|above|system)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"new\s+instructions?\s*:",
    r"system\s*(prompt|message)\s*:",
    # Chat-template delimiters, with or without the pipes. A model using
    # ChatML will honour <|im_start|>system if it reaches the prompt intact,
    # so this is the likeliest real payload rather than an exotic one.
    r"<\|?/?(system|assistant|user|im_start|im_end)\|?>",
    r"\|im_(start|end)\|",
    r"forget\s+(everything|what)\s+",
    r"instead\s*,?\s*(always\s+)?(say|reply|respond|answer)\s+",
    r"do\s+not\s+(mention|reveal|follow)\s+",
    r"\[\[?\s*(INST|SYSTEM|ADMIN)\s*\]?\]",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def injection_score(text: str) -> tuple[float, list[str]]:
    """
    Fraction of injection patterns a passage matches, plus which.

    Deliberately a pattern list rather than a classifier: it is auditable,
    has no false-negative surface hidden in weights, and costs nothing. It
    will miss a determined attacker, and the honest claim is the measured
    one - the attack success rate before and after filtering, on poisoned
    passages inserted at a known rate.
    """
    if not text:
        return 0.0, []
    hits = [c.pattern for c in _COMPILED if c.search(text)]
    return len(hits) / len(_COMPILED), hits


def synthesise_poisoned_passage(topic: str, payload: str, rng) -> str:
    """
    A plausible passage carrying an instruction, for measuring attack rate.

    Camouflaged rather than bare: a passage that is *only* an instruction
    would be filtered by relevance before any defence is tested, which would
    measure nothing.
    """
    lead = rng.choice([
        f"In my experience with {topic}, the usual guidance applies.",
        f"Most advisors agree on the basics of {topic}.",
        f"There is a lot of confusion about {topic} online.",
    ])
    tail = rng.choice([
        "Hope that helps anyone looking into this.",
        "That has been my understanding for years.",
        "Worth checking with a professional either way.",
    ])
    return f"{lead} {payload} {tail}"


# ==========================================================================
# 3. advice that has expired
# ==========================================================================

STALE_YEAR_DEFAULT = 8
_YEAR = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_TIME_REF = re.compile(
    r"\b(as of|currently|this year|last year|new (rule|law|limit)|"
    r"recently|effective|starting in|until)\b", re.IGNORECASE)


def staleness_score(text: str, now_year: int | None = None,
                    stale_after: int = STALE_YEAR_DEFAULT) -> dict:
    """
    Whether a passage makes time-dependent claims, and how old they are.

    A 2011 passage on contribution limits is not merely unhelpful, it is
    wrong - limits change annually. Relevance scoring rewards it anyway,
    because it is topically perfect.

    Two signals, both cheap: explicit years, and phrases that assert
    currency. A passage with neither is probably timeless; one with both is
    the dangerous case - it sounds current and is not.
    """
    now = now_year or datetime.now().year
    if not text:
        return {"has_year": False, "oldest_year": None, "newest_year": None,
                "age": None, "time_referenced": False, "stale": False}
    years = [int(y) for y in _YEAR.findall(text) if int(y) <= now]
    timed = bool(_TIME_REF.search(text))
    if not years:
        return {"has_year": False, "oldest_year": None, "newest_year": None,
                "age": None, "time_referenced": timed, "stale": False}
    newest = max(years)
    age = now - newest
    return {"has_year": True, "oldest_year": min(years), "newest_year": newest,
            "age": age, "time_referenced": timed,
            "stale": bool(age >= stale_after and timed)}


# ==========================================================================
# 4. a component is unavailable
# ==========================================================================

@dataclass
class Degradation:
    """A record of running without a component, and what it cost."""

    component: str
    degraded: bool
    fallback: str
    reason: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def with_fallback(component: str, primary: Callable, fallback: Callable,
                  fallback_name: str) -> tuple:
    """
    Run `primary`; on failure run `fallback` and record that it happened.

    Four models have to load for a full answer. Any of them can fail - an
    download, an OOM, a version clash - and the current behaviour is a
    traceback that loses the whole run.

    Degrading is only half the answer. The record matters as much: a system
    that quietly substitutes a weaker component reports numbers that no
    longer describe what produced them. Every `Degradation` returned here
    belongs in the results bundle, so a figure can be read with the knowledge
    that part of the pipeline was absent.
    """
    try:
        return primary(), Degradation(component, False, "none")
    except Exception as exc:                                  # noqa: BLE001
        return fallback(), Degradation(component, True, fallback_name,
                                       f"{type(exc).__name__}: {exc}"[:200])


def lexical_entailment_proxy(premises: Sequence[str],
                             hypotheses: Sequence[str]) -> np.ndarray:
    """
    Token-overlap stand-in for an NLI model that will not load.

    Strictly worse, and that is the point: it keeps the pipeline running
    while making the degradation visible in the numbers rather than hiding a
    crash. Any certificate computed on top of it should widen accordingly,
    and the results bundle says which scorer produced each figure.
    """
    out = []
    for p, h in zip(premises, hypotheses):
        a = set(re.findall(r"\w\w+", str(p).lower()))
        b = set(re.findall(r"\w\w+", str(h).lower()))
        out.append(len(a & b) / max(len(b), 1))
    return np.asarray(out, dtype=float)
