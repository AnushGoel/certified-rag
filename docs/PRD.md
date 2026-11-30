# Product requirements

## Problem

A retrieval-augmented question answering system answers whatever it is asked,
including questions its corpus cannot support. The generator stays fluent
either way, so an unsupported answer closely resembles a correct one to a
reader who cannot check it.

Where a person acts on the output — finance, operations, clinical triage —
that failure is worse than returning nothing. The system is confidently wrong
and gives no signal that it is.

## What this builds

A RAG pipeline over financial discussion text that produces one of two
outputs:

- an answer grounded in retrieved passages, citing them, or
- an explicit refusal when the evidence will not support one

and reports **how often it gets that choice wrong in both directions**.

## Goals

| # | Goal | Measured by |
|---|---|---|
| G1 | Answer financial questions from a fixed corpus | nDCG@10, Recall@20, groundedness |
| G2 | Decline when evidence is absent | refusal rate split by whether support was retrieved |
| G3 | Bound the error rate among answered queries | empirical risk vs target α on a held-out split |
| G4 | Quantify confident-but-unsupported output | false-positive rate on queries unanswerable by construction |
| G5 | Attribute gains to specific components | ablation ladder with confidence intervals |
| G6 | Be reproducible by a reader with no GPU | notebook renders in <60 s from committed files |

## Non-goals

- **Beating a leaderboard.** A 33M–109M encoder on a 5-hour budget will not
  top FiQA. The contribution is the abstention analysis.
- **Open-domain QA.** The corpus is fixed. No web search, no live retrieval.
- **Production serving.** No latency budget, no concurrency, no API.
- **Multi-hop reasoning.** Single-pass retrieval only.

## Users

**Primary — the grader.** Opens one notebook, runs all cells, sees the
argument. Must not need a GPU, a token, or the network.

**Secondary — a reviewer reading the repository.** Wants to know what was
built, why those choices, and where it fails. Served by `docs/` and the
failure analysis.

**Tertiary — future me.** Wants to re-run a step six months from now and get
the same number. Served by the step contract and seeded sampling.

## Requirements

### Functional

| ID | Requirement |
|---|---|
| F1 | Ingest a BEIR-format corpus and judgments without manual annotation |
| F2 | Chunk passages in the retriever's own token space |
| F3 | Retrieve by sparse, dense, and fused methods independently |
| F4 | Rerank candidates with a cross-encoder |
| F5 | Generate an answer with a citation, or a refusal token |
| F6 | Fit an abstention threshold on data disjoint from the evaluation set |
| F7 | Categorise every outcome into one of four failure modes |
| F8 | Export a results bundle small enough to commit to git |

### Non-functional

| ID | Requirement | Why |
|---|---|---|
| N1 | Every step resumable after an interrupted session | Colab terminates when a laptop closes; background execution is Pro+ only |
| N2 | No step exceeds ~90 minutes | A session that must survive unattended is a session that will not |
| N3 | Total GPU budget ≤ 15 compute units | What the project has |
| N4 | Report notebook runs with no GPU, token, or network | The grader's environment is unknown |
| N5 | Sampling is reproducible regardless of iteration order | Results must survive a refactor |
| N6 | A failed step must never leave consumable output | Silent corruption costs more than a crash |

## Success criteria

The project succeeds if the notebook answers these three questions with
evidence, **whatever the answers turn out to be**:

1. Does training the retriever help on this corpus, and if not, why not?
2. What does each component contribute, and which gaps are inside the noise?
3. What does the system do when it has nothing useful to say?

A negative result on (1) is an acceptable outcome. A number without a
confidence interval is not.

## Out of scope but acknowledged

**Statistical power.** 648 test queries at ~2.6 relevant passages each means
several ladder rungs will not separate. The report states which rather than
reporting point estimates alone.

**The null control is out of domain.** NFCorpus queries are unanswerable *and*
biomedical. They establish a floor, not a tight bound — an in-domain
unanswerable query is harder to refuse.
