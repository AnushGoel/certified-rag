# Dataset

## Source

**FiQA-2018** (Maia et al., 2018), accessed through the **BEIR** benchmark
(Thakur et al., 2021). Financial opinion question answering, built from the
StackExchange Investment community, 2009–2017.

Downloaded as the canonical BEIR zip rather than through `datasets`: the zip
is plain JSONL and TSV with no loading script, so it does not break when the
`datasets` library changes its loader API.

```
https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip
```

## As distributed

| | |
|---|---|
| Documents | 57,638 |
| Queries | 6,648 — train 5,500 / dev 500 / test 648 |
| Relevance judgments | 17,110 total; 1,706 on the test split |
| Relevant documents per test query | 2.63 mean |
| Mean query length | 61.7 characters |
| Mean document length | ~133 words |
| Judged share of corpus | ~3% |
| Licence | CC BY-SA 4.0 (BEIR distribution) |

The sparsity matters. With 3% of the corpus judged, an unlabelled document
that looks relevant probably *is* relevant — which is why negative mining
skips the top hits (see DESIGN.md D4).

## After preprocessing

Measured on the full run, not an estimate:

| | |
|---|---|
| Chunks | 78,423 |
| Chunks per document | 1.361 |
| Documents emitting exactly one chunk | 77.6% |
| Chunk length, tokens | mean 134.0, median 130, p95 200, max 229 |
| Shortest chunk | 4 tokens |
| Training pairs | 5,497 |
| Positives per training query | mean 4.12, median 3, p95 11, **max 60** |
| Negatives per training query | 16 |

Three observations worth carrying into the analysis:

**Max 229 tokens, not 200.** Confirms the tail-merge rule is firing — a
180-token stride plus an absorbed tail under 50.

**Minimum 4 tokens.** That is a genuinely 4-token *document*; a single-window
document has nothing to merge into. It is left in deliberately. Filtering it
would make the corpus differ from BEIR's, and the nDCG would stop being
comparable to published baselines.

**One query has 60 positives.** Against a mean of 4.12 and p95 of 11. Left
uncapped it contributes 60 training pairs and distorts the sampling
distribution, so training caps positives per query at 6.

## Schema

```mermaid
erDiagram
  CHUNKS ||--o{ TRAIN_PAIRS : "positive / negative"
  QUERIES ||--o{ TRAIN_PAIRS : "anchor"
  QUERIES ||--o{ QRELS : "judged"
  CHUNKS }o--|| DOCUMENTS : "derived from"
  QRELS }o--|| DOCUMENTS : "relevance is per document"
  QUERIES ||--o{ RUNS : "retrieved for"
  CHUNKS ||--o{ RUNS : "retrieved"
  RUNS ||--o{ GENERATIONS : "top 5 become context"

  CHUNKS { string chunk_id PK string doc_id FK int chunk_index string title string text int n_tokens }
  QUERIES { string query_id PK string text string split }
  QRELS { string query_id FK string doc_id FK int score string split }
  TRAIN_PAIRS { string query_id FK list positive_chunk_ids list negative_chunk_ids }
  RUNS { string query_id FK string system int rank string chunk_id FK float score bool relevant }
  GENERATIONS { string query_id FK string answer list chunk_ids float top_score bool self_refused bool any_relevant }
```

`chunk_id` is `{doc_id}#{index}`, so the document is always recoverable from
the chunk. **Relevance is judged per document**, which is why evaluation
deduplicates chunks to documents before scoring — counting chunk hits would
inflate results on exactly the 22% of documents that split.

## Files written by step 1

| File | Rows | Purpose |
|---|---|---|
| `chunks.parquet` | 78,423 | the retrieval corpus |
| `queries.parquet` | 6,648 | with split labels |
| `qrels.parquet` | 17,110 | relevance judgments |
| `train_pairs.jsonl` | 5,497 | one row per training query |
| `null_control.jsonl` | 200 | unanswerable by construction |
| `stats.json` | — | everything in the tables above |

Pairs store **chunk IDs, not text**. Step 2 joins against `chunks.parquet`.
The file stays small and auditable, and a text change cannot silently
desynchronise from the pairs.

## The null control

FiQA contains no unanswerable queries, so one is constructed: 200 queries
sampled from **NFCorpus** — a biomedical BEIR dataset — and issued against the
financial corpus.

These are unanswerable by construction. The share the system answers anyway is
its false-positive floor: the rate at which it produces confident output with
no supporting evidence whatsoever.

**Stated limitation.** NFCorpus queries are unanswerable *and* out of domain,
so they are easy to refuse. They establish a floor, not a tight bound. An
in-domain unanswerable query — a plausible financial question the corpus
happens not to cover — is harder, so the true false-positive rate is likely
higher than reported.

## Preprocessing steps

1. Normalise whitespace, strip residual markup
2. Concatenate title and body
3. Tokenise with the retriever's tokenizer
4. Window at 200 tokens, stride 180; merge a final window under 50 tokens into
   its predecessor
5. Drop chunks under 20 characters
6. Build positive pairs from `score > 0` judgments
7. Mine negatives with BM25, excluding every chunk of every judged document
   and skipping the top 3 hits
8. Drop judgments pointing at documents absent from the corpus

Step 1 validates its own output before writing a marker: chunk IDs unique, no
empty text, every positive present in the corpus, and positives disjoint from
negatives for every query.

## References

Maia, M., Handschuh, S., Freitas, A., Davis, B., McDermott, R., Zarrouk, M., &
Balahur, A. (2018). WWW'18 open challenge: Financial opinion mining and
question answering. *Companion Proceedings of the Web Conference 2018*,
1941–1942.

Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021).
BEIR: A heterogeneous benchmark for zero-shot evaluation of information
retrieval models. *NeurIPS Datasets and Benchmarks*.
