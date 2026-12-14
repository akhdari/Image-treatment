# Phase 2 Dense Retrieval Acceptance

## Dataset policy

- Knowledge base: the 10,000 IDs in the Phase 1 `kb_train_ids.json`.
- Validation: the 100 IDs in the Phase 1 `val_ids.json`.
- The final evaluation split remains reserved and was not accessed.
- Phase 1 split files were not modified.

## Implemented and tested

- SigLIP base patch16/224, 768-dimensional dense retrieval with NumPy cosine similarity.
- A validation evaluator that checks embedding dimensions, finite values, L2 normalization, unique IDs, split alignment, and KB/validation disjointness before retrieval.
- Results/report output paths and a checksum verification option.
- The full existing automated test suite passed: 14 tests.
- Evaluator syntax compilation passed.

## Verified using the official g1-v1.2 archive

- Downloaded `g1-v1.2-embeddings.zip` from the official release.
- SHA-256 matched the published checksum: `7b1b068644c55b57cd331afc2e8384f0d1293fa04d1efd25f6dbc8bc345d83dd`.
- Inspected the archive before extraction and restored only `kb_img.npy`, `ids_kb.npy`, `val_img.npy`, and `ids_val.npy` for SigLIP-B/16.
- KB vectors have shape `(10000, 768)`; validation vectors have shape `(100, 768)`. Both are finite `float32` vectors; maximum absolute L2 norm error is `1.1920929e-07`.
- Each archive ID array has the expected count and unique IDs. The archive's KB and validation IDs are disjoint.
- The local Phase 1 KB and validation split IDs are also disjoint.
- No RGB images were extracted or loaded.

## Blocker: archive IDs do not match this workspace's Phase 1 splits

The archive contains different 10,000-image KB and 100-image validation subsets
than the Phase 1 split files in this workspace:

| Comparison | Matching IDs |
|---|---:|
| Archive KB IDs vs. Phase 1 `kb_train_ids.json` | 822 / 10,000 |
| Archive validation IDs vs. Phase 1 `val_ids.json` | 0 / 100 |
| Archive IDs found in corresponding Phase 1 annotations | KB: 822 / 10,000; validation: 0 / 100 |

Consequently, the vectors cannot be aligned to the requested Phase 1 query IDs
or relevance annotations. The evaluator correctly stops before retrieval rather
than silently evaluating a different dataset or associating vectors with
incorrect image IDs. No retrieval queries, top-K rankings, or evaluation
metrics were produced.

## Not yet verified

- Real retrieval or Recall@1/5/10, Precision@1/5/10, MRR, and per-query latency
  for the requested Phase 1 splits.
- Image-file existence or visual inspection; the optional RGB archive was not
  restored.

## Remaining blocker

Provide SigLIP-B/16 image embeddings and aligned ID arrays for the exact local
Phase 1 `kb_train_ids.json` and `val_ids.json` IDs, or explicitly approve a
matching replacement set of split IDs and annotations. The available official
archive is not compatible with the current Phase 1 split files. Embeddings
were not regenerated, and no Phase 1 files were changed.

See `reports/phase2_dense_retrieval_report.md` for the recorded integrity check
and `reports/phase2_dense_retrieval_metrics.json` for machine-readable status.
