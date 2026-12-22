# Phase 2 Dense Retrieval: Evaluation Blocked

## Dataset and model

- Requested knowledge base: 10,000 images from the local Phase 1 `kb_train_ids.json`.
- Requested validation queries: 100 images from the local Phase 1 `val_ids.json`.
- Encoder configuration: SigLIP-B/16 (`google/siglip-base-patch16-224`), 768-dimensional embeddings.
- Planned retrieval: exact NumPy cosine similarity over L2-normalized embeddings.
- The final evaluation split and Phase 1 split files were not accessed or modified.

## Archive verification

Downloaded the official [g1-v1.2 embeddings archive](https://github.com/cerine25/rag-image-final/releases/download/g1-v1.2/g1-v1.2-embeddings.zip). Its SHA-256,
`7b1b068644c55b57cd331afc2e8384f0d1293fa04d1efd25f6dbc8bc345d83dd`, matches
the published checksum. After inspecting the ZIP, only these four files were
restored:

- `kb_img.npy`
- `ids_kb.npy`
- `val_img.npy`
- `ids_val.npy`

The KB embeddings are `(10000, 768)` and the validation embeddings are
`(100, 768)`. Both are finite `float32`; maximum absolute deviation of an L2
norm from 1 is `1.1920929e-07`. The archive's two ID arrays each have the
expected count, have no duplicate IDs, and are mutually disjoint.

## Blocking split mismatch

The official archive does not correspond to the Phase 1 splits in this
workspace. Only **822 of 10,000** archive KB IDs match
`kb_train_ids.json`, and **0 of 100** archive validation IDs match
`val_ids.json`. The corresponding local annotation mappings contain only those
same 822 KB IDs and none of the archive validation IDs.

The vectors therefore cannot be safely aligned to the requested Phase 1
images or annotation-based relevance labels. The evaluator stopped before
retrieval; it did not substitute archive IDs or infer relevance labels.

## Results

No top-K retrieval was executed. Recall@1/5/10, MRR, and latency are **not
available**. The CSV is intentionally header-only (zero retrieval rows), not
an evaluation result.

## Required to proceed

Provide compatible SigLIP-B/16 `kb_img.npy` / `ids_kb.npy` and
`val_img.npy` / `ids_val.npy` artifacts aligned to the exact Phase 1 split IDs,
or approve a different matching set of splits and annotations. No embeddings
were regenerated. No RGB images were restored or loaded.

The reproducible validation command is:

```powershell
python scripts/evaluate_phase2_dense.py --archive g1-v1.2-embeddings.zip
```

It verifies checksum (when `--archive` is provided), vector integrity, and ID
alignment before producing evaluation metrics.
