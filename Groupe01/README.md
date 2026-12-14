# RAG Image Captioning, Group G1: Phase 1 (data exploration and preprocessing)

Shared preprocessing for the comparative study of RAG techniques for image
captioning on MS COCO. Group G1 technique: Naive / Dense RAG.

**Authors:** Cerine, Nour (akhdari), Sarah (Gherbi), Maria (Saadi)

**Data and artifacts:** `artifacts/` (JSON/CSV/PNG) is in the public repository https://github.com/cerine25/rag-image-final. Embeddings and FAISS indexes are in the release `g1-v1.2` of that repository.

**Release `g1-v1.2`** — official test set: **1,000 images** (COCO val2017).

## Splits

| Split | Source | Size | Use |
|---|---|---|---|
| Knowledge base | COCO train2017 | 10,000 images, 50,000 captions | Retrieval index |
| Validation | COCO train2017 (disjoint from KB) | 100 images | Encoder / config selection |
| **Test (official)** | COCO val2017 | **1,000 images**, 5,000 reference captions | Final evaluation |

## Test sets

The Phase 2 dataset policy uses `experiments/test_1000_val2017/splits/test_1000.json`
as the sole test split (1,000 images, disjoint from the KB and validation split).

Selection of the encoder/configuration is done on the **validation** split only;
the official test is not used to select a configuration.

## Anti-leakage audit

    python scripts/check_leak_test1000.py      # ID + caption leakage for the 1,000 test
    python scripts/qc_test_1000.py             # full QC report for the 1,000 test

Verified for the official test: test(1000) ∩ KB = 0,
test(1000) ∩ validation = 0, and no test reference caption belongs to a KB
image. Captions are stored in separate files:
`kb_captions.jsonl` (indexed) vs `eval_refs_*.jsonl` (evaluation only).
QC reports: `artifacts/qc/qc_report.md` (frozen `g1-v1.1`, 40 checks, French labels;
English version: `reports/qc_report_g1-v1.1_en.md`) and
`experiments/test_1000_val2017/qc/qc_report_test_1000.md` (official test).

## Results on the official test (1,000 images)

Nearest-neighbour caption retrieval, CIDEr against the 5 references
(`experiments/test_1000_val2017/results/encoder_comparison_test_1000.csv`):

| Configuration | Recall@1 | MRR | CIDEr |
|---|---:|---:|---:|
| CLIP image-to-text | 0.952 | 0.970 | 0.575 |
| CLIP image-to-image | 0.943 | 0.965 | 0.498 |
| DINOv2 image-to-image | 0.965 | 0.978 | 0.531 |
| SigLIP image-to-image | 0.966 | 0.980 | 0.532 |
| SigLIP image-to-text | 0.973 | 0.985 | **0.639** |
| Random-caption baseline | | | 0.027 |

Note: SigLIP image-to-text was the validation winner (100 images, CIDEr 0.722) and is also the best of the five on the 1,000-image test (CIDEr 0.639). These figures use SigLIP text embeddings computed with `padding="max_length"` (64 tokens), as in notebook 04. An earlier version of this table (SigLIP image-to-text CIDEr 0.464, Recall@1 0.891, MRR 0.938, lowest of the five; CLIP image-to-text highest) came from SigLIP text embeddings recomputed with `scripts/recover_kb_embeddings.py`, which uses `padding=True`; we measured that this setting reproduces exactly those earlier figures. Which of the two text-embedding sets matches the SHA256 recorded in `artifacts/manifest.json` is not established. CLIP image-to-image (0.4984 vs 0.4978 earlier) and DINOv2 image-to-image (0.5309 vs 0.5333) also changed slightly; the cause of these small differences is not established. The technical report PDF (`reports/phase1_technical_report.pdf`, section 11.3) was recompiled after this correction and shows the corrected figures (Table 10). The encoder was selected on validation and was not re-selected on the test set. Details: `RELEASE_NOTES.md`.

## Repository structure

- `00`-`09_*.ipynb`: pipeline (annotations, splits, images, preprocessing,
  dedup, captions and metadata, DETR detection, embeddings and index, EDA,
  config selection, QC, freeze, retrieval demo)
- `artifacts/`: frozen `g1-v1.1` release (splits, audit, EDA with 11 figures, tables, QC, manifest)
- `experiments/test_1000_val2017/`: official 1,000-image test (split, references,
  metadata, QC, encoder comparison)
- `scripts/`: 1,000-image pipeline, encoder comparison, leakage check, QC, release packaging
- `reports/`, `docs/`: technical report, leakage audit, dataset card,
  preprocessing documentation
- `RELEASE_AND_PR_GUIDE.md`: how to publish the data release and submit the Pull Request

## Reproduction

Python 3.12–3.13 is supported (the frozen release was built with 3.13.7).

Linux / macOS / Google Colab:

    python -m venv .venv
    source .venv/bin/activate
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\activate
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

Run the notebooks in numeric order, then for the 1,000-image test:

    python scripts/run_test_1000.py

Images, embeddings and FAISS indexes are **not stored in Git** (size).
Either regenerate them with the notebooks (`01b`, `02`, `04`) and scripts above, or
download the prebuilt data from the GitHub Release `g1-v1.2`
(see `RELEASE_AND_PR_GUIDE.md`; SHA-256 checksums are attached to the release).

Prebuilt data (Windows PowerShell), from the repository root:

    Get-FileHash g1-v1.2-embeddings.zip -Algorithm SHA256
    Get-FileHash g1-v1.2-faiss-indexes.zip -Algorithm SHA256
    Get-FileHash g1-v1.2-test1000-embeddings.zip -Algorithm SHA256
    # compare each hash with SHA256SUMS.txt attached to the g1-v1.2 release
    Expand-Archive -Path g1-v1.2-embeddings.zip -DestinationPath .
    Expand-Archive -Path g1-v1.2-faiss-indexes.zip -DestinationPath .
    Expand-Archive -Path g1-v1.2-test1000-embeddings.zip -DestinationPath .

See also `PHASE1_REPRODUCTION_GUIDE.md` and `docs/DATASET_CARD.md`.

## Phase 2 dense visual retrieval

The primary visual encoder remains SigLIP base patch16/224 (768 dimensions).
Phase 2 uses NumPy exact cosine search for the 10,000-image knowledge base;
it does not require FAISS or a vector database.

**Dataset policy:** Knowledge-base IDs come from `kb_train_ids.json`, development
metrics use `val_ids.json`, and only the 1,000-image `test_ids_1000.json` split
may be used for final evaluation. The official test remains untouched until final
evaluation.

The implementation is in `dense_retrieval.py`:

- `DenseRetriever.from_artifacts("artifacts")` loads
  `artifacts/embeddings/siglip-b16/kb_img.npy` and `ids_kb.npy`.
- `VisualQueryBuilder` in `visual_query.py` is the Member 1 entry point.
  It validates and loads an RGB image, produces a normalized 768-D SigLIP
  embedding, constructs a `(1, 768)` query, and calls the existing retriever.
- `SigLIPQueryEmbedder` validates query images and produces L2-normalized
  768-dimensional SigLIP vectors using the same model as Phase 1.
- `build_query(path)` returns a `VisualQuery` with a contiguous `float32`
  embedding matrix shaped `(1, 768)`, ready for the existing retrieval API.
- `search_release(release, query, top_k=5)` calls
  `Release.search_images(...)` and preserves its `(scores, image_ids)` return
  format. Pass `query_id` when the query image has a known dataset ID so the
  existing self-retrieval guard can be applied.
- `DenseRetriever.retrieve(...)` returns structured top-K rows containing
  image IDs, resolved image paths, and cosine scores.
- `Release.search_images(...)` keeps its existing `(scores, image_ids)` API.
  It uses FAISS when available and otherwise falls back to NumPy retrieval.
- Query image generation uses the same RGB conversion, Hugging Face processor,
  feature extraction, and L2 normalization as the Phase 1 embedding script.
  The model is loaded lazily and reused by the embedder; model downloads are
  disabled by default (`local_files_only=True`).

Example:

```python
from rag_data import Release
from visual_query import VisualQueryBuilder

release = Release("artifacts", encoder="siglip-b16")
query_builder = VisualQueryBuilder()
embedding = query_builder.encode_image("path/to/query.jpg")
query = query_builder.build_query("path/to/query.jpg")
scores, image_ids = query_builder.retrieve(
    release,
    "path/to/query.jpg",
    top_k=5,
)
```

### Member 1 usage

`VisualQueryBuilder` provides the standalone visual-analysis interface:

```python
from visual_query import VisualQueryBuilder, precomputed_queries

builder = VisualQueryBuilder()
query = builder.build_query("path/to/query.jpg", image_id=123)
batch = builder.build_query_batch(["path/to/query.jpg"], image_ids=[123])
validation = precomputed_queries(release, "val")
scores, image_ids = builder.retrieve(release, "path/to/query.jpg", top_k=5)
```

External input is RGB-processed and encoded with SigLIP-B/16 into a normalized
`float32` `(1, 768)` vector. Precomputed validation vectors use
`release.image_embeddings("val")` and `release.ids("val")` without loading the
encoder. The legacy `"test"` alias is rejected; code must use `"test1000"` for
the official test only.

Run the focused component tests:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The validation-only real-data evaluator is `scripts/evaluate_phase2_dense.py`.
It verifies that embedding ID arrays exactly match the Phase 1 KB and validation
splits before retrieving or writing metrics:

```powershell
python scripts/evaluate_phase2_dense.py --archive g1-v1.2-embeddings.zip
```

The g1-v1.2 archive has the expected SigLIP dimensions and normalization, but
its bundled KB/validation IDs do not match the extracted Phase 1 split files in
this workspace. The evaluator therefore stops without computing retrieval
metrics until compatible vectors are provided. See
`docs/PHASE2_ACCEPTANCE.md` and `reports/phase2_dense_retrieval_report.md`.

## Contributors

Cerine Benmedghar, Nour El Houda Akhdari, Sarah Gherbi, Maria Saadi
