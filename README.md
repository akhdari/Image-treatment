# RAG Image Captioning, Group G1: Phase 1 (data exploration and preprocessing)

Shared preprocessing for the comparative study of RAG techniques for image
captioning on MS COCO. Group G1 technique: Naive / Dense RAG.

**Authors:** Cerine, Nour (akhdari), Sarah (Gherbi), Maria (Saadi)

**Official Phase 1 source:** the teacher's verified deliverable is bundled under
`official_phase1/Phase 1 livrable/` in `Groupe01_Colab_Transfer.zip`. Do not
substitute the older generated test split or another release for its IDs.

## Colab transfer

Upload `Groupe01_Colab_Transfer.zip` through the evaluation notebook's file
upload prompt. The archive has one top-level directory, `Groupe01/`; it extracts
to `/content/Groupe01`. The professor's source files are at
`/content/Groupe01/official_phase1/Phase 1 livrable/`, and the notebook sets
`GROUPE01_PHASE1_ROOT` to that path. The clean notebook is
`Groupe01/Groupe01_Official_Test_Evaluation_CLEAN.ipynb`. No Drive mount, Git
clone, or external project restore is used.

## Splits

| Split | Source | Size | Use |
|---|---|---|---|
| Knowledge base | COCO train2017 | 10,000 images, 50,000 captions | Retrieval index |
| Validation | COCO train2017 (disjoint from KB) | 100 images | Encoder / config selection |
| Professor's official test | COCO val2017; Phase 1 `splits/test_ids_1000.json` | 1,000 images, 5,000 reference captions | Final evaluation |

## Test sets

The only official final-evaluation IDs are in the teacher's
`official_phase1/Phase 1 livrable/splits/test_ids_1000.json`. The separate
`experiments/test_1000_val2017/` split is a legacy, locally generated
validation-split sample, not the professor's official split. It shares 200 IDs
with the official professor list; its saved metrics must not be reported as
official results.

Selection of the encoder/configuration is done on the **validation** split only;
the official test is not used to select a configuration.

## Anti-leakage audit

    python scripts/check_leak_test1000.py      # ID + caption leakage for the 1,000 test
    python scripts/qc_test_1000.py             # full QC report for the 1,000 test

The clean evaluation notebook verifies the professor's official split against
the KB and validates the corresponding references before evaluation. The
legacy experiment's QC report applies only to its locally generated sample,
not the professor's official test. Captions are stored in separate files:
`kb_captions.jsonl` (indexed) vs `eval_refs_*.jsonl` (evaluation only).
QC reports: `artifacts/qc/qc_report.md` (frozen `g1-v1.1`, 40 checks, French labels;
English version: `reports/qc_report_g1-v1.1_en.md`) and
`experiments/test_1000_val2017/qc/qc_report_test_1000.md` (legacy validation-split sample).

## Legacy validation-split results (not official professor-split results)

The table below records the existing locally generated `test_1000_val2017`
experiment only. Its IDs are not the professor's official test IDs, so none of
these values are official Phase 2 results.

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

These historical values and the associated embedding-comparison notes describe
only the legacy validation-split experiment. They are not results on the
professor's official split.

## Repository structure

- `00`-`09_*.ipynb`: pipeline (annotations, splits, images, preprocessing,
  dedup, captions and metadata, DETR detection, embeddings and index, EDA,
  config selection, QC, freeze, retrieval demo)
- `artifacts/`: frozen `g1-v1.1` release (splits, audit, EDA with 11 figures, tables, QC, manifest)
- `experiments/test_1000_val2017/`: legacy validation-split sample (not official
  professor-split results)
- `scripts/`: 1,000-image pipeline, encoder comparison, leakage check, QC, release packaging
- `reports/`, `docs/`: technical report, leakage audit, dataset card,
  preprocessing documentation
- `RELEASE_AND_PR_GUIDE.md`: how to publish the data release and submit the Pull Request

## Reproduction

For the official professor-split evaluation in Colab, follow **Colab transfer**
above. The notebook uses the precomputed SigLIP image embeddings and exact
NumPy retrieval; it does not regenerate embeddings or indexes, download COCO,
or install the full `requirements.txt`. The GPU check is informational for this
precomputed-embedding evaluation.

The local environment instructions below are for separate local experiments,
not the Colab evaluation:

Python 3.12–3.13 is supported (the frozen release was built with 3.13.7).

Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\activate
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

`scripts/run_test_1000.py` is an older experiment pipeline that prepares a
separate split and regenerates test embeddings. It is not the official
no-regeneration Colab workflow.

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
  `artifacts/embeddings/siglip-b16/kb_img.npy` and prefers the regenerated
  `kb_img_ids.npy`, with `ids_kb.npy` retained as a legacy fallback.
- `Release` accepts regenerated `kb_img.index` and `kb_txt.index` indexes
  alongside the legacy encoder-prefixed `.faiss` files. Loaded indexes are
  checked against their vector dimensions, counts, metric, and row order.
- KB text vectors require `kb_txt_caption_ids.npy`,
  `kb_txt_image_ids.npy`, and the verified
  `artifacts/official_siglip/tables/kb_captions.jsonl`; these
  mappings are validated rather than inferred from `kb_txt.npy`.
- For the professor's official test, use
  `Groupe01_Official_Test_Evaluation_CLEAN.ipynb` and the bundled Phase 1 IDs.
  The notebook writes to a new timestamped experiment directory and refuses to
  overwrite existing results.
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

## Regenerate official SigLIP-B/16 artifacts

> This is a separate regeneration procedure, not part of the Colab evaluation.
> The official notebook reuses the existing verified image embeddings. Do not
> run these commands for the no-regeneration evaluation.

The professor's Phase 1 archive supplies the official IDs, captions, references,
and metadata, but not image files, SigLIP embeddings, or indexes. The generator
uses only `google/siglip-base-patch16-224` and writes to the separate
`artifacts/official_siglip/` root; it does not reuse or replace the current
`artifacts/embeddings/siglip-b16/` files or existing experiment results.

Place the official COCO JPEGs at these paths, preserving their canonical
12-digit filenames:

- `data/raw/images/train2017/`: the 10,000 KB and 100 validation images.
- `data/raw/images/val2017/`: the 1,000 official test images.

Download only those official IDs (never the full COCO archives) with:

```powershell
python scripts/download_official_coco_images.py --dry-run
python scripts/download_official_coco_images.py `
  --phase1-root "C:\Users\admin\Image-treatment\_official_phase1_extract\Phase 1 livrable" `
  --workers 8
```

The downloader validates all three official ID files and their disjointness
before requesting images. It skips valid JPEGs, publishes verified downloads
atomically, and writes a per-image report to
`data/raw/images/official_coco_download_report.json`. Use `--retry-failed` to
retry only previously failed IDs; `--limit N` is available for a small smoke
download. Requests use the verified regional S3 path-style endpoint
`https://s3.us-east-1.amazonaws.com/images.cocodataset.org/{split}/{12-digit-id}.jpg`,
which serves the bucket behind COCO's image-host DNS alias without weakening
TLS verification.

Preflight all 11,100 files before loading the model or creating outputs:

```powershell
python scripts/regenerate_official_siglip.py --preflight-only
```

After preflight succeeds, generate the KB, captions, validation and test
vectors, mappings, and exact inner-product indexes:

```powershell
python scripts/regenerate_official_siglip.py `
  --phase1-root "C:\Users\admin\Image-treatment\_official_phase1_extract\Phase 1 livrable" `
  --train-image-dir "data\raw\images\train2017" `
  --val-image-dir "data\raw\images\val2017" `
  --output-root "artifacts\official_siglip" `
  --local-files-only
```

Image preprocessing follows Phase 1 (EXIF correction, RGB, max side 512,
JPEG quality 95); SigLIP then uses its Hugging Face processor. Text embeddings
use the official raw captions with the existing 64-token max-length convention.
The official `faiss_caption_indices` define caption-row IDs and parent-image
mappings. Per-batch checkpoints support resume. Existing vector outputs are
reused only with a matching manifest and row IDs; indexes are checked against
their vectors. Conflicting files cause an error rather than being overwritten.

Run the focused component tests:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

`scripts/evaluate_phase2_dense.py` is validation-only and explicitly records
`official_test_used: false`; it is not the official 1,000-image evaluator. Its
default report paths already contain results, so do not rerun it with defaults
when preserving those reports. See `docs/PHASE2_ACCEPTANCE.md` and
`reports/phase2_dense_retrieval_report.md`.

## Contributors

Cerine Benmedghar, Nour El Houda Akhdari, Sarah Gherbi, Maria Saadi
