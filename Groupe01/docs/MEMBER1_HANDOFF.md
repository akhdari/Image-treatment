# Member 1 Visual Analysis and Query Construction Handoff

## Contract

| Item | Contract |
|---|---|
| Encoder | SigLIP Base Patch16/224 |
| Model ID | `google/siglip-base-patch16-224` |
| Vector dimension | 768 |
| Vector dtype | `float32` |
| Normalization | Row-wise L2, unit norm |
| Single query shape | `(1, 768)` |
| Batch shape | `(N, 768)` |
| `query_ids` | `tuple[int, ...] \| None` |
| `image_paths` | `tuple[Path, ...] \| None` |

## API

| API | Purpose |
|---|---|
| `VisualQueryBuilder.encode_image(path)` | One image to one normalized 768-D row |
| `VisualQueryBuilder.encode_images(paths)` | Multiple images to `(N, 768)` |
| `VisualQueryBuilder.build_query(path, image_id=...)` | One `VisualQuery` |
| `VisualQueryBuilder.build_query_batch(paths, image_ids=...)` | One `VisualQueryBatch` |
| `precomputed_queries(release, split="val")` | Load normalized split vectors without model loading |
| `retrieve_batch(retriever, batch, top_k)` | Existing `Release.search_images` image retrieval |
| `retrieve_captions(release, batch, top_k)` | Existing `Release.search_texts` image-to-text retrieval |

## Member usage

- **Member 2 retrieval:** pass `batch.embeddings`, optional `batch.query_ids`, and
  top-K to `retrieve_batch` or `Release.search_images`.
- **Member 3 generation:** consume retrieved image IDs and paths, not raw Member
  1 embeddings. Provide precomputed query batches for validation only.
- **Member 4 evaluation:** use `precomputed_queries(release, "val")` for
  validation. Never pass the legacy `"test"` alias; use `test1000` only when
  integration code explicitly reaches the official test embeddings.

## Design decisions

- Reuses `SigLIPQueryEmbedder` and `HFImageEncoder`; no preprocessing is
  duplicated in this module.
- External images are converted to RGB by the existing encoder. EXIF
  orientation 6/3/8/other non-1 values are corrected in a temporary JPEG
  quality-95 file only. Orientation 1 is not rewritten.
- Original user paths remain in `VisualQuery.image_path` and batch
  `image_paths`; temporary orientation paths are encoder-only.
- Precomputed embeddings are normalized and validated locally before retrieval.
- Caption retrieval tries `Release.search_texts` first and falls back to NumPy
  cosine over `kb_text_embeddings()` for unavailable FAISS or text artifacts.

## Consistency warning

Knowledge-base image embeddings must be generated from the same normalized RGB
copies and SigLIP processor as external query images. The frozen KB vectors
under `artifacts/embeddings/siglip-b16` are compatible only if they correspond
to the same `artifacts/images_rgb` preprocessing and model configuration.

## Verification

Run:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python visual_query.py <image> --embed-only
```

The result section should state actual test counts and the measured smoke-test
shape, dtype, and norm. Real embedding tests execute only when
`artifacts/embeddings/siglip-b16/kb_img.npy` exists.
