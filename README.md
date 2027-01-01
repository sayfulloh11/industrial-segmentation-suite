# industrial-segmentation-suite

Semantic & instance segmentation toolkit with lossless mask codecs, mask-quality analytics
(IoU / Dice / mIoU / boundary F-score / confusion matrix), morphology post-processing, a CLI and a
FastAPI service — packaged as `seg_suite`, demonstrated on a reproducible synthetic benchmark
**and** on real open-source defect/infrastructure imagery.

**What it gives you**

- **Mask codecs**: COCO RLE (uncompressed counts + compressed ASCII string), exact pixel-edge polygon
  contours (outer boundaries + holes, optional Douglas-Peucker simplification), label-map ⇄ RLE / polygon;
  lossless round-trips covered by tests.
- **Mask-quality analytics**: confusion matrix, per-class IoU / Dice, mIoU (all classes and foreground-only),
  pixel accuracy, **boundary F-score** with pixel tolerance, instance statistics.
- **Post-processing**: binary open/close, hole filling, small-component filter, label-map cleanup that
  never lets a class grow into another class's pixels.
- **Segmenter interface**: built-in deterministic `reference-rule` baseline (classical rules, no
  weights) + optional lazy-imported torchvision DeepLabV3 adapter.
- **CLI** (`python -m seg_suite {demo,evaluate,convert,infer,serve}`) and **FastAPI** (`POST /api/segment`, `/healthz`).

---

## Results at a glance

### 1) Real-image inference on open-source samples (`reference-rule` baseline, CPU)

Backend: the built-in **reference-rule segmenter** — classical colour rules (corrosion / pole / hazard
yellow) plus an adaptive-darkness thin-structure rule for cracks, then morphological post-processing
(min_area 25 px, close_radius 2). **It is a heuristic baseline, not a trained model.** Images: 6 real
open-source photos (3 concrete/asphalt cracks with dataset masks from the Apache-2.0 *Crack Segmentation
Dataset*, 2 rusted-metal photos from the Apache-2.0 *Corrosion Dataset*, 1 COCO128 street image) — see
[`data/ATTRIBUTION.md`](data/ATTRIBUTION.md). Latency = median of 3 runs after warmup.

| image | size | source / license | latency (ms) | dominant classes (pixel share) | instances | GT check |
|---|---|---|---:|---|---|---|
| corrosion-metal-01026.jpg | 512×512 | iamcloud/Corrosion_Dataset · Apache-2.0 | 18.9 | pole 18.8%, crack 2.1% | crack:37, corrosion:3, pole:18 | — |
| corrosion-metal-0394.jpg | 512×512 | iamcloud/Corrosion_Dataset · Apache-2.0 | 22.0 | pole 10.4%, crack 7.2%, corrosion 1.6% | crack:55, corrosion:8, pole:155 | — |
| crack-o-178.jpg | 256×256 | Crack Segmentation Dataset · Apache-2.0 | 5.6 | crack 5.0%, pole 0.8% | crack:10, pole:26 | crack IoU 0.552, Dice 0.711 |
| crack-o-252.jpg | 256×256 | Crack Segmentation Dataset · Apache-2.0 | 4.8 | pole 1.7%, crack 0.8% | crack:8, pole:86 | crack IoU 0.319, Dice 0.484 |
| crack-o-578.jpg | 256×256 | Crack Segmentation Dataset · Apache-2.0 | 4.3 | pole 3.8%, crack 2.3% | crack:8, pole:38 | crack IoU 0.435, Dice 0.607 |
| street_000000000257.jpg | 512×384 | COCO128 / MS COCO license | 74.8 | pole 16.3%, crack 10.2%, corrosion 0.4% | crack:131, corrosion:18, pole:331, hazard_zone:1 | — |

Total: 6 images, mean latency **21.7 ms**, p50 **12.3 ms** (CPU). Full record:
[`docs/inference_results.md`](docs/inference_results.md) · [`docs/inference_results.json`](docs/inference_results.json).
Overlays: [`infer_crack-o-178.jpg`](docs/images/infer_crack-o-178.jpg),
[`infer_crack-o-252.jpg`](docs/images/infer_crack-o-252.jpg),
[`infer_crack-o-578.jpg`](docs/images/infer_crack-o-578.jpg),
[`infer_corrosion-metal-0394.jpg`](docs/images/infer_corrosion-metal-0394.jpg),
[`infer_corrosion-metal-01026.jpg`](docs/images/infer_corrosion-metal-01026.jpg),
[`infer_street_000000000257.jpg`](docs/images/infer_street_000000000257.jpg).

**Real-mask check (no synthetic data):** the three crack photos ship with real ground-truth masks from
the source dataset. The rule baseline reaches **mean crack IoU 0.436 / Dice 0.601** on them
(0.435–0.552 per image) — measured with this repo's `evaluate_segmentation`, reported honestly: a colour/
darkness heuristic is far below a trained segmentation model. The other three photos have no ground
truth, so only actual outputs and latency are shown (note the rule baseline mistakes textured metal/shadow
for "pole"/"crack" — a real-domain false-positive pattern, not hidden).

### 2) Synthetic end-to-end demo (deterministic, offline, ground truth from geometry)

> **Synthetic data + rule baseline.** 6 scenes rendered at 256×256 by `seg_suite.synth.SyntheticIndustrialScene`
> (seed 11, Gaussian noise σ 8, every 3rd image lightly blurred) and predicted by `reference-rule`.
> Real outputs of this run: [`docs/demo_report.md`](docs/demo_report.md), [`docs/demo_metrics.json`](docs/demo_metrics.json).

| metric | raw prediction | + post-processing |
|---|---:|---:|
| mIoU (5 classes) | 0.9472 | **0.9525** |
| mIoU (4 foreground classes) | 0.9360 | **0.9416** |
| pixel accuracy | 0.9923 | **0.9968** |
| mean boundary F1 (tol 2 px) | 0.8375 | **0.9563** |

| class | IoU raw | IoU post | Dice post | boundary F1 post |
|---|---:|---:|---:|---:|
| background | 0.9920 | 0.9973 | 0.9982 | — |
| crack | 0.8620 | 0.8165 | 0.8990 | 0.9606 |
| corrosion | 0.9591 | 0.9715 | 0.9856 | 0.9648 |
| pole | 0.9288 | 0.9842 | 0.9920 | 0.9015 |
| hazard_zone | 0.9941 | 0.9941 | 0.9970 | 0.9982 |

Post-processing clearly improves boundaries, pole and overall mIoU, while **crack IoU drops
(0.862 → 0.817)**: the `min_area=25` filter removes thin crack fragments — a visible precision/recall
trade-off, not a bug (see the red FN fragments in the error maps).

| Demo visual | File |
|---|---|
| GT vs prediction vs error-map panels | [`docs/images/synthetic_panels_grid.jpg`](docs/images/synthetic_panels_grid.jpg) · [`synthetic_panel_00.jpg`](docs/images/synthetic_panel_00.jpg) |
| Synthetic input scene | [`docs/images/synthetic_scene_00.png`](docs/images/synthetic_scene_00.png) |
| Confusion matrix (row-normalised) | [`docs/images/confusion_matrix.png`](docs/images/confusion_matrix.png) |
| Per-class IoU raw vs post | [`docs/images/per_class_iou.png`](docs/images/per_class_iou.png) |
| Boundary F-score raw vs post | [`docs/images/boundary_f1.png`](docs/images/boundary_f1.png) |

---

## Architecture

```
 synthetic scenes                         real images (data/samples)
 seg_suite.synth                          ┌──────────────────────────┐
 (image, label mask from geometry)        │ segmenter.Segmenter IF   │
        │                                 │ ├─ ReferenceRuleSegmenter│ (built-in, no weights)
        │                                 │ └─ TorchvisionSegmenter  │ (optional, lazy import)
        │                                 └────────────┬─────────────┘
        │                                              │ raw label map (uint8, HxW)
        │                    ┌─────────────────────────▼─────────────────────────┐
        │                    │ morphology.postprocess_labels                     │
        │                    │ open / close · fill_holes · remove_small_components│
        │                    └─────────────┬───────────────────────┬─────────────┘
        │                                  │ reproduced mask       │
        ▼                                  ▼                       ▼
 ┌───────────────────────────────┐  ┌──────────────────────────────┐  ┌──────────────────────────┐
 │ metrics.evaluate_segmentation │  │ codecs: mask ⇄ RLE / polygon │  │ reporting: panels, charts│
 │ confusion matrix · IoU · Dice │  │ label_map_to_rle_dict        │  │ error maps, blends       │
 │ mIoU · pixel acc · boundary F1│  │ mask_to_polygons ⇄ rasterise │  └──────────────────────────┘
 └───────────────┬───────────────┘  └──────────────┬───────────────┘
                 │                                 │
                 ▼                                 ▼
   pipeline.run_demo (synthetic)        inference.run_inference (real images)
   JSON · charts · report.md            overlays · inference_results.json/.md
                 │                                 │
                 ▼                                 ▼
   cli.py: demo | evaluate | convert | infer | serve ──▶ service/app.py (FastAPI)
                                                           POST /api/segment · GET /healthz
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps

pytest                                              # 43 offline tests (synthetic fixtures)
python -m seg_suite demo --out results/demo         # synthetic scenes → metrics → charts
python -m seg_suite infer --source data/samples --out results/infer \
       --manifest data/samples_manifest.json        # built-in baseline on real open-source samples
python -m seg_suite serve --port 8000               # FastAPI service
python scripts/publish_demo_docs.py --run results/demo --inference results/infer --docs docs
```

## CLI reference

| Command | What it does |
|---|---|
| `python -m seg_suite demo --out results/demo` | Synthetic scenes → raw prediction → post-process → metrics/charts/report |
| `python -m seg_suite evaluate --gt DIR --pred DIR --out metrics.json` | Evaluate predicted label-map PNGs against GT label-map PNGs |
| `python -m seg_suite convert --input F --from {mask,rle,polygon} --to {mask,rle,polygon} --out O [--simplify 1.0]` | Lossless / simplified codec conversion |
| `python -m seg_suite infer --source DIR --out DIR [--manifest M] [--mask-dir D] [--repeats 3]` | Real-image inference → overlays + JSON/Markdown |
| `python -m seg_suite serve --port 8000` | FastAPI service |

Codec formats:
- **mask**: PNG, pixel value = class id (`0 background, 1 crack, 2 corrosion, 3 pole, 4 hazard_zone`; a binary 0/255 PNG is read as class 1).
- **rle** JSON: `{"format":"seg_suite.rle.v1","size":[h,w],"classes":{"crack":{"counts":[...],"compressed":"..."}}}` (COCO column-major counts).
- **polygon** JSON: `{"format":"seg_suite.polygon.v1","size":[h,w],"polygons":{"crack":[[[x,y],...],...]}}` (pixel-corner coordinates; holes are negative-area loops).

## API service

| Endpoint | Description |
|---|---|
| `GET /healthz` | `{"status":"ok","segmenter","classes",...}` |
| `GET /` | Service info + endpoint list (JSON) |
| `POST /api/segment` | multipart (`file` + optional `postprocess`, `min_area`, `close_radius`, `return_rle`, `return_overlay`) **or** JSON `{"image_base64", ...}` |

```bash
curl -F "file=@data/samples/crack-o-178.jpg" -F "return_rle=true" -F "return_overlay=true" \
     http://127.0.0.1:8000/api/segment
```

Response: `segmenter`, `image {width,height}`, `postprocess`, `latency_ms`, `classes`, `pixel_counts`,
`pixel_share`, `instances`, optional `rle` (counts + compressed string) and `overlay_png_base64`.
Environment: `SEG_SUITE_BACKEND`, `SEG_SUITE_POSTPROCESS`, `SEG_SUITE_MIN_AREA`, `SEG_SUITE_CLOSE_RADIUS`,
`SEG_SUITE_MAX_UPLOAD_BYTES` (see `.env.example`).

## Real datasets & how to use your own

```bash
python scripts/download_dataset.py --verify     # offline SHA-256 check of bundled samples + masks
python scripts/download_dataset.py --samples    # re-download originals from the public dataset URLs
```

Supported real-dataset inputs:
- **Label-map PNGs** (values = class ids) — `evaluate --gt DIR --pred DIR`.
- **Binary masks** (0/255) — `evaluate` with class-id PNGs, or `convert --from mask` (0/255 → crack class).
- **COCO / Cityscapes polygon or RLE annotations** — convert to label maps with `polygons_to_label_map` /
  `rle_dict_to_label_map` (see `seg_suite.codecs`) or export your model's predictions to label-map PNGs.
- Torchvision DeepLabV3 VOC adapter: `pip install -e '.[torch]'`, `TorchvisionSegmenter(voc_to_class={...})`
  — optional, lazy-imported; **not exercised by this repo's test suite** (no torch dependency in CI).

## Repository layout

```
src/seg_suite/
  taxonomy.py     classes, ids, colours
  components.py   row-run connected components
  codecs.py       RLE counts/strings, polygons, label-map conversions
  morphology.py   dilate/erode/open/close, fill_holes, small-component filter, postprocess_labels
  metrics.py      confusion matrix, IoU/Dice/mIoU, boundary F-score, evaluate_segmentation
  synth.py        seeded synthetic industrial scenes with pixel-accurate masks
  models.py       Segmenter interface, ReferenceRuleSegmenter, TorchvisionSegmenter (lazy)
  reporting.py    colourised masks, blends, error maps, panels, charts
  pipeline.py     synthetic demo orchestration + report
  inference.py    real-image inference runner
  cli.py          demo, evaluate, convert, infer, serve
  service/app.py  FastAPI app (/healthz, /, /api/segment)
tests/            43 offline tests
scripts/          download_dataset.py, publish_demo_docs.py
data/             samples/, masks/, samples_manifest.json, ATTRIBUTION.md
docs/             demo + inference results, metrics JSON, images/
```

## Testing & CI

- `pytest`: **43 passed** in ~3.5 s — offline, synthetic fixtures only (no network, no weights).
- `ruff check src tests`: clean.
- Docker: `docker compose run --rm test`.
- GitHub Actions workflow kept outside the repo: `../ci_files/industrial-segmentation-suite-ci.yml`
  (lint → tests → sample checksum verification → synthetic demo → offline real-sample inference).

## Honest limitations

- `reference-rule` is a classical colour/adaptive-darkness heuristic calibrated on the synthetic
  palette. The synthetic demo numbers (mIoU 0.95) show the **pipeline** works end-to-end; they are not
  evidence of real-world segmentation quality. Real-image evidence in this repo is the mask check on
  the three crack photos (mean IoU 0.44) — modest, as expected for a heuristic.
- Pole and hazard_zone rules key on specific colours; on real photos they produce false positives
  (e.g. textured metal detected as pole) and are not a substitute for a trained model.
- No trained segmentation network is bundled. The optional torchvision adapter is lazy-imported and was
  not run in this repository's test environment (extras marked unverified).
- Boundary F-score uses a square-kernel dilation tolerance (default 2 px) — an approximation of an exact
  Euclidean distance transform.

## License

MIT — see [`LICENSE`](LICENSE). Bundled sample images/masks and their licenses: [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).
