# Real-image inference results — backend `reference-rule`

> Backend: built-in reference-rule segmenter (classical colour/adaptive-darkness rules calibrated on the synthetic palette, NOT a trained model) + post-processing (min_area=25 px, close_radius=2). Images: 3 real concrete/asphalt cracks with dataset masks (Apache-2.0), 2 rusty-metal photos (Apache-2.0), 1 COCO128 street image.

These are **real inference runs** on open-source sample images (sources and licenses in `data/ATTRIBUTION.md`). The `reference-rule` backend is a classical colour/darkness rule baseline calibrated on the synthetic palette — **not a trained model**. For images without ground truth, only actual outputs (mask areas, class shares, component counts) and measured latency are reported.

- Segmenter: `reference-rule` | post-processing: True (min_area=25, close_radius=2, open_radius=0)
- Images: 6 | mean latency 21.7 ms, p50 12.3 ms (CPU, median of 3 run(s), warm caches)

| image | size | source / license | latency (ms) | dominant classes (pixel share) | instances | optional GT check |
|---|---|---|---:|---|---|---|
| corrosion-metal-01026.jpg | 512×512 | iamcloud/Corrosion_Dataset (Hugging Face, Roboflow export) / Apache-2.0 (declared on dataset card) | 18.9 | pole 18.8%, crack 2.1% | crack:37, corrosion:3, pole:18 | — |
| corrosion-metal-0394.jpg | 512×512 | iamcloud/Corrosion_Dataset (Hugging Face, Roboflow export) / Apache-2.0 (declared on dataset card) | 22.0 | pole 10.4%, crack 7.2%, corrosion 1.6% | crack:55, corrosion:8, pole:155 | — |
| crack-o-178.jpg | 256×256 | SandeepChaurasiya/crack_segmentation_dataset (Hugging Face) / Apache-2.0 (declared on dataset card) | 5.6 | crack 5.0%, pole 0.8% | crack:10, pole:26 | crack IoU 0.552, Dice 0.711 (dataset mask) |
| crack-o-252.jpg | 256×256 | SandeepChaurasiya/crack_segmentation_dataset (Hugging Face) / Apache-2.0 (declared on dataset card) | 4.8 | pole 1.7%, crack 0.8% | crack:8, pole:86 | crack IoU 0.319, Dice 0.484 (dataset mask) |
| crack-o-578.jpg | 256×256 | SandeepChaurasiya/crack_segmentation_dataset (Hugging Face) / Apache-2.0 (declared on dataset card) | 4.3 | pole 3.8%, crack 2.3% | crack:8, pole:38 | crack IoU 0.435, Dice 0.607 (dataset mask) |
| street_000000000257.jpg | 512×384 | COCO128 — MS COCO train2017 subset packaged by Ultralytics / MS COCO image license (Flickr CC per cocodataset.org/#termsofuse); COCO128 packaging GPL-3.0 | 74.8 | pole 16.3%, crack 10.2%, corrosion 0.4% | crack:131, corrosion:18, pole:331, hazard_zone:1 | — |

**Real-mask check:** 3 image(s) ship with real ground-truth crack masks from the source dataset; the rule baseline reaches mean crack IoU **0.436** on them. This is a real (not synthetic) measurement of the heuristic baseline — expected to be far below a trained segmentation model.
