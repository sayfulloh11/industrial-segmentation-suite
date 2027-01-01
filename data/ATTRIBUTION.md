# Data attribution & licenses

This repository bundles a small set of **real, open-source sample images** (and three real
ground-truth masks) under `data/samples/` and `data/masks/` for the real-image inference demo
(`python -m seg_suite infer`). Unit tests and the synthetic demo do **not** depend on them — they
run offline on generated scenes.

## Datasets

| Dataset | Source | License | Used for |
|---|---|---|---|
| **Crack Segmentation Dataset** | https://huggingface.co/datasets/SandeepChaurasiya/crack_segmentation_dataset | **Apache-2.0** (declared on the dataset card) | 3 real concrete/asphalt crack images + their crack masks |
| **Corrosion Dataset** (`iamcloud/Corrosion_Dataset`, Roboflow export) | https://huggingface.co/datasets/iamcloud/Corrosion_Dataset | **Apache-2.0** (declared on the dataset card) | 2 real rusted-metal photos (`test/` split) |
| **COCO128** — 128-image subset of MS COCO `train2017`, packaged by Ultralytics | https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip · https://cocodataset.org/ | Images: original MS COCO Flickr licenses (CC BY 2.0 / CC BY 4.0 / CC BY-SA / CC0 per cocodataset.org/#termsofuse); annotations CC BY 4.0; COCO128 packaging GPL-3.0 | 1 street-scene image (id 257) |

## Bundled files

| File | Size | Source URL | Mask | License |
|---|---|---|---|---|
| `data/samples/crack-o-578.jpg` | 256×256 | `…/crack_segmentation_dataset/resolve/main/crack_segmentation_dataset/images/crack-o-578.jpg` | `data/masks/crack-o-578_mask.png` ← `…/masks/crack-o-578.png` (binarised to 0/255) | Apache-2.0 |
| `data/samples/crack-o-252.jpg` | 256×256 | `…/images/crack-o-252.jpg` | `data/masks/crack-o-252_mask.png` ← `…/masks/crack-o-252.png` | Apache-2.0 |
| `data/samples/crack-o-178.jpg` | 256×256 | `…/images/crack-o-178.jpg` | `data/masks/crack-o-178_mask.png` ← `…/masks/crack-o-178.png` | Apache-2.0 |
| `data/samples/corrosion-metal-0394.jpg` | 512×512 | `https://huggingface.co/datasets/iamcloud/Corrosion_Dataset/resolve/main/test/0394_jpg.rf.f7cd55f1721260c885ffb3c5e0f1bcda.jpg` | — | Apache-2.0 |
| `data/samples/corrosion-metal-01026.jpg` | 512×512 | `https://huggingface.co/datasets/iamcloud/Corrosion_Dataset/resolve/main/test/01026_JPG.rf.22676e5063e80c157ddb50708bb379d7.jpg` | — | Apache-2.0 |
| `data/samples/street_000000000257.jpg` | 512×384 | coco128.zip → `coco128/images/train2017/000000000257.jpg` (https://cocodataset.org/#explore?id=257) | — | MS COCO image license (see above) |

Processing: images downscaled to max side 512 px and re-encoded as JPEG q=86; dataset masks
binarised (`> 0 → 255`) and kept at 256×256. Exact byte sizes and SHA-256 hashes are in
[`data/samples_manifest.json`](samples_manifest.json); check them offline with
`python scripts/download_dataset.py --verify`, or re-download the originals with `--samples`.

The synthetic scenes rendered by `seg_suite.synth` are original procedural images produced by this
repository's code and carry the repository's MIT license.
