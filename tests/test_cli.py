import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from seg_suite.cli import main
from seg_suite.codecs import rle_dict_to_label_map
from seg_suite.synth import SegSceneConfig, SyntheticIndustrialScene


def _write_scene_png(tmp_path: Path, width=160, height=128, seed=5):
    scene = SyntheticIndustrialScene(SegSceneConfig(width=width, height=height, num_images=1, seed=seed, blur_every=0))
    image, mask = scene.render(0)
    src = tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(src / "scene_000.jpg", quality=90)
    return src, image, mask


def test_demo_cli_writes_artifacts(tmp_path):
    out = tmp_path / "demo"
    code = main(["demo", "--out", str(out), "--images", "2", "--width", "160", "--height", "128", "--seed", "5",
                 "--blur-every", "2", "--noise-sigma", "6"])
    assert code == 0
    for rel in ("metrics.json", "metrics_raw.json", "metrics_post.json", "summary.json", "report.md",
                "overlays_grid.jpg", "charts/confusion_matrix.png", "charts/per_class_iou.png",
                "charts/boundary_f1.png"):
        assert (out / rel).exists(), rel
    assert len(list((out / "images").glob("img_*.png"))) == 2
    assert len(list((out / "masks").glob("gt_*_labels.png"))) == 2
    assert len(list((out / "overlays").glob("panel_*.jpg"))) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["synthetic"] is True and summary["images"] == 2
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {"raw", "postprocessed"}
    assert 0 < metrics["postprocessed"]["miou"] <= 1.0
    assert "Synthetic demo report" in (out / "report.md").read_text()


def test_evaluate_cli_on_label_pngs(tmp_path):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    labels = np.zeros((24, 24), dtype=np.uint8)
    labels[2:8, 2:8] = 1
    labels[12:20, 10:22] = 4
    Image.fromarray(labels, mode="L").save(gt_dir / "a.png")
    Image.fromarray(labels, mode="L").save(pred_dir / "a.png")
    out = tmp_path / "metrics.json"
    assert main(["evaluate", "--gt", str(gt_dir), "--pred", str(pred_dir), "--out", str(out)]) == 0
    metrics = json.loads(out.read_text())
    assert metrics["miou"] == pytest.approx(1.0) and metrics["pixel_accuracy"] == pytest.approx(1.0)
    # Mismatched folders -> exit code 2
    assert main(["evaluate", "--gt", str(gt_dir), "--pred", str(tmp_path)]) == 2


def test_convert_cli_roundtrip_mask_rle_polygon_mask(tmp_path):
    labels = np.zeros((32, 40), dtype=np.uint8)
    labels[2:10, 4:20] = 1
    labels[14:30, 20:37] = 2
    mask_path = tmp_path / "mask.png"
    Image.fromarray(labels, mode="L").save(mask_path)
    rle_path, poly_path, back_path = tmp_path / "mask.rle.json", tmp_path / "mask.poly.json", tmp_path / "back.png"
    assert main(["convert", "--input", str(mask_path), "--from", "mask", "--to", "rle", "--out", str(rle_path)]) == 0
    rle_payload = json.loads(rle_path.read_text())
    assert set(rle_payload["classes"]) == {"crack", "corrosion"}
    assert rle_dict_to_label_map({k: v["counts"] for k, v in rle_payload["classes"].items()}, 32, 40).tolist() == labels.tolist()
    assert main(["convert", "--input", str(rle_path), "--from", "rle", "--to", "polygon",
                 "--out", str(poly_path)]) == 0
    assert main(["convert", "--input", str(poly_path), "--from", "polygon", "--to", "mask",
                 "--out", str(back_path)]) == 0
    restored = np.asarray(Image.open(back_path))
    assert np.array_equal(restored, labels)
    # mask -> polygon -> mask directly
    poly2 = tmp_path / "m2poly.json"
    assert main(["convert", "--input", str(mask_path), "--from", "mask", "--to", "polygon",
                 "--simplify", "0.8", "--out", str(poly2)]) == 0
    assert json.loads(poly2.read_text())["format"] == "seg_suite.polygon.v1"


def test_infer_cli_on_image_with_gt_mask(tmp_path):
    src, image, gt_mask = _write_scene_png(tmp_path)
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    Image.fromarray(((gt_mask == 1) * 255).astype(np.uint8), mode="L").save(mask_dir / "scene_000_mask.png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": [{"file": "scene_000.jpg", "source_dataset": "unit-test scene",
                                                  "source_url": "https://example.org/x", "license": "MIT"}]}))
    out = tmp_path / "infer"
    code = main(["infer", "--source", str(src), "--out", str(out), "--manifest", str(manifest),
                 "--mask-dir", str(mask_dir), "--repeats", "2", "--note", "unit test note"])
    assert code == 0
    result = json.loads((out / "inference_results.json").read_text())
    assert result["backend"] == "reference-rule" and result["summary"]["num_images"] == 1
    row = result["images"][0]
    assert row["width"] == 160 and row["height"] == 128 and row["latency_ms"] > 0
    assert sum(row["pixel_counts"].values()) > 0
    assert row["source_dataset"] == "unit-test scene" and row["license"] == "MIT"
    assert row["mask_eval"]["crack_iou"] > 0.3 and row["mask_eval"]["gt_crack_pixels"] > 0
    assert (out / "overlays" / "scene_000_overlay.jpg").exists()
    md = (out / "inference_results.md").read_text()
    assert "scene_000.jpg" in md and "unit test note" in md and "unit-test scene" in md
    assert main(["infer", "--source", str(tmp_path / "missing"), "--out", str(tmp_path / "o")]) == 2
