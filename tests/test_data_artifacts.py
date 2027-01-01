"""Checks on the bundled open-source samples/masks and the committed docs artifacts."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_bundled_samples_and_masks_match_manifest_and_attribution():
    manifest = json.loads((ROOT / "data" / "samples_manifest.json").read_text())
    attribution = (ROOT / "data" / "ATTRIBUTION.md").read_text()
    samples = manifest["samples"]
    assert len(samples) == 6
    datasets = {s["source_dataset"] for s in samples}
    assert any("crack_segmentation_dataset" in d for d in datasets)
    assert any("Corrosion_Dataset" in d for d in datasets)
    for sample in samples:
        path = ROOT / "data" / "samples" / sample["file"]
        assert path.exists(), path
        assert _sha256(path) == sample["sha256"], f"sha256 mismatch: {sample['file']}"
        assert sample["file"] in attribution
        assert path.stat().st_size < 200_000
        if sample.get("mask_file"):
            mask_path = ROOT / "data" / sample["mask_file"]
            assert mask_path.exists() and _sha256(mask_path) == sample["mask_sha256"]
            assert sample["mask_positive_pixels"] > 0


def test_docs_artifacts_exist_and_are_consistent():
    images = ROOT / "docs" / "images"
    for name in ("confusion_matrix.png", "per_class_iou.png", "boundary_f1.png",
                 "synthetic_panels_grid.jpg", "synthetic_panel_00.jpg", "synthetic_scene_00.png"):
        assert (images / name).exists(), name
    summary = json.loads((ROOT / "docs" / "demo_summary.json").read_text())
    assert summary["synthetic"] is True and summary["images"] == 6
    post = summary["headline"]["postprocessed"]
    raw = summary["headline"]["raw"]
    assert 0.0 < post["miou"] <= 1.0 and post["miou"] >= raw["miou"]
    assert post["mean_boundary_f1"] > raw["mean_boundary_f1"]

    infer = json.loads((ROOT / "docs" / "inference_results.json").read_text())
    assert infer["summary"]["num_images"] == 6
    assert infer["backend"] == "reference-rule"
    with_gt = [r for r in infer["images"] if r.get("mask_eval")]
    assert len(with_gt) == 3
    for row in infer["images"]:
        assert (images / f"infer_{Path(row['image']).stem}.jpg").exists()
        assert row["latency_ms"] > 0
    assert 0.0 < infer["summary"]["mask_eval"]["mean_crack_iou"] < 1.0
