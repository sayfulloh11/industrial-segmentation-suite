import importlib.util

import numpy as np
import pytest

from seg_suite.metrics import evaluate_segmentation
from seg_suite.models import (
    ReferenceRuleSegmenter,
    TorchvisionSegmenter,
    _box_mean,
    build_segmenter,
)
from seg_suite.morphology import postprocess_labels


def test_box_mean_matches_manual_mean():
    arr = np.arange(25, dtype=np.float32).reshape(5, 5)
    out = _box_mean(arr, 3)
    assert out.shape == arr.shape
    assert out[2, 2] == pytest.approx(arr[1:4, 1:4].mean())
    assert out[0, 0] == pytest.approx(np.pad(arr, 1, mode="edge")[0:3, 0:3].mean())


def test_reference_segmenter_predicts_all_classes_on_synthetic(full_scene, segmenter):
    gts, preds = [], []
    for idx in range(full_scene.config.num_images):
        image, gt = full_scene.render(idx)
        pred = segmenter.predict(image)
        assert pred.shape == gt.shape and pred.dtype == np.uint8
        assert pred.min() >= 0 and pred.max() <= 4
        gts.append(gt)
        preds.append(pred)
    result = evaluate_segmentation(gts, preds)
    per = {r["class_name"]: r for r in result["per_class"]}
    assert result["miou"] > 0.85
    for name in ("crack", "corrosion", "pole", "hazard_zone"):
        assert per[name]["iou"] > 0.5, f"{name} IoU too low: {per[name]['iou']}"


def test_postprocessing_improves_pole_and_boundary_f1(full_scene, segmenter):
    gts, raws, posts = [], [], []
    for idx in range(full_scene.config.num_images):
        image, gt = full_scene.render(idx)
        raw = segmenter.predict(image)
        gts.append(gt)
        raws.append(raw)
        posts.append(postprocess_labels(raw, min_area=25, close_radius=2))
    raw_eval = evaluate_segmentation(gts, raws)
    post_eval = evaluate_segmentation(gts, posts)
    raw_pole = raw_eval["per_class"][3]["iou"]
    post_pole = post_eval["per_class"][3]["iou"]
    assert post_pole >= raw_pole
    assert post_eval["mean_boundary_f1"] > raw_eval["mean_boundary_f1"]
    assert post_eval["pixel_accuracy"] > raw_eval["pixel_accuracy"]


def test_segmenter_accepts_pil_and_validates_shape(segmenter):
    from PIL import Image

    arr = np.full((32, 48, 3), 168, dtype=np.uint8)
    out_arr = segmenter.predict(arr)
    out_pil = segmenter.predict(Image.fromarray(arr))
    assert np.array_equal(out_arr, out_pil) and out_arr.shape == (32, 48)
    with pytest.raises(ValueError):
        segmenter.predict(np.zeros((32, 32), dtype=np.uint8))
    # Flat concrete -> no foreground classes predicted
    assert set(np.unique(out_arr).tolist()) == {0}


def test_build_segmenter_and_optional_torchvision_adapter():
    assert isinstance(build_segmenter("reference"), ReferenceRuleSegmenter)
    assert build_segmenter(None).name == "reference-rule"
    with pytest.raises(ValueError):
        build_segmenter("magic")
    if importlib.util.find_spec("torchvision") is None:
        with pytest.raises(ImportError, match="torch"):
            TorchvisionSegmenter()
    with pytest.raises(ValueError):
        ReferenceRuleSegmenter(crack_window=0) if False else build_segmenter("nope")
