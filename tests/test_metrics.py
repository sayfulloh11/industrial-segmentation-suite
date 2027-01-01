import numpy as np
import pytest

from seg_suite.metrics import (
    boundary_f_score,
    boundary_map,
    class_dice,
    class_iou,
    confusion_matrix,
    evaluate_segmentation,
    instance_stats,
    mean_iou,
    pixel_accuracy,
)


def test_confusion_matrix_and_basic_metrics():
    gt = np.array([[0, 0, 1, 1], [0, 2, 2, 2]])
    pred = np.array([[0, 1, 1, 1], [0, 2, 0, 2]])
    cm = confusion_matrix(gt, pred, 3)
    assert cm.shape == (3, 3) and cm.sum() == gt.size
    assert cm[0, 0] == 2 and cm[0, 1] == 1
    assert cm[1, 1] == 2
    assert cm[2, 2] == 2 and cm[2, 0] == 1
    iou = class_iou(cm)
    # class 0: tp=2, row sum 3, col sum 3 (incl. cm[2,0]) -> union 4 -> 0.5
    assert iou[0] == pytest.approx(0.5)
    # class 1: tp=2, row sum 2, col sum 3 (one background pixel predicted as crack) -> union 3 -> 2/3
    assert iou[1] == pytest.approx(2 / 3)
    # class 2: tp=2, row sum 3, col sum 2 -> union 3 -> 2/3
    assert iou[2] == pytest.approx(2 / 3)
    dice = class_dice(cm)
    assert dice[1] == pytest.approx(0.8)
    assert dice[2] == pytest.approx(4 / 5)
    assert pixel_accuracy(cm) == pytest.approx(6 / 8)
    assert mean_iou(cm) == pytest.approx((0.5 + 2 / 3 + 2 / 3) / 3)
    assert mean_iou(cm, include_background=False) == pytest.approx(2 / 3)


def test_absent_class_is_none_and_excluded_from_miou():
    cm = np.array([[10, 0], [0, 0]])
    assert class_iou(cm) == [1.0, None]
    assert class_dice(cm) == [1.0, None]
    assert mean_iou(cm) == pytest.approx(1.0)
    assert mean_iou(cm, include_background=False) == 0.0
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2)), np.array([[0, 0], [0, 3]]), 3)
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2)), np.zeros((3, 3)))


def test_boundary_map_and_f_score():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    b = boundary_map(mask)
    # inner boundary of a 4x4 block = 4*4 - 2*2 = 12 pixels
    assert b.sum() == 12
    assert boundary_map(np.zeros((3, 3), dtype=bool)).sum() == 0
    same = boundary_f_score(mask, mask, tolerance=1)
    assert same["f1"] == pytest.approx(1.0) and same["precision"] == 1.0 and same["recall"] == 1.0
    shifted = np.zeros((8, 8), dtype=bool)
    shifted[2:6, 4:8] = True  # boundary shifted 2 px right
    tol2 = boundary_f_score(mask, shifted, tolerance=2)
    assert tol2["f1"] == pytest.approx(1.0)
    tol0 = boundary_f_score(mask, shifted, tolerance=0)
    assert 0.0 < tol0["f1"] < 1.0
    empty = boundary_f_score(np.zeros((4, 4), dtype=bool), np.zeros((4, 4), dtype=bool))
    assert empty["f1"] == 1.0
    one_empty = boundary_f_score(mask, np.zeros((8, 8), dtype=bool))
    assert one_empty["f1"] == 0.0


def test_evaluate_segmentation_perfect_and_imperfect():
    gt1 = np.zeros((10, 10), dtype=np.uint8)
    gt1[1:4, 1:4] = 1
    gt1[6:9, 6:9] = 2
    gt2 = np.zeros((10, 10), dtype=np.uint8)
    gt2[2:5, 5:9] = 4
    perfect = evaluate_segmentation([gt1, gt2], [gt1.copy(), gt2.copy()])
    assert perfect["miou"] == pytest.approx(1.0)
    assert perfect["miou_fg"] == pytest.approx(1.0)
    assert perfect["pixel_accuracy"] == pytest.approx(1.0)
    assert perfect["mean_boundary_f1"] == pytest.approx(1.0)
    assert perfect["num_images"] == 2 and perfect["confusion_matrix"][1][1] == 9

    pred = gt1.copy()
    pred[1:4, 1:4] = 0  # miss the crack completely
    bad = evaluate_segmentation([gt1], [pred], boundary_tolerance=1)
    per = {r["class_name"]: r for r in bad["per_class"]}
    assert per["crack"]["iou"] == 0.0 and per["crack"]["dice"] == 0.0
    assert per["crack"]["boundary_f1"] == 0.0
    assert per["corrosion"]["iou"] == pytest.approx(1.0)
    # background: tp=82, gt=82, pred=91 -> union 91 -> 82/91
    assert per["background"]["iou"] == pytest.approx(82 / 91)
    assert bad["miou_fg"] == pytest.approx((0.0 + 1.0) / 2)  # pole absent from both -> excluded
    with pytest.raises(ValueError):
        evaluate_segmentation([], [])
    with pytest.raises(ValueError):
        evaluate_segmentation([gt1], [])
    with pytest.raises(ValueError):
        evaluate_segmentation([gt1], [np.zeros((5, 5), dtype=np.uint8)])


def test_instance_stats():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:3, 1:3] = True     # 4 px
    mask[5:8, 5:8] = True     # 9 px
    mask[9, 9] = True         # 1 px
    stats = instance_stats(mask, min_area=2)
    assert stats["instances"] == 2 and stats["areas"] == [4, 9] and stats["largest"] == 9
    assert stats["bboxes"][0] == [1, 1, 3, 3]
