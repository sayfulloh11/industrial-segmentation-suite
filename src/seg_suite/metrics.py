"""Pixel-level and instance-level segmentation metrics.

* confusion matrix, per-class IoU / Dice, mIoU (all classes and foreground-only), pixel accuracy
* boundary F-score with a configurable tolerance (pixels within N of the other boundary count as matched)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .components import connected_components
from .morphology import dilate, erode
from .taxonomy import CLASS_NAMES, NUM_CLASSES


def confusion_matrix(gt: np.ndarray, pred: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Return the ``(C, C)`` confusion matrix: rows = ground truth, columns = prediction."""
    gt_arr = np.asarray(gt, dtype=np.int64).ravel()
    pred_arr = np.asarray(pred, dtype=np.int64).ravel()
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"gt and pred shapes differ: {gt_arr.shape} vs {pred_arr.shape}")
    if gt_arr.size and (gt_arr.min() < 0 or gt_arr.max() >= num_classes or pred_arr.min() < 0
                        or pred_arr.max() >= num_classes):
        raise ValueError(f"label values must be within [0, {num_classes - 1}]")
    return np.bincount(gt_arr * num_classes + pred_arr, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def class_iou(cm: np.ndarray) -> list[float | None]:
    """Per-class IoU from a confusion matrix (``None`` when a class is absent from both gt and pred)."""
    out: list[float | None] = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        union = int(cm[c, :].sum() + cm[:, c].sum() - tp)
        out.append(float(tp) / float(union) if union > 0 else None)
    return out


def class_dice(cm: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        denom = int(cm[c, :].sum() + cm[:, c].sum())
        out.append(2.0 * tp / denom if denom > 0 else None)
    return out


def pixel_accuracy(cm: np.ndarray) -> float:
    total = int(cm.sum())
    return float(np.trace(cm)) / total if total > 0 else 0.0


def mean_iou(cm: np.ndarray, include_background: bool = True) -> float:
    values = class_iou(cm)
    start = 0 if include_background else 1
    valid = [v for v in values[start:] if v is not None]
    return float(np.mean(valid)) if valid else 0.0


def boundary_map(mask: np.ndarray) -> np.ndarray:
    """1-pixel inner boundary of a binary mask (mask minus its erosion)."""
    arr = np.asarray(mask, dtype=bool)
    if not arr.any():
        return np.zeros_like(arr)
    return arr & ~erode(arr, 1)


def boundary_f_score(gt: np.ndarray, pred: np.ndarray, tolerance: int = 2) -> dict[str, float | int]:
    """Boundary F-score between two binary masks with pixel tolerance ``tolerance``."""
    gt_b = boundary_map(gt)
    pred_b = boundary_map(pred)
    n_gt, n_pred = int(gt_b.sum()), int(pred_b.sum())
    if n_gt == 0 and n_pred == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "gt_boundary_pixels": 0, "pred_boundary_pixels": 0}
    if n_gt == 0 or n_pred == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "gt_boundary_pixels": n_gt, "pred_boundary_pixels": n_pred}
    gt_tol = dilate(gt_b, tolerance) if tolerance > 0 else gt_b
    pred_tol = dilate(pred_b, tolerance) if tolerance > 0 else pred_b
    precision = float((pred_b & gt_tol).sum()) / n_pred
    recall = float((gt_b & pred_tol).sum()) / n_gt
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "gt_boundary_pixels": n_gt, "pred_boundary_pixels": n_pred}


def instance_stats(mask: np.ndarray, min_area: int = 1) -> dict[str, Any]:
    """Basic instance statistics for a binary mask (component count, areas, bboxes)."""
    labels, comps = connected_components(np.asarray(mask, dtype=bool))
    comps = [c for c in comps if c.area >= min_area]
    return {
        "instances": len(comps),
        "areas": [int(c.area) for c in comps],
        "bboxes": [list(c.as_xyxy()) for c in comps],
        "largest": int(max((c.area for c in comps), default=0)),
    }


def evaluate_segmentation(
    gt_masks: Sequence[np.ndarray],
    pred_masks: Sequence[np.ndarray],
    num_classes: int = NUM_CLASSES,
    class_names: Sequence[str] = CLASS_NAMES,
    boundary_tolerance: int = 2,
) -> dict[str, Any]:
    """Evaluate predicted label maps against ground-truth label maps (dataset-level aggregation)."""
    if len(gt_masks) != len(pred_masks):
        raise ValueError("gt_masks and pred_masks must have the same length")
    if not gt_masks:
        raise ValueError("evaluation needs at least one mask pair")

    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    b_tp_pred = np.zeros(num_classes, dtype=np.int64)   # pred boundary pixels near gt boundary
    b_n_pred = np.zeros(num_classes, dtype=np.int64)
    b_tp_gt = np.zeros(num_classes, dtype=np.int64)     # gt boundary pixels near pred boundary
    b_n_gt = np.zeros(num_classes, dtype=np.int64)
    per_image_miou: list[float] = []

    for gt, pred in zip(gt_masks, pred_masks, strict=True):
        gt_u8 = np.asarray(gt, dtype=np.uint8)
        pred_u8 = np.asarray(pred, dtype=np.uint8)
        if gt_u8.shape != pred_u8.shape:
            raise ValueError(f"mask shapes differ: {gt_u8.shape} vs {pred_u8.shape}")
        cm = confusion_matrix(gt_u8, pred_u8, num_classes)
        total_cm += cm
        vals = [v for v in class_iou(cm) if v is not None]
        per_image_miou.append(float(np.mean(vals)) if vals else 0.0)
        for c in range(1, num_classes):
            gt_b = boundary_map(gt_u8 == c)
            pred_b = boundary_map(pred_u8 == c)
            n_g, n_p = int(gt_b.sum()), int(pred_b.sum())
            b_n_gt[c] += n_g
            b_n_pred[c] += n_p
            if n_g and n_p:
                gt_tol = dilate(gt_b, boundary_tolerance) if boundary_tolerance > 0 else gt_b
                pred_tol = dilate(pred_b, boundary_tolerance) if boundary_tolerance > 0 else pred_b
                b_tp_pred[c] += int((pred_b & gt_tol).sum())
                b_tp_gt[c] += int((gt_b & pred_tol).sum())

    ious = class_iou(total_cm)
    dices = class_dice(total_cm)
    per_class: list[dict[str, Any]] = []
    for c in range(num_classes):
        if b_n_gt[c] == 0 and b_n_pred[c] == 0:
            bf1 = bprec = brec = None
        elif b_n_gt[c] == 0 or b_n_pred[c] == 0:
            bf1 = bprec = brec = 0.0
        else:
            bprec = float(b_tp_pred[c]) / float(b_n_pred[c])
            brec = float(b_tp_gt[c]) / float(b_n_gt[c])
            bf1 = 2 * bprec * brec / (bprec + brec) if bprec + brec > 0 else 0.0
        per_class.append({
            "class_id": c,
            "class_name": class_names[c] if c < len(class_names) else str(c),
            "iou": None if ious[c] is None else round(ious[c], 6),
            "dice": None if dices[c] is None else round(dices[c], 6),
            "gt_pixels": int(total_cm[c, :].sum()),
            "pred_pixels": int(total_cm[:, c].sum()),
            "boundary_precision": None if bprec is None else round(bprec, 6),
            "boundary_recall": None if brec is None else round(brec, 6),
            "boundary_f1": None if bf1 is None else round(bf1, 6),
        })

    fg_boundary = [r["boundary_f1"] for r in per_class[1:] if r["boundary_f1"] is not None]
    return {
        "num_images": len(gt_masks),
        "num_classes": num_classes,
        "miou": round(mean_iou(total_cm, include_background=True), 6),
        "miou_fg": round(mean_iou(total_cm, include_background=False), 6),
        "per_image_miou_mean": round(float(np.mean(per_image_miou)), 6),
        "pixel_accuracy": round(pixel_accuracy(total_cm), 6),
        "mean_boundary_f1": round(float(np.mean(fg_boundary)), 6) if fg_boundary else 0.0,
        "boundary_tolerance_px": int(boundary_tolerance),
        "per_class": per_class,
        "confusion_matrix": total_cm.tolist(),
        "class_names": list(class_names[:num_classes]),
    }
