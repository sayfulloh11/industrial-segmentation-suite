"""Binary morphology + segmentation post-processing (small-component filter, hole filling, close/open)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .components import connected_components
from .taxonomy import NUM_CLASSES


def _binary(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    return arr.astype(bool)


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Square-kernel binary dilation (radius r -> (2r+1)x(2r+1) window)."""
    if radius <= 0:
        return _binary(mask).copy()
    arr = _binary(mask)
    if not arr.any():
        return arr
    img = Image.fromarray(arr.astype(np.uint8) * 255)
    out = img.filter(ImageFilter.MaxFilter(2 * int(radius) + 1))
    return np.asarray(out) > 127


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Square-kernel binary erosion (border pixels are treated as background)."""
    if radius <= 0:
        return _binary(mask).copy()
    arr = _binary(mask)
    if not arr.any():
        return arr
    img = Image.fromarray(arr.astype(np.uint8) * 255)
    out = img.filter(ImageFilter.MinFilter(2 * int(radius) + 1))
    return np.asarray(out) > 127


def binary_open(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return dilate(erode(mask, radius), radius)


def binary_close(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return erode(dilate(mask, radius), radius)


def fill_holes(mask: np.ndarray, max_iterations: int = 512) -> np.ndarray:
    """Fill enclosed background holes: flood the background from the image border, keep the rest."""
    arr = _binary(mask)
    if not arr.any():
        return arr
    background = ~arr
    border = np.zeros_like(arr)
    border[0, :] = background[0, :]
    border[-1, :] = background[-1, :]
    border[:, 0] = background[:, 0]
    border[:, -1] = background[:, -1]
    region = border
    for _ in range(max_iterations):
        grown = dilate(region, 1) & background
        if np.array_equal(grown, region):
            break
        region = grown
    return ~region


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop 4-connected components smaller than ``min_area`` pixels."""
    arr = _binary(mask)
    if min_area <= 1 or not arr.any():
        return arr
    labels, comps = connected_components(arr)
    lut = np.zeros(len(comps) + 1, dtype=bool)
    for comp in comps:
        if comp.area >= min_area:
            lut[comp.label] = True
    return lut[labels]


def largest_component(mask: np.ndarray) -> np.ndarray:
    arr = _binary(mask)
    if not arr.any():
        return arr
    labels, comps = connected_components(arr)
    best = max(comps, key=lambda c: c.area)
    return labels == best.label


def postprocess_labels(
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
    min_area: int = 25,
    close_radius: int = 2,
    open_radius: int = 0,
    fill: bool = True,
) -> np.ndarray:
    """Clean a class-index label map without letting a class grow into another class's pixels.

    Per foreground class: optional opening, closing, hole filling and small-component removal.
    Refined pixels may only occupy pixels that were background or already belonged to the class.
    """
    arr = np.asarray(labels, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"label map must be 2-D, got shape {arr.shape}")
    out = np.zeros_like(arr)
    for class_id in range(1, int(num_classes)):
        binary = arr == class_id
        if not binary.any():
            continue
        if open_radius > 0:
            binary = binary_open(binary, open_radius)
        if close_radius > 0:
            binary = binary_close(binary, close_radius)
        if fill:
            binary = fill_holes(binary)
        if min_area > 1:
            binary = remove_small_components(binary, min_area)
        binary &= (arr == class_id) | (arr == 0)
        out[binary] = class_id
    return out


def label_statistics(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> dict[str, dict[str, float | int]]:
    """Per-class pixel counts and connected-component counts of a label map."""
    arr = np.asarray(labels, dtype=np.uint8)
    stats: dict[str, dict[str, float | int]] = {}
    for class_id in range(1, int(num_classes)):
        mask = arr == class_id
        _, comps = connected_components(mask)
        stats[str(class_id)] = {
            "pixels": int(mask.sum()),
            "components": len(comps),
            "largest_component": int(max((c.area for c in comps), default=0)),
        }
    return stats
