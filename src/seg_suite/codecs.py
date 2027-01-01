"""Mask codecs: COCO RLE (uncompressed counts + compressed string), polygon contours, label-map RLE."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .taxonomy import CLASS_NAMES, NUM_CLASSES


# --------------------------------------------------------------------------- COCO RLE
def mask_to_rle(mask: np.ndarray) -> list[int]:
    """Encode a binary mask as COCO uncompressed RLE counts (column-major / Fortran order)."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    flat = arr.ravel(order="F")
    if flat.size == 0:
        return []
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    lengths = (ends - starts).tolist()
    if flat[0]:
        return [0] + lengths
    return lengths


def rle_to_mask(counts: Sequence[int], height: int, width: int) -> np.ndarray:
    """Decode COCO uncompressed RLE counts into a boolean mask."""
    if height < 0 or width < 0:
        raise ValueError("height and width must be non-negative")
    total = int(height) * int(width)
    if sum(int(c) for c in counts) != total or any(int(c) < 0 for c in counts):
        raise ValueError(f"RLE counts do not sum to {total} (height*width) or contain negatives")
    flat = np.zeros(total, dtype=bool)
    pos = 0
    value = False
    for count in counts:
        count = int(count)
        if value and count:
            flat[pos: pos + count] = True
        pos += count
        value = not value
    return flat.reshape((height, width), order="F")


def encode_rle_string(counts: Sequence[int]) -> str:
    """COCO compressed RLE string (LEB128-style, delta-2 encoded, ASCII shifted by 48)."""
    chars: list[str] = []
    for i, count in enumerate(counts):
        x = int(count)
        if i > 2:
            x -= int(counts[i - 2])
        while True:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
            if not more:
                break
    return "".join(chars)


def decode_rle_string(text: str) -> list[int]:
    """Decode a COCO compressed RLE string back to counts."""
    counts: list[int] = []
    p = 0
    n = len(text)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            if p >= n:
                raise ValueError("truncated compressed RLE string")
            c = ord(text[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


# --------------------------------------------------------------------------- label map <-> RLE dict
def label_map_to_rle_dict(labels: np.ndarray, class_names: Sequence[str] = CLASS_NAMES) -> dict[str, list[int]]:
    """Encode each foreground class of a label map as an RLE count list."""
    arr = np.asarray(labels, dtype=np.uint8)
    out: dict[str, list[int]] = {}
    for class_id in range(1, len(class_names)):
        mask = arr == class_id
        if mask.any():
            out[class_names[class_id]] = mask_to_rle(mask)
    return out


def rle_dict_to_label_map(
    rle_dict: dict[str, Sequence[int]], height: int, width: int, class_names: Sequence[str] = CLASS_NAMES
) -> np.ndarray:
    """Decode a ``{class_name: rle_counts}`` dict into a class-index label map."""
    out = np.zeros((height, width), dtype=np.uint8)
    name_to_id = {name: i for i, name in enumerate(class_names)}
    for name, counts in rle_dict.items():
        if name not in name_to_id:
            raise KeyError(f"unknown class name in RLE dict: {name!r}")
        class_id = name_to_id[name]
        if class_id == 0:
            continue
        mask = rle_to_mask(counts, height, width)
        out[mask] = class_id
    return out


# --------------------------------------------------------------------------- polygons
def _polygon_area(poly: Sequence[tuple[float, float]]) -> float:
    """Shoelace signed area (positive for outer boundaries with y pointing down)."""
    n = len(poly)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _douglas_peucker(points: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    if len(points) <= 2 or tol <= 0:
        return points
    start, end = np.asarray(points[0], dtype=float), np.asarray(points[-1], dtype=float)
    segment = end - start
    seg_len = float(np.hypot(*segment))
    best_dist, best_idx = -1.0, 0
    for i in range(1, len(points) - 1):
        p = np.asarray(points[i], dtype=float)
        if seg_len < 1e-9:
            dist = float(np.hypot(*(p - start)))
        else:
            dist = abs(float(segment[0] * (p[1] - start[1]) - segment[1] * (p[0] - start[0]))) / seg_len
        if dist > best_dist:
            best_dist, best_idx = dist, i
    if best_dist <= tol:
        return [points[0], points[-1]]
    left = _douglas_peucker(points[: best_idx + 1], tol)
    right = _douglas_peucker(points[best_idx:], tol)
    return left[:-1] + right


def _simplify_closed_loop(loop: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    if tol <= 0 or len(loop) <= 4:
        return loop
    pts = np.asarray(loop, dtype=float)
    far = int(np.argmax(np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])))
    chain_a = loop[: far + 1]
    chain_b = loop[far:] + [loop[0]]
    simp_a = _douglas_peucker(chain_a, tol)
    simp_b = _douglas_peucker(chain_b, tol)
    out = simp_a[:-1] + simp_b[:-1]
    return out if len(out) >= 3 else loop


def mask_to_polygons(mask: np.ndarray, min_area: float = 1.0, simplify_tol: float = 0.0) -> list[list[tuple[int, int]]]:
    """Trace exact pixel-edge polygons of a binary mask.

    Coordinates are **pixel corners** (pixel ``(x, y)`` covers ``[x, x+1] x [y, y+1]``).
    Outer boundaries have positive signed area, holes negative area. Optional Douglas-Peucker
    simplification with tolerance ``simplify_tol`` (pixels).
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    height, width = arr.shape
    padded = np.zeros((height + 2, width + 2), dtype=bool)
    padded[1:-1, 1:-1] = arr
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add(a: tuple[int, int], b: tuple[int, int]) -> None:
        edges.setdefault(a, []).append(b)

    ys, xs = np.nonzero(arr)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        if not padded[y, x + 1]:
            add((x, y), (x + 1, y))
        if not padded[y + 1, x + 2]:
            add((x + 1, y), (x + 1, y + 1))
        if not padded[y + 2, x + 1]:
            add((x + 1, y + 1), (x, y + 1))
        if not padded[y + 1, x]:
            add((x, y + 1), (x, y))

    loops: list[list[tuple[int, int]]] = []
    while edges:
        start = next(iter(edges))
        first_end = edges[start].pop()
        if not edges[start]:
            del edges[start]
        loop = [start]
        prev = start
        cur = first_end
        while cur != start:
            loop.append(cur)
            candidates = edges.get(cur)
            if not candidates:
                break
            if len(candidates) == 1:
                nxt = candidates.pop()
            else:
                dx_in, dy_in = cur[0] - prev[0], cur[1] - prev[1]
                best_i, best_turn = 0, -1e9
                for i, cand in enumerate(candidates):
                    dx_out, dy_out = cand[0] - cur[0], cand[1] - cur[1]
                    turn = dx_in * dy_out - dy_in * dx_out  # >0 = right turn (hug the shape)
                    if turn > best_turn:
                        best_turn, best_i = turn, i
                nxt = candidates.pop(best_i)
            if not candidates:
                del edges[cur]
            prev, cur = cur, nxt
        if len(loop) >= 3:
            loops.append(loop)

    polygons: list[list[tuple[int, int]]] = []
    for loop in loops:
        if abs(_polygon_area(loop)) < min_area:
            continue
        if simplify_tol > 0:
            simplified = _simplify_closed_loop([(float(x), float(y)) for x, y in loop], simplify_tol)
            polygons.append([(int(round(x)), int(round(y))) for x, y in simplified])
        else:
            polygons.append(loop)
    return polygons


def _fill_polygon_even_odd(out: np.ndarray, polygon: Sequence[Sequence[float]], value: bool) -> None:
    """Scanline even-odd polygon fill using pixel centres (pixel ``(x, y)`` centre = corner ``(x+0.5, y+0.5)``)."""
    pts = [(float(x), float(y)) for x, y in polygon]
    n = len(pts)
    if n < 3:
        return
    height, width = out.shape
    ys = [p[1] for p in pts]
    y_start = max(0, int(np.floor(min(ys) - 0.5)))
    y_end = min(height - 1, int(np.ceil(max(ys) - 0.5)))
    for y in range(y_start, y_end + 1):
        yc = y + 0.5
        crossings: list[float] = []
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if (y1 <= yc < y2) or (y2 <= yc < y1):
                t = (yc - y1) / (y2 - y1)
                crossings.append(x1 + t * (x2 - x1))
        if len(crossings) < 2:
            continue
        crossings.sort()
        for k in range(0, len(crossings) - 1, 2):
            xa, xb = crossings[k], crossings[k + 1]
            px0 = max(0, int(np.ceil(xa - 0.5)))
            px1 = min(width - 1, int(np.floor(xb - 0.5)))
            if px1 >= px0:
                out[y, px0: px1 + 1] = value


def polygons_to_mask(
    polygons: Sequence[Sequence[Sequence[float]]], height: int, width: int
) -> np.ndarray:
    """Rasterise pixel-corner polygons (outer loops positive area, holes negative) to a boolean mask.

    Uses an exact even-odd scanline fill at pixel centres, so axis-aligned masks round-trip losslessly.
    """
    out = np.zeros((int(height), int(width)), dtype=bool)
    areas = [(_polygon_area([(float(x), float(y)) for x, y in p]), p) for p in polygons]
    for area, poly in areas:
        if area >= 0:
            _fill_polygon_even_odd(out, poly, True)
    for area, poly in areas:
        if area < 0:
            _fill_polygon_even_odd(out, poly, False)
    return out


def polygons_to_label_map(
    polygons_by_class: dict[str, Sequence[Sequence[Sequence[float]]]], height: int, width: int,
    class_names: Sequence[str] = CLASS_NAMES,
) -> np.ndarray:
    """Rasterise ``{class_name: [polygon, ...]}`` into a class-index label map."""
    out = np.zeros((int(height), int(width)), dtype=np.uint8)
    name_to_id = {name: i for i, name in enumerate(class_names)}
    for name, polys in polygons_by_class.items():
        if name not in name_to_id:
            raise KeyError(f"unknown class name in polygon dict: {name!r}")
        if name_to_id[name] == 0:
            continue
        mask = polygons_to_mask(polys, height, width)
        out[mask] = name_to_id[name]
    return out


def label_map_to_polygons(
    labels: np.ndarray, simplify_tol: float = 0.0, min_area: float = 1.0,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, list[list[tuple[int, int]]]]:
    """Trace foreground classes of a label map into ``{class_name: [polygon, ...]}``."""
    arr = np.asarray(labels, dtype=np.uint8)
    out: dict[str, list[list[tuple[int, int]]]] = {}
    for class_id in range(1, min(len(class_names), NUM_CLASSES)):
        mask = arr == class_id
        if not mask.any():
            continue
        polys = mask_to_polygons(mask, min_area=min_area, simplify_tol=simplify_tol)
        if polys:
            out[class_names[class_id]] = polys
    return out


def validate_mask(mask: Any, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Validate a label map: 2-D uint8 with values in ``[0, num_classes)``."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    if arr.size and (arr.min() < 0 or arr.max() >= num_classes):
        raise ValueError(f"mask values must be within [0, {num_classes - 1}], got [{arr.min()}, {arr.max()}]")
    return arr.astype(np.uint8)
