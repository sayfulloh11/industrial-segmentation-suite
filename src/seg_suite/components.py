"""Connected-component labelling for binary masks (row-run union-find, NumPy only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Component:
    """Summary statistics of one 4-connected component (half-open bbox)."""

    label: int
    area: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def bbox_area(self) -> int:
        return self.width * self.height

    @property
    def solidity(self) -> float:
        return float(self.area) / float(self.bbox_area) if self.bbox_area > 0 else 0.0

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[Component]]:
    """Label 4-connected components of a 2-D boolean mask.

    Returns ``(labels, components)``: ``labels`` has 0 for background and 1..K for components,
    ``components`` is ordered by label.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if height == 0 or width == 0 or not mask.any():
        return labels, []

    parent: list[int] = [0]

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if ra < rb:
            parent[rb] = ra
            return ra
        parent[ra] = rb
        return rb

    label_count = 0
    runs_prev: list[tuple[int, int, int]] = []
    padding = np.zeros(width + 2, dtype=np.int8)
    for y in range(height):
        row = mask[y]
        if not row.any():
            runs_prev = []
            continue
        padding[1:-1] = row
        diff = np.diff(padding)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        runs_cur: list[tuple[int, int, int]] = []
        j = 0
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
            label = 0
            while j < len(runs_prev) and runs_prev[j][1] <= start:
                j += 1
            k = j
            while k < len(runs_prev) and runs_prev[k][0] < end:
                other = runs_prev[k][2]
                label = other if label == 0 else union(label, other)
                k += 1
            if label == 0:
                label_count += 1
                parent.append(label_count)
                label = label_count
            else:
                label = find(label)
            labels[y, start:end] = label
            runs_cur.append((start, end, label))
        runs_prev = runs_cur

    if label_count == 0:
        return labels, []

    roots = np.array([find(i) for i in range(label_count + 1)], dtype=np.int32)
    unique_roots, remap = np.unique(roots[1:], return_inverse=True)
    new_labels = np.zeros(label_count + 1, dtype=np.int32)
    new_labels[1:] = remap.astype(np.int32) + 1
    labels = new_labels[labels]
    num = int(unique_roots.size)

    ys, xs = np.nonzero(labels)
    labs = labels[ys, xs]
    area = np.bincount(labs, minlength=num + 1)
    x1 = np.full(num + 1, width, dtype=np.int64)
    y1 = np.full(num + 1, height, dtype=np.int64)
    x2 = np.zeros(num + 1, dtype=np.int64)
    y2 = np.zeros(num + 1, dtype=np.int64)
    np.minimum.at(x1, labs, xs)
    np.minimum.at(y1, labs, ys)
    np.maximum.at(x2, labs, xs)
    np.maximum.at(y2, labs, ys)
    components = [
        Component(label=label, area=int(area[label]), x1=int(x1[label]), y1=int(y1[label]),
                  x2=int(x2[label]) + 1, y2=int(y2[label]) + 1)
        for label in range(1, num + 1)
    ]
    return labels, components
