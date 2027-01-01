import numpy as np
import pytest

from seg_suite.components import connected_components
from seg_suite.morphology import (
    binary_close,
    binary_open,
    dilate,
    erode,
    fill_holes,
    label_statistics,
    largest_component,
    postprocess_labels,
    remove_small_components,
)


def test_dilate_and_erode_square_kernel():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    d = dilate(mask, 1)
    assert d.sum() == 9 and d[1:4, 1:4].all()
    e = erode(d, 1)
    assert e.sum() == 1 and e[2, 2]
    assert dilate(mask, 0).sum() == 1
    assert not erode(mask, 1).any()


def test_open_removes_speck_and_close_fills_gap():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:9, 1:9] = True
    mask[1:9, 5] = False  # 1-px vertical gap
    mask[0, 9] = True     # isolated speck
    closed = binary_close(mask, 1)
    assert closed[4, 5] and closed[0, 9]  # gap filled (speck also dilated)
    opened = binary_open(mask, 1)
    assert not opened[0, 9]  # speck removed
    assert opened[4, 4] and not opened[4, 5]


def test_fill_holes_only_fills_enclosed_background():
    mask = np.zeros((9, 9), dtype=bool)
    mask[1:8, 1:8] = True
    mask[3:6, 3:6] = False
    filled = fill_holes(mask)
    assert filled[3:6, 3:6].all()
    assert not filled[0, 0]
    empty = np.zeros((4, 4), dtype=bool)
    assert fill_holes(empty).sum() == 0


def test_remove_small_components_and_largest_component():
    mask = np.zeros((10, 12), dtype=bool)
    mask[1:4, 1:4] = True   # 9 px
    mask[7, 9] = True       # 1 px speck
    cleaned = remove_small_components(mask, 5)
    assert cleaned.sum() == 9 and not cleaned[7, 9]
    assert remove_small_components(mask, 1).sum() == 10
    biggest = largest_component(mask)
    assert biggest.sum() == 9


def test_postprocess_labels_fills_holes_without_stealing_neighbours():
    labels = np.zeros((24, 24), dtype=np.uint8)
    labels[2:10, 2:10] = 4      # hazard_zone block
    labels[5:7, 5:7] = 0        # hole inside it
    labels[12:22, 12:22] = 3    # pole block
    labels[14:16, 13:16] = 2    # corrosion patch on the edge of the pole area
    labels[0, 0] = 1            # single-pixel crack speck (should disappear)
    out = postprocess_labels(labels, min_area=5, close_radius=0, fill=True)
    assert (out[5:7, 5:7] == 4).all(), "hole inside hazard_zone should be filled"
    assert (out[0, 0] == 0), "1-px crack speck should be removed"
    assert (out[14:16, 13:16] == 2).all(), "corrosion patch must keep its pixels"
    assert (out[12:22, 12:22] == 3).sum() == 100 - 6
    with pytest.raises(ValueError):
        postprocess_labels(np.zeros((2, 2, 2), dtype=np.uint8))


def test_label_statistics_counts_components():
    labels = np.zeros((10, 10), dtype=np.uint8)
    labels[1:3, 1:3] = 1
    labels[5:8, 5:8] = 1
    labels[0, 9] = 2
    stats = label_statistics(labels)
    assert stats["1"]["components"] == 2 and stats["1"]["pixels"] == 13 and stats["1"]["largest_component"] == 9
    assert stats["2"]["components"] == 1 and stats["3"]["components"] == 0
    # sanity: component count agrees with CCL
    _, comps = connected_components(labels == 1)
    assert len(comps) == 2
