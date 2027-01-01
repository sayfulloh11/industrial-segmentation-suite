import numpy as np
import pytest

from seg_suite.codecs import (
    decode_rle_string,
    encode_rle_string,
    label_map_to_polygons,
    label_map_to_rle_dict,
    mask_to_polygons,
    mask_to_rle,
    polygons_to_label_map,
    polygons_to_mask,
    rle_dict_to_label_map,
    rle_to_mask,
    validate_mask,
)


def _random_mask(seed=0, h=37, w=53, p=0.3):
    return np.random.default_rng(seed).random((h, w)) < p


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rle_roundtrip_random_masks(seed):
    mask = _random_mask(seed)
    counts = mask_to_rle(mask)
    restored = rle_to_mask(counts, *mask.shape)
    assert np.array_equal(mask, restored)


def test_rle_roundtrip_edge_cases():
    empty = np.zeros((5, 7), dtype=bool)
    full = np.ones((5, 7), dtype=bool)
    assert mask_to_rle(empty) == [35]
    assert rle_to_mask([35], 5, 7).sum() == 0
    assert mask_to_rle(full) == [0, 35]
    assert rle_to_mask([0, 35], 5, 7).all()
    # column-major order matters: single pixel at (x=1, y=0) in a 3x2 mask
    mask = np.zeros((3, 2), dtype=bool)
    mask[0, 1] = True
    counts = mask_to_rle(mask)
    assert np.array_equal(rle_to_mask(counts, 3, 2), mask)
    with pytest.raises(ValueError):
        rle_to_mask([5, 5], 3, 2)  # sums to 10 != 6
    with pytest.raises(ValueError):
        rle_to_mask([-1, 7], 3, 2)
    with pytest.raises(ValueError):
        mask_to_rle(np.zeros((2, 2, 2), dtype=bool))


@pytest.mark.parametrize("seed", [3, 4])
def test_compressed_rle_string_roundtrip(seed):
    counts = mask_to_rle(_random_mask(seed, h=41, w=61, p=0.25))
    assert decode_rle_string(encode_rle_string(counts)) == counts


def test_compressed_rle_string_large_counts_and_units():
    counts = [0, 1, 100000, 5, 3, 250000, 7]
    assert decode_rle_string(encode_rle_string(counts)) == counts
    assert decode_rle_string(encode_rle_string([64])) == [64]
    with pytest.raises(ValueError):
        decode_rle_string(chr(48 + 0x10 + 0x20))  # continuation bit set but string ends


def test_label_map_rle_dict_roundtrip():
    labels = np.zeros((20, 24), dtype=np.uint8)
    labels[2:6, 3:9] = 1
    labels[10:18, 12:22] = 4
    rle = label_map_to_rle_dict(labels)
    assert set(rle) == {"crack", "hazard_zone"}
    restored = rle_dict_to_label_map(rle, 20, 24)
    assert np.array_equal(restored, labels)
    with pytest.raises(KeyError):
        rle_dict_to_label_map({"not_a_class": [1, 2]}, 2, 2)


def test_polygons_exact_roundtrip_for_rectangles_and_holes():
    mask = np.zeros((12, 14), dtype=bool)
    mask[2:5, 3:9] = True     # 3x6 rectangle
    mask[6:11, 6:13] = True   # 5x7 rectangle
    polys = mask_to_polygons(mask)
    assert len(polys) == 2
    assert np.array_equal(polygons_to_mask(polys, 12, 14), mask)

    donut = np.ones((9, 9), dtype=bool)
    donut[3:6, 3:6] = False   # hole
    polys = mask_to_polygons(donut)
    assert len(polys) == 2, "expected one outer boundary and one hole"
    areas = sorted(abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1]
                         for i in range(len(p))) / 2) for p in polys)
    assert areas == [9.0, 81.0]  # hole 3x3, outer 9x9
    assert np.array_equal(polygons_to_mask(polys, 9, 9), donut)


def test_polygon_simplification_reduces_vertices():
    yy, xx = np.mgrid[0:40, 0:40]
    circle = (yy - 20) ** 2 + (xx - 20) ** 2 <= 12 ** 2
    polys = mask_to_polygons(circle)
    simplified = mask_to_polygons(circle, simplify_tol=1.5)
    assert len(simplified[0]) < len(polys[0])
    approx = polygons_to_mask(simplified, 40, 40)
    inter = (approx & circle).sum()
    union = (approx | circle).sum()
    assert inter / union > 0.9


def test_label_map_polygons_roundtrip_and_validation():
    labels = np.zeros((16, 18), dtype=np.uint8)
    labels[1:4, 2:8] = 1
    labels[8:14, 9:16] = 2
    by_class = label_map_to_polygons(labels)
    assert set(by_class) == {"crack", "corrosion"}
    restored = polygons_to_label_map(by_class, 16, 18)
    assert np.array_equal(restored, labels)
    with pytest.raises(KeyError):
        polygons_to_label_map({"unknown": [[[0, 0], [1, 0], [1, 1]]]}, 4, 4)
    assert validate_mask(labels).dtype == np.uint8
    with pytest.raises(ValueError):
        validate_mask(np.full((2, 2), 9))
    with pytest.raises(ValueError):
        validate_mask(np.zeros((2, 2, 2)))
