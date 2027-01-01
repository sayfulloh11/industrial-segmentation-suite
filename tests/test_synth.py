import numpy as np
import pytest

from seg_suite.synth import SegSceneConfig, SyntheticIndustrialScene
from seg_suite.taxonomy import CLASS_IDS


def test_render_is_deterministic_and_shaped():
    cfg = SegSceneConfig(width=128, height=128, num_images=2, seed=3, blur_every=0)
    a = SyntheticIndustrialScene(cfg).render(1)
    b = SyntheticIndustrialScene(cfg).render(1)
    assert a[0].shape == (128, 128, 3) and a[0].dtype == np.uint8
    assert a[1].shape == (128, 128) and a[1].dtype == np.uint8
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    other = SyntheticIndustrialScene(SegSceneConfig(width=128, height=128, num_images=2, seed=4, blur_every=0)).render(1)
    assert not np.array_equal(a[0], other[0])


def test_every_scene_contains_all_foreground_classes(full_scene):
    for idx in range(full_scene.config.num_images):
        image, mask = full_scene.render(idx)
        present = set(np.unique(mask).tolist())
        assert present == {0, 1, 2, 3, 4}, f"image {idx} classes {present}"
        for name in ("crack", "corrosion", "pole", "hazard_zone"):
            assert (mask == CLASS_IDS[name]).sum() > 50, f"{name} too small in image {idx}"
        assert image.shape[:2] == mask.shape


def test_scene_bounds_and_config_validation():
    scene = SyntheticIndustrialScene(SegSceneConfig(width=128, height=128, num_images=2, seed=1))
    with pytest.raises(IndexError):
        scene.render(2)
    assert [i for i, _, _ in scene.items()] == [0, 1]
    with pytest.raises(ValueError):
        SyntheticIndustrialScene(SegSceneConfig(width=40, height=40))


def test_blurred_frames_differ_statistically():
    scene = SyntheticIndustrialScene(SegSceneConfig(width=160, height=128, num_images=2, seed=8, blur_every=2,
                                                    noise_sigma=6.0))
    sharp = scene.render(0)[0].astype(np.float32)
    blurred = scene.render(1)[0].astype(np.float32)
    hf_sharp = np.abs(np.diff(sharp, axis=1)).mean()
    hf_blur = np.abs(np.diff(blurred, axis=1)).mean()
    assert hf_sharp != pytest.approx(hf_blur, rel=1e-3)
