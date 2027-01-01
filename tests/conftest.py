from pathlib import Path

import pytest

from seg_suite.models import ReferenceRuleSegmenter
from seg_suite.synth import SegSceneConfig, SyntheticIndustrialScene

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_scene():
    return SyntheticIndustrialScene(SegSceneConfig(width=160, height=128, num_images=2, seed=11, blur_every=0))


@pytest.fixture(scope="session")
def full_scene():
    return SyntheticIndustrialScene(SegSceneConfig(num_images=3, seed=11))


@pytest.fixture(scope="session")
def segmenter():
    return ReferenceRuleSegmenter()


@pytest.fixture(scope="session")
def sample_image():
    """First synthetic scene image + mask (fast stand-in for service/CLI tests)."""
    scene = SyntheticIndustrialScene(SegSceneConfig(width=160, height=128, num_images=1, seed=5, blur_every=0))
    image, mask = scene.render(0)
    return image, mask
