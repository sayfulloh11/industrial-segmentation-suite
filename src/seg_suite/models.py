"""Segmenter interface and backends.

* :class:`ReferenceRuleSegmenter` — deterministic, dependency-light rule baseline calibrated to the
  synthetic palette: colour rules for corrosion / pole / hazard-yellow, an adaptive-darkness rule
  with a thinness filter for cracks, and morphological closing that absorbs hazard stripes.
  It is a classical CV baseline, **not** a trained segmentation model.
* :class:`TorchvisionSegmenter` — optional adapter around a torchvision DeepLabV3 model
  (lazy import, VOC weights); a caller-supplied ``voc_to_class`` mapping projects VOC classes onto
  the seg_suite taxonomy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

from .components import connected_components
from .metrics import boundary_map
from .morphology import binary_close
from .taxonomy import CLASS_NAMES

POLE_PROTOTYPE = (96.0, 88.0, 78.0)
POLE_TOLERANCE = 32.0


def _as_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {arr.shape}")
    return arr.astype(np.float32)


def _box_mean(values: np.ndarray, kernel: int) -> np.ndarray:
    """Mean over a ``kernel x kernel`` window using an integral image (edge-replicated padding)."""
    kernel = int(kernel) | 1
    pad = kernel // 2
    h, w = values.shape
    padded = np.pad(values, pad, mode="edge")
    cs = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    total = cs[kernel: kernel + h, kernel: kernel + w] - cs[0:h, kernel: kernel + w] \
        - cs[kernel: kernel + h, 0:w] + cs[0:h, 0:w]
    return total / float(kernel * kernel)


class Segmenter(ABC):
    """Common segmenter interface used by the CLI, demo pipeline and service."""

    name: str = "base"
    class_names: tuple[str, ...] = CLASS_NAMES

    @abstractmethod
    def predict(self, image: np.ndarray | Image.Image) -> np.ndarray:
        """Return a ``uint8`` label map (``H x W``) with values in ``[0, num_classes)``."""

    def warmup(self) -> None:
        try:
            self.predict(np.zeros((64, 64, 3), dtype=np.uint8))
        except Exception:  # pragma: no cover
            pass

    def info(self) -> dict:
        return {"name": self.name, "num_classes": len(self.class_names), "class_names": list(self.class_names)}


class ReferenceRuleSegmenter(Segmenter):
    """Rule-based classical baseline (no training): colour + adaptive-darkness rules."""

    name = "reference-rule"
    class_names = CLASS_NAMES

    def __init__(
        self,
        crack_darkness: float = 30.0,
        crack_window: int = 17,
        crack_min_area: int = 12,
        crack_max_thickness: float = 14.0,
        hazard_close_radius: int = 5,
        pole_tolerance: float = POLE_TOLERANCE,
    ) -> None:
        self.crack_darkness = float(crack_darkness)
        self.crack_window = int(crack_window) | 1
        self.crack_min_area = int(crack_min_area)
        self.crack_max_thickness = float(crack_max_thickness)
        self.hazard_close_radius = int(hazard_close_radius)
        self.pole_tolerance = float(pole_tolerance)

    def _crack_mask(self, rgb: np.ndarray, taken: np.ndarray) -> np.ndarray:
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        local = _box_mean(lum, self.crack_window)
        dark = ((local - lum) > self.crack_darkness) & (taken == 0)
        if not dark.any():
            return dark
        # Keep only thin, connected structures: drop specks and reject thick blobs
        # (estimated thickness = 2 * area / boundary_pixels).
        labels, comps = connected_components(dark)
        boundary = boundary_map(dark)
        keep = np.zeros(len(comps) + 1, dtype=bool)
        for comp in comps:
            if comp.area < self.crack_min_area:
                continue
            region = labels[comp.y1: comp.y2, comp.x1: comp.x2] == comp.label
            b_count = int(boundary[comp.y1: comp.y2, comp.x1: comp.x2][region].sum())
            thickness = 2.0 * comp.area / max(1, b_count)
            if thickness <= self.crack_max_thickness:
                keep[comp.label] = True
        return keep[labels]

    def predict(self, image: np.ndarray | Image.Image) -> np.ndarray:
        rgb = _as_rgb_array(image)
        height, width = rgb.shape[:2]
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        labels = np.zeros((height, width), dtype=np.uint8)

        # pole: colour prototype distance
        diff = rgb - np.asarray(POLE_PROTOTYPE, dtype=np.float32).reshape(1, 1, 3)
        pole = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) <= self.pole_tolerance
        labels[pole] = CLASS_NAMES.index("pole")

        # corrosion: rusty orange-brown
        rust = (r >= 85) & (r - b >= 55) & (r - g >= 22) & (g - b >= 12) & (b <= 120)
        labels[rust] = CLASS_NAMES.index("corrosion")

        # hazard_zone: yellow paint, closed to absorb the dark diagonal stripes
        yellow = (r >= 165) & (g >= 135) & (b <= 105) & (r - b >= 105) & (np.abs(r - g) <= 70)
        if self.hazard_close_radius > 0 and yellow.any():
            yellow = binary_close(yellow, self.hazard_close_radius)
        labels[yellow] = CLASS_NAMES.index("hazard_zone")

        # crack: dark thin structures relative to the local background
        labels[self._crack_mask(rgb, labels)] = CLASS_NAMES.index("crack")
        return labels


class TorchvisionSegmenter(Segmenter):
    """Optional torchvision DeepLabV3 adapter (lazy import of torch / torchvision).

    ``voc_to_class`` maps VOC class ids (0..20) to seg_suite class ids; unmapped classes become
    background (0). Example: ``{15: 0}``-style mappings depend on your own taxonomy needs.
    """

    name = "torchvision-deeplabv3"

    def __init__(self, weights: str = "DEFAULT", voc_to_class: dict[int, int] | None = None,
                 device: str = "cpu", input_size: int = 520) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from torchvision.models.segmentation import (  # type: ignore[import-not-found]
                DeepLabV3_ResNet50_Weights,
                deeplabv3_resnet50,
            )
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "TorchvisionSegmenter requires the optional dependency: pip install -e '.[torch]'"
            ) from exc
        self._torch = torch
        self._weights = DeepLabV3_ResNet50_Weights.DEFAULT if weights == "DEFAULT" else weights
        self._model = deeplabv3_resnet50(weights=self._weights).to(device).eval()
        self._device = device
        self._input_size = int(input_size)
        lut = np.zeros(256, dtype=np.uint8)
        for voc_id, class_id in (voc_to_class or {}).items():
            lut[int(voc_id)] = np.uint8(class_id)
        self._lut = lut

    def predict(self, image: np.ndarray | Image.Image) -> np.ndarray:
        torch = self._torch
        pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        width, height = pil.size
        resized = pil.resize((self._input_size, self._input_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(tensor)["out"][0]
        pred = torch.argmax(logits, dim=0).to("cpu").numpy().astype(np.uint8)
        mapped = self._lut[pred]
        out = Image.fromarray(mapped, mode="L").resize((width, height), Image.NEAREST)
        return np.asarray(out, dtype=np.uint8)


def build_segmenter(backend: str = "reference") -> Segmenter:
    backend = (backend or "reference").lower()
    if backend in ("reference", "reference-rule", "rule"):
        return ReferenceRuleSegmenter()
    if backend == "torchvision":
        return TorchvisionSegmenter()
    raise ValueError(f"unknown segmenter backend: {backend!r} (choose reference or torchvision)")
