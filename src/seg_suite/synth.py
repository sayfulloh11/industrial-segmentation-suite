"""Deterministic synthetic industrial-inspection scenes with pixel-accurate ground-truth masks.

Each 256x256 scene paints a noisy concrete slab with four defects/structures:
crack (jagged thin line), corrosion (rust blob), pole (vertical post) and hazard_zone
(yellow/black striped plate). The label mask is produced from the exact geometry drawn,
so masks are pixel-accurate; camera noise and occasional light blur make perfect prediction
unrealistic.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .taxonomy import CLASS_IDS

# Drawing palette (RGB) — the reference rule segmenter in models.py is calibrated to these colours.
CONCRETE = (168, 168, 162)
CRACK = (46, 58, 86)
CORROSION = (160, 86, 40)
CORROSION_DARK = (138, 74, 38)
POLE = (96, 88, 78)
POLE_HIGHLIGHT = (108, 99, 87)
HAZARD_YELLOW = (246, 204, 28)
HAZARD_STRIPE = (36, 36, 40)


@dataclass
class SegSceneConfig:
    width: int = 256
    height: int = 256
    num_images: int = 6
    seed: int = 11
    noise_sigma: float = 8.0
    blur_every: int = 3  # every N-th image gets a light motion blur (0 disables)


def _blob_polygon(cx: float, cy: float, r: float, rng: np.random.Generator, n: int = 14) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.1, 0.1, size=n)
    radii = r * rng.uniform(0.72, 1.22, size=n)
    return [(float(cx + rr * np.cos(a)), float(cy + rr * np.sin(a))) for a, rr in zip(angles, radii, strict=True)]


def _jagged_crack(start: tuple[float, float], angle: float, length: float, rng: np.random.Generator,
                  steps: int = 14, jitter: float = 5.0) -> list[tuple[float, float]]:
    """Random-walk polyline around a main direction (pixel coordinates)."""
    pts = [start]
    x, y = start
    base_dx, base_dy = np.cos(angle), np.sin(angle)
    step = length / steps
    for i in range(1, steps + 1):
        wobble = float(rng.uniform(-jitter, jitter)) * (1.0 if i % 2 else -1.0)
        x = start[0] + base_dx * step * i - base_dy * wobble
        y = start[1] + base_dy * step * i + base_dx * wobble
        pts.append((float(x), float(y)))
    return pts


class SyntheticIndustrialScene:
    """Seeded generator of ``(image, label_mask)`` pairs."""

    def __init__(self, config: SegSceneConfig | None = None) -> None:
        self.config = config or SegSceneConfig()
        if self.config.width < 96 or self.config.height < 96:
            raise ValueError("scene width and height must be at least 96 px")

    def _concrete_background(self, index: int) -> np.ndarray:
        cfg = self.config
        h, w = cfg.height, cfg.width
        rng = np.random.default_rng(cfg.seed * 1009 + index * 17 + 3)
        base = np.zeros((h, w, 3), dtype=np.float32)
        # vertical gradient + low-frequency blotches + fine grain
        gradient = np.linspace(-6.0, 6.0, h, dtype=np.float32)[:, None]
        coarse = rng.integers(-11, 12, size=(8, 8)).astype(np.float32)
        blotch = np.asarray(
            Image.fromarray(coarse + 128.0, mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32
        ) - 128.0
        grain = rng.normal(0.0, 5.0, size=(h, w)).astype(np.float32)
        for c in range(3):
            base[..., c] = CONCRETE[c] + gradient + blotch + grain * (1.0 if c < 2 else 0.9)
        return base

    def render(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Render scene ``index``; returns ``(rgb uint8 HxWx3, label mask uint8 HxW)``."""
        cfg = self.config
        if not 0 <= index < cfg.num_images:
            raise IndexError(f"image index {index} out of range 0..{cfg.num_images - 1}")
        w, h = cfg.width, cfg.height
        rng = np.random.default_rng(cfg.seed * 7919 + index * 101 + 1)

        image = Image.fromarray(np.clip(self._concrete_background(index), 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(image)
        mask_img = Image.new("L", (w, h), 0)
        mdraw = ImageDraw.Draw(mask_img)

        # ---- pole (right band, full height from a bit below the top edge)
        pw = int(round(rng.uniform(0.085, 0.11) * w))
        px0 = int(round(rng.uniform(0.70, 0.78) * w))
        py0 = int(round(rng.uniform(0.05, 0.14) * h))
        px0 = min(px0, w - pw - 2)
        draw.rectangle([px0, py0, px0 + pw, h - 1], fill=POLE)
        draw.rectangle([px0, py0, px0 + max(2, int(0.34 * pw)), h - 1], fill=POLE_HIGHLIGHT)
        mdraw.rectangle([px0, py0, px0 + pw, h - 1], fill=CLASS_IDS["pole"])

        # ---- corrosion (rust blobs, upper-left area)
        cx = rng.uniform(0.13, 0.34) * w
        cy = rng.uniform(0.13, 0.32) * h
        r = rng.uniform(0.055, 0.08) * w
        poly = _blob_polygon(cx, cy, r, rng)
        draw.polygon(poly, fill=CORROSION)
        mdraw.polygon(poly, fill=CLASS_IDS["corrosion"])
        inner = _blob_polygon(cx + 0.15 * r, cy + 0.1 * r, 0.45 * r, rng, n=10)
        draw.polygon(inner, fill=CORROSION_DARK)
        small = _blob_polygon(cx + 1.15 * r, cy + 0.55 * r, 0.42 * r, rng, n=10)
        draw.polygon(small, fill=CORROSION)
        mdraw.polygon(small, fill=CLASS_IDS["corrosion"])

        # ---- hazard_zone (yellow/black striped plate, top centre)
        hw = int(round(rng.uniform(0.20, 0.25) * w))
        hh = int(round(rng.uniform(0.13, 0.17) * h))
        hx = int(round(rng.uniform(0.37, 0.43) * w))
        hy = int(round(rng.uniform(0.07, 0.15) * h))
        hx = min(hx, px0 - hw - 4)
        tile = Image.new("RGB", (hw, hh), HAZARD_YELLOW)
        tdraw = ImageDraw.Draw(tile)
        for offset in range(-hh, hw + hh, 14):
            tdraw.line([(offset, hh), (offset + hh, 0)], fill=HAZARD_STRIPE, width=5)
        image.paste(tile, (hx, hy))
        mdraw.rectangle([hx, hy, hx + hw - 1, hy + hh - 1], fill=CLASS_IDS["hazard_zone"])

        # ---- crack (jagged line, lower-left area, with an optional branch)
        sx = rng.uniform(0.06, 0.26) * w
        sy = rng.uniform(0.42, 0.54) * h
        angle = rng.uniform(np.deg2rad(18), np.deg2rad(58))
        max_len_x = (0.64 * w - sx) / max(np.cos(angle), 0.25)
        max_len_y = (0.95 * h - sy) / max(np.sin(angle), 0.25)
        length = float(min(rng.uniform(0.34, 0.52) * w, max_len_x, max_len_y))
        line_w = int(rng.choice([2, 3]))
        pts = _jagged_crack((sx, sy), angle, length, rng)
        draw.line(pts, fill=CRACK, width=line_w)
        mdraw.line(pts, fill=CLASS_IDS["crack"], width=line_w)
        if rng.uniform() < 0.7 and len(pts) > 6:
            mid = pts[len(pts) // 2]
            branch = _jagged_crack(mid, angle - rng.uniform(0.6, 1.0), 0.45 * length, rng, steps=6, jitter=3.0)
            branch = [(min(x, 0.66 * w), min(y, 0.96 * h)) for x, y in branch]
            draw.line(branch, fill=CRACK, width=max(2, line_w - 1))
            mdraw.line(branch, fill=CLASS_IDS["crack"], width=max(2, line_w - 1))

        # ---- camera effects
        blur = cfg.blur_every > 0 and (index + 1) % cfg.blur_every == 0
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.7))
        frame_rng = np.random.default_rng(cfg.seed * 100003 + index * 7 + 5)
        sigma = cfg.noise_sigma * (1.4 if blur else 1.0)
        arr = np.asarray(image, dtype=np.float32) + frame_rng.normal(0.0, sigma, size=(h, w, 3))
        return np.clip(arr, 0, 255).astype(np.uint8), np.asarray(mask_img, dtype=np.uint8)

    def items(self) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        for idx in range(self.config.num_images):
            image, mask = self.render(idx)
            yield idx, image, mask
