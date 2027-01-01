"""Mask visualisation (colour maps, blends, error maps, panels) and matplotlib charts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .taxonomy import CLASS_COLORS_RGB, CLASS_NAMES, NUM_CLASSES  # noqa: E402

try:
    from matplotlib import font_manager

    _FONT_PATH = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
except Exception:  # pragma: no cover
    _FONT_PATH = None


def _font(size: int) -> ImageFont.ImageFont:
    if _FONT_PATH:
        try:
            return ImageFont.truetype(_FONT_PATH, size=size)
        except Exception:  # pragma: no cover
            pass
    return ImageFont.load_default()


def _color_lut() -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        lut[c] = CLASS_COLORS_RGB[c]
    return lut


def colorize_mask(mask: np.ndarray) -> Image.Image:
    """Map a class-index mask to an RGB image with the taxonomy palette."""
    arr = np.asarray(mask, dtype=np.uint8)
    return Image.fromarray(_color_lut()[arr], mode="RGB")


def blend_overlay(image: Image.Image | np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend class colours over the original image (background stays untouched)."""
    pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    base = np.asarray(pil, dtype=np.float32)
    arr = np.asarray(mask, dtype=np.uint8)
    colors = _color_lut()[arr].astype(np.float32)
    fg = (arr > 0)[..., None]
    out = np.where(fg, base * (1.0 - alpha) + colors * alpha, base)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def error_map(gt: np.ndarray, pred: np.ndarray) -> Image.Image:
    """Error visualisation: correct foreground = class colour, missed = red (FN), extra = blue (FP)."""
    gt_arr = np.asarray(gt, dtype=np.uint8)
    pred_arr = np.asarray(pred, dtype=np.uint8)
    out = np.full(gt_arr.shape + (3,), 242, dtype=np.uint8)
    for class_id in range(1, NUM_CLASSES):
        color = np.asarray(CLASS_COLORS_RGB[class_id], dtype=np.uint8)
        tp = (gt_arr == class_id) & (pred_arr == class_id)
        fn = (gt_arr == class_id) & (pred_arr != class_id)
        fp = (pred_arr == class_id) & (gt_arr != class_id)
        out[tp] = color
        out[fn] = (225, 45, 45)
        out[fp] = (45, 95, 225)
    return Image.fromarray(out, mode="RGB")


def _with_caption(tile: Image.Image, caption: str, font_size: int = 15, pad: int = 4) -> Image.Image:
    caption_h = font_size + 2 * pad
    canvas = Image.new("RGB", (tile.size[0], tile.size[1] + caption_h), (22, 25, 33))
    canvas.paste(tile.convert("RGB"), (0, caption_h))
    ImageDraw.Draw(canvas).text((6, pad), caption, fill=(232, 236, 244), font=_font(font_size))
    return canvas


def _grid(tiles: Sequence[Image.Image], cols: int, pad: int = 10, title: str | None = None,
          bg: tuple[int, int, int] = (16, 18, 24)) -> Image.Image:
    cell_w, cell_h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    header = 36 if title else 0
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad + header), bg)
    if title:
        ImageDraw.Draw(canvas).text((pad, 8), title, fill=(232, 236, 244), font=_font(18))
    for i, tile in enumerate(tiles):
        row, col = divmod(i, cols)
        canvas.paste(tile, (pad + col * (cell_w + pad), header + pad + row * (cell_h + pad)))
    return canvas


def make_panel(image: np.ndarray | Image.Image, gt: np.ndarray, pred: np.ndarray, title: str | None = None) -> Image.Image:
    """2x2 panel: input | ground truth / prediction | error map (FN red, FP blue)."""
    pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    font_size = max(13, pil.size[0] // 18)
    tiles = [
        _with_caption(pil, "input image", font_size),
        _with_caption(colorize_mask(gt), "ground truth", font_size),
        _with_caption(colorize_mask(pred), "prediction (post-processed)", font_size),
        _with_caption(error_map(gt, pred), "error map: red=FN, blue=FP", font_size),
    ]
    return _grid(tiles, cols=2, pad=8, title=title)


def make_inference_overlay(image: np.ndarray | Image.Image, pred: np.ndarray, title: str | None = None) -> Image.Image:
    """Side-by-side panel for real-image inference: input | mask overlay."""
    pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    font_size = max(13, pil.size[0] // 26)
    tiles = [
        _with_caption(pil, "input image", font_size),
        _with_caption(blend_overlay(pil, pred), "prediction (mask alpha 0.45)", font_size),
    ]
    return _grid(tiles, cols=2, pad=8, title=title)


def grid_of_panels(panels: Sequence[Image.Image], cols: int = 2, title: str | None = None) -> Image.Image:
    return _grid(panels, cols=cols, pad=8, title=title)


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: str | Path,
                          title: str = "Confusion matrix") -> None:
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    n = len(class_names)
    ax.set_xticks(range(n), class_names, rotation=25, ha="right")
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            value = int(cm_arr[i, j])
            ax.text(j, i, f"{value}\n({norm[i, j] * 100:.1f}%)", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised")
    _save(fig, path)


def plot_per_class_iou(per_class_raw: Sequence[dict], per_class_post: Sequence[dict], path: str | Path,
                       title: str = "Per-class IoU: raw vs post-processed") -> None:
    names = [r["class_name"] for r in per_class_raw]
    raw = [0.0 if r["iou"] is None else r["iou"] for r in per_class_raw]
    post = [0.0 if r["iou"] is None else r["iou"] for r in per_class_post]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    b1 = ax.bar(x - 0.19, raw, width=0.38, label="raw prediction", color="#8d99ae")
    b2 = ax.bar(x + 0.19, post, width=0.38, label="post-processed", color="#1f9d6b")
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("IoU")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_boundary_f1(raw_eval: dict, post_eval: dict, path: str | Path,
                     title: str = "Boundary F-score (tol 2 px) and mIoU") -> None:
    per_raw = raw_eval["per_class"]
    per_post = post_eval["per_class"]
    idx = [i for i, r in enumerate(per_raw) if i > 0]
    names = [per_raw[i]["class_name"] for i in idx]
    raw = [per_raw[i]["boundary_f1"] or 0.0 for i in idx]
    post = [per_post[i]["boundary_f1"] or 0.0 for i in idx]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    b1 = ax.bar(x - 0.19, raw, width=0.38, label="raw", color="#8d99ae")
    b2 = ax.bar(x + 0.19, post, width=0.38, label="post-processed", color="#2f6fed")
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("boundary F1")
    ax.set_title(f"{title}\nraw: mIoU {raw_eval['miou']:.3f} | post: mIoU {post_eval['miou']:.3f} | "
                 f"pixel acc {post_eval['pixel_accuracy']:.3f}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


__all__ = [
    "CLASS_NAMES", "colorize_mask", "blend_overlay", "error_map", "make_panel", "make_inference_overlay",
    "grid_of_panels", "plot_confusion_matrix", "plot_per_class_iou", "plot_boundary_f1",
]
