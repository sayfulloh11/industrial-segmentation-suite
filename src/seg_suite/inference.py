"""Real-image inference runner (CLI ``infer``): overlays, mask statistics, latency, JSON/Markdown results."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import reporting
from .metrics import confusion_matrix
from .models import Segmenter
from .morphology import label_statistics, postprocess_labels
from .pipeline import dump_json
from .taxonomy import CLASS_NAMES, NUM_CLASSES

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class InferenceConfig:
    source_dir: Path
    out_dir: Path
    manifest: Path | None = None
    mask_dir: Path | None = None
    postprocess: bool = True
    min_area: int = 25
    close_radius: int = 2
    open_radius: int = 0
    repeats: int = 1
    note: str = ""


def _latency_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _load_manifest(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    return {s["file"]: s for s in data.get("samples", [])}


def _dominant_classes(shares: dict[str, float], threshold: float = 0.2) -> str:
    items = sorted(((k, v) for k, v in shares.items() if v >= threshold), key=lambda kv: -kv[1])
    if not items:
        return "—"
    return ", ".join(f"{k} {v:.1f}%" for k, v in items[:4])


def render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Real-image inference results — backend `{result['backend']}`")
    lines.append("")
    if result.get("note"):
        lines.append(f"> {result['note']}")
        lines.append("")
    lines.append("These are **real inference runs** on open-source sample images (sources and licenses in "
                 "`data/ATTRIBUTION.md`). The `reference-rule` backend is a classical colour/darkness rule baseline "
                 "calibrated on the synthetic palette — **not a trained model**. For images without ground truth, "
                 "only actual outputs (mask areas, class shares, component counts) and measured latency are reported.")
    lines.append("")
    lines.append(f"- Segmenter: `{result['backend']}` | post-processing: {result['postprocess']} "
                 f"(min_area={result['min_area']}, close_radius={result['close_radius']}, open_radius={result['open_radius']})")
    lines.append(f"- Images: {len(result['images'])} | mean latency {result['summary']['latency']['mean_ms']:.1f} ms, "
                 f"p50 {result['summary']['latency']['p50_ms']:.1f} ms (CPU, median of {result['repeats']} run(s), "
                 f"warm caches)")
    lines.append("")
    lines.append("| image | size | source / license | latency (ms) | dominant classes (pixel share) | instances | optional GT check |")
    lines.append("|---|---|---|---:|---|---|---|")
    for row in result["images"]:
        gt = row.get("mask_eval")
        gt_text = "—"
        if gt:
            gt_text = f"crack IoU {gt['crack_iou']:.3f}, Dice {gt['crack_dice']:.3f} (dataset mask)"
        instances = ", ".join(f"{k}:{v['components']}" for k, v in row["instances"].items() if v["components"]) or "—"
        source = f"{row.get('source_dataset', 'bundled sample')} / {row.get('license', 'see ATTRIBUTION.md')}"
        lines.append(f"| {row['image']} | {row['width']}×{row['height']} | {source} | {row['latency_ms']:.1f} | "
                     f"{_dominant_classes(row['pixel_share_pct'])} | {instances} | {gt_text} |")
    lines.append("")
    if result["images"] and any(r.get("mask_eval") for r in result["images"]):
        evals = [r["mask_eval"] for r in result["images"] if r.get("mask_eval")]
        mean_iou = float(np.mean([e["crack_iou"] for e in evals]))
        lines.append(f"**Real-mask check:** {len(evals)} image(s) ship with real ground-truth crack masks from the "
                     f"source dataset; the rule baseline reaches mean crack IoU **{mean_iou:.3f}** on them. "
                     "This is a real (not synthetic) measurement of the heuristic baseline — expected to be far "
                     "below a trained segmentation model.")
        lines.append("")
    return "\n".join(lines)


def run_inference(config: InferenceConfig, segmenter: Segmenter) -> dict[str, Any]:
    source = Path(config.source_dir)
    out_dir = Path(config.out_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"source directory not found: {source}")
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no images found in {source}")
    manifest = _load_manifest(config.manifest)

    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    segmenter.warmup()
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    for path in paths:
        with Image.open(path) as im:
            pil = im.convert("RGB")
        arr = np.asarray(pil)
        if config.repeats > 1:
            segmenter.predict(arr)  # untimed warmup call for this image shape
        runs_ms: list[float] = []
        raw = np.zeros(arr.shape[:2], dtype=np.uint8)
        for _ in range(max(1, int(config.repeats))):
            start = time.perf_counter()
            raw = segmenter.predict(arr)
            runs_ms.append((time.perf_counter() - start) * 1000.0)
        latency_ms = float(np.median(runs_ms))
        latencies.append(latency_ms)

        pred = postprocess_labels(raw, num_classes=NUM_CLASSES, min_area=config.min_area,
                                  close_radius=config.close_radius, open_radius=config.open_radius) \
            if config.postprocess else raw
        total_px = int(pred.size)
        pixel_counts = {CLASS_NAMES[c]: int((pred == c).sum()) for c in range(1, NUM_CLASSES)}
        pixel_share_pct = {k: round(100.0 * v / total_px, 3) for k, v in pixel_counts.items()}
        stats = label_statistics(pred, NUM_CLASSES)
        instances = {CLASS_NAMES[int(k)]: {"components": int(v["components"]), "pixels": int(v["pixels"]),
                                           "largest_component": int(v["largest_component"])}
                     for k, v in stats.items()}

        meta = manifest.get(path.name, {})
        row: dict[str, Any] = {
            "image": path.name,
            "width": int(pil.size[0]),
            "height": int(pil.size[1]),
            "latency_ms": round(latency_ms, 3),
            "latency_runs_ms": [round(v, 3) for v in runs_ms],
            "pixel_counts": pixel_counts,
            "pixel_share_pct": pixel_share_pct,
            "instances": instances,
            "source_dataset": meta.get("source_dataset", "synthetic / bundled sample"),
            "source_url": meta.get("source_url", ""),
            "license": meta.get("license", "see data/ATTRIBUTION.md"),
            "overlay": "",
        }

        # Optional real ground-truth mask check (dataset masks live next to the manifest: data/masks/<stem>_mask.png).
        mask_rel = meta.get("mask_file")
        mask_path = None
        if mask_rel:
            for base in (source.parent, source, out_dir):
                candidate = base / mask_rel if not Path(mask_rel).is_absolute() else Path(mask_rel)
                if candidate.exists():
                    mask_path = candidate
                    break
        if config.mask_dir is not None:
            candidate = Path(config.mask_dir) / f"{path.stem}_mask.png"
            if candidate.exists():
                mask_path = candidate
        if mask_path is not None:
            gt_bin = np.asarray(Image.open(mask_path).convert("L")) > 127
            gt_labels = np.where(gt_bin, 1, 0).astype(np.uint8)
            cm = confusion_matrix(gt_labels, pred, NUM_CLASSES)
            tp = int(cm[1, 1])
            fp = int(cm[0, 1])
            fn = int(cm[1, 0])
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
            dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
            row["mask_eval"] = {
                "mask_file": str(mask_path.name),
                "crack_iou": round(float(iou), 6),
                "crack_dice": round(float(dice), 6),
                "gt_crack_pixels": int(gt_bin.sum()),
                "pred_crack_pixels": int((pred == 1).sum()),
                "tp": tp, "fp": fp, "fn": fn,
            }

        overlay = reporting.make_inference_overlay(
            pil, pred,
            title=f"{path.name} | {pil.size[0]}x{pil.size[1]} | {latency_ms:.1f} ms | {segmenter.name} | real image",
        )
        overlay_path = out_dir / "overlays" / f"{path.stem}_overlay.jpg"
        overlay.save(overlay_path, format="JPEG", quality=86, optimize=True)
        row["overlay"] = str(overlay_path)
        rows.append(row)

    all_evals = [r["mask_eval"] for r in rows if r.get("mask_eval")]
    result: dict[str, Any] = {
        "backend": segmenter.name,
        "segmenter_info": segmenter.info(),
        "postprocess": config.postprocess,
        "min_area": config.min_area,
        "close_radius": config.close_radius,
        "open_radius": config.open_radius,
        "repeats": max(1, int(config.repeats)),
        "note": config.note,
        "images": rows,
        "summary": {
            "num_images": len(rows),
            "latency": _latency_summary(latencies),
            "mean_pixel_share_pct": {
                c: round(float(np.mean([r["pixel_share_pct"][c] for r in rows])), 3) for c in CLASS_NAMES[1:]
            },
            "mask_eval": {
                "num_images_with_gt": len(all_evals),
                "mean_crack_iou": round(float(np.mean([e["crack_iou"] for e in all_evals])), 6) if all_evals else None,
                "mean_crack_dice": round(float(np.mean([e["crack_dice"] for e in all_evals])), 6) if all_evals else None,
            },
        },
    }
    dump_json(out_dir / "inference_results.json", result)
    (out_dir / "inference_results.md").write_text(render_markdown(result))
    return result
