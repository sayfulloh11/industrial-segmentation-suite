#!/usr/bin/env python3
"""Publish demo / inference artifacts from results/ into docs/.

Usage:
  python scripts/publish_demo_docs.py --run results/demo --docs docs
  python scripts/publish_demo_docs.py --inference results/infer_real --docs docs
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

CHART_MAP = {
    "confusion_matrix.png": "confusion_matrix.png",
    "per_class_iou.png": "per_class_iou.png",
    "boundary_f1.png": "boundary_f1.png",
}
DOC_MAP = {
    "metrics.json": "demo_metrics.json",
    "metrics_raw.json": "demo_metrics_raw.json",
    "metrics_post.json": "demo_metrics_post.json",
    "summary.json": "demo_summary.json",
    "report.md": "demo_report.md",
}


def publish_demo(run_dir: Path, docs_dir: Path) -> list[Path]:
    images = docs_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for src_name, dst_name in CHART_MAP.items():
        src = run_dir / "charts" / src_name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = images / dst_name
        shutil.copy2(src, dst)
        written.append(dst)
    for src_name, dst_name in (("overlays_grid.jpg", "synthetic_panels_grid.jpg"),
                               ("overlays/panel_000.jpg", "synthetic_panel_00.jpg"),
                               ("images/img_000.png", "synthetic_scene_00.png")):
        src = run_dir / src_name
        if src.exists():
            dst = images / dst_name
            shutil.copy2(src, dst)
            written.append(dst)
    for src_name, dst_name in DOC_MAP.items():
        src = run_dir / src_name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = docs_dir / dst_name
        shutil.copy2(src, dst)
        written.append(dst)
    return written


def publish_inference(infer_dir: Path, docs_dir: Path, images_prefix: str = "infer_") -> list[Path]:
    images = docs_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in ("inference_results.json", "inference_results.md"):
        src = infer_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = docs_dir / name
        shutil.copy2(src, dst)
        written.append(dst)
    for overlay in sorted((infer_dir / "overlays").glob("*_overlay.jpg")):
        dst = images / f"{images_prefix}{overlay.stem.replace('_overlay', '')}.jpg"
        shutil.copy2(overlay, dst)
        written.append(dst)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="synthetic demo output directory (e.g. results/demo)")
    parser.add_argument("--inference", type=Path, help="real-image inference output directory")
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    if not args.run and not args.inference:
        parser.error("pass --run and/or --inference")
    docs = args.docs
    docs.mkdir(parents=True, exist_ok=True)
    if args.run:
        for path in publish_demo(args.run, docs):
            print(f"copied -> {path}")
    if args.inference:
        for path in publish_inference(args.inference, docs):
            print(f"copied -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
