"""Command-line interface: ``python -m seg_suite {demo,evaluate,convert,infer,serve}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .codecs import (
    encode_rle_string,
    label_map_to_polygons,
    label_map_to_rle_dict,
    polygons_to_label_map,
    rle_dict_to_label_map,
)
from .inference import InferenceConfig, render_markdown, run_inference
from .metrics import evaluate_segmentation
from .models import build_segmenter
from .pipeline import DemoConfig, dump_json, run_demo
from .taxonomy import CLASS_NAMES, NUM_CLASSES


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = DemoConfig(
        out_dir=Path(args.out), images=args.images, width=args.width, height=args.height, seed=args.seed,
        noise_sigma=args.noise_sigma, blur_every=args.blur_every, min_area=args.min_area,
        close_radius=args.close_radius, open_radius=args.open_radius, fill_holes=not args.no_fill,
        boundary_tolerance=args.boundary_tolerance, make_charts=not args.no_charts,
    )
    summary = run_demo(cfg, segmenter=build_segmenter(args.backend))
    h = summary["headline"]
    print(f"[seg_suite demo] synthetic scenes: {summary['images']} images, {summary['width']}x{summary['height']}, "
          f"seed {summary['seed']}, segmenter={summary['segmenter']}")
    print(f"[seg_suite demo] raw:  mIoU={h['raw']['miou']:.4f}  mIoU_fg={h['raw']['miou_fg']:.4f}  "
          f"pixel_acc={h['raw']['pixel_accuracy']:.4f}  boundary_F1={h['raw']['mean_boundary_f1']:.4f}")
    print(f"[seg_suite demo] post: mIoU={h['postprocessed']['miou']:.4f}  mIoU_fg={h['postprocessed']['miou_fg']:.4f}  "
          f"pixel_acc={h['postprocessed']['pixel_accuracy']:.4f}  boundary_F1={h['postprocessed']['mean_boundary_f1']:.4f}")
    for name, iou in summary["per_class_iou"]["postprocessed"].items():
        raw = summary["per_class_iou"]["raw"].get(name)
        print(f"    {name:<12} IoU raw={raw:.4f} -> post={iou:.4f}" if iou is not None and raw is not None
              else f"    {name:<12} IoU post={iou}")
    print(f"[seg_suite demo] artifacts written to {Path(args.out).resolve()}")
    return 0


def _load_label_png(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def cmd_evaluate(args: argparse.Namespace) -> int:
    gt_dir, pred_dir = Path(args.gt), Path(args.pred)
    gt_paths = sorted(gt_dir.glob("*.png"))
    pred_paths = sorted(pred_dir.glob("*.png"))
    if not gt_paths or len(gt_paths) != len(pred_paths):
        raise ValueError(f"need the same non-zero number of PNG masks in {gt_dir} and {pred_dir}")
    gt_masks = [_load_label_png(p) for p in gt_paths]
    pred_masks = [_load_label_png(p) for p in pred_paths]
    result = evaluate_segmentation(gt_masks, pred_masks, num_classes=args.num_classes,
                                   class_names=CLASS_NAMES[: args.num_classes],
                                   boundary_tolerance=args.boundary_tolerance)
    if args.out:
        dump_json(args.out, result)
        print(f"[seg_suite evaluate] wrote {args.out}")
    print(f"[seg_suite evaluate] images={result['num_images']}  mIoU={result['miou']:.4f}  "
          f"mIoU_fg={result['miou_fg']:.4f}  pixel_acc={result['pixel_accuracy']:.4f}  "
          f"boundary_F1={result['mean_boundary_f1']:.4f}")
    for r in result["per_class"]:
        iou = "n/a" if r["iou"] is None else f"{r['iou']:.4f}"
        print(f"  {r['class_name']:<12} IoU={iou}  GT px={r['gt_pixels']}  pred px={r['pred_pixels']}")
    return 0


def _convert_mask_to_target(labels: np.ndarray, target: str, simplify: float) -> object:
    if target == "mask":
        return labels
    if target == "rle":
        classes = {}
        for name, counts in label_map_to_rle_dict(labels).items():
            classes[name] = {"counts": counts, "compressed": encode_rle_string(counts)}
        return {"format": "seg_suite.rle.v1", "size": list(labels.shape[:2]), "classes": classes}
    if target == "polygon":
        return {"format": "seg_suite.polygon.v1", "size": list(labels.shape[:2]),
                "polygons": label_map_to_polygons(labels, simplify_tol=simplify)}
    raise ValueError(f"unknown target format: {target!r}")


def cmd_convert(args: argparse.Namespace) -> int:
    source_fmt, target_fmt = args.source_format, args.target_format
    in_path = Path(args.input)
    out_path = Path(args.out)
    if source_fmt == "mask":
        labels = _load_label_png(in_path)
        if labels.max() == 255:  # single-class binary mask -> class 1 (crack)
            labels = (labels > 127).astype(np.uint8)
    elif source_fmt == "rle":
        payload = json.loads(in_path.read_text())
        height, width = payload["size"]
        classes = {}
        for name, value in payload["classes"].items():
            classes[name] = value["counts"] if isinstance(value, dict) else value
        labels = rle_dict_to_label_map(classes, height, width)
    elif source_fmt == "polygon":
        payload = json.loads(in_path.read_text())
        height, width = payload["size"]
        labels = polygons_to_label_map(payload["polygons"], height, width)
    else:
        raise ValueError(f"unknown source format: {source_fmt!r}")

    converted = _convert_mask_to_target(labels, target_fmt, args.simplify)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if target_fmt == "mask":
        Image.fromarray(converted, mode="L").save(out_path)
    else:
        out_path.write_text(json.dumps(converted, indent=2))
    print(f"[seg_suite convert] {source_fmt} -> {target_fmt}: {in_path} -> {out_path} "
          f"(size {labels.shape[1]}x{labels.shape[0]}, foreground classes "
          f"{[CLASS_NAMES[c] for c in range(1, NUM_CLASSES) if (labels == c).any()]})")
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    cfg = InferenceConfig(
        source_dir=Path(args.source), out_dir=Path(args.out),
        manifest=Path(args.manifest) if args.manifest else None,
        mask_dir=Path(args.mask_dir) if args.mask_dir else None,
        postprocess=not args.no_postprocess, min_area=args.min_area, close_radius=args.close_radius,
        open_radius=args.open_radius, repeats=args.repeats, note=args.note,
    )
    result = run_inference(cfg, build_segmenter(args.backend))
    print(render_markdown(result))
    print(f"[seg_suite infer] wrote {Path(args.out).resolve()}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .service.app import create_app

    app = create_app(segmenter=build_segmenter(args.backend), default_postprocess=not args.no_postprocess,
                     default_min_area=args.min_area, default_close_radius=args.close_radius)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default=None, choices=["reference", "torchvision"])
    parser.add_argument("--min-area", type=int, default=25)
    parser.add_argument("--close-radius", type=int, default=2)
    parser.add_argument("--open-radius", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seg-suite", description="Segmentation toolkit: codecs, metrics, serving.")
    parser.add_argument("--version", action="version", version=f"seg_suite {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run the synthetic end-to-end demo (scenes → prediction → metrics → charts)")
    p.add_argument("--out", default="results/demo")
    p.add_argument("--images", type=int, default=6)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--noise-sigma", type=float, default=8.0)
    p.add_argument("--blur-every", type=int, default=3)
    p.add_argument("--boundary-tolerance", type=int, default=2)
    p.add_argument("--no-fill", action="store_true")
    p.add_argument("--no-charts", action="store_true")
    _add_backend_args(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("evaluate", help="evaluate predicted label-map PNGs against ground-truth label-map PNGs")
    p.add_argument("--gt", required=True, help="directory of ground-truth label-map PNGs (values = class ids)")
    p.add_argument("--pred", required=True, help="directory of predicted label-map PNGs")
    p.add_argument("--out", default=None)
    p.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    p.add_argument("--boundary-tolerance", type=int, default=2)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("convert", help="convert masks between mask PNG, RLE JSON and polygon JSON")
    p.add_argument("--input", required=True)
    p.add_argument("--from", dest="source_format", required=True, choices=["mask", "rle", "polygon"])
    p.add_argument("--to", dest="target_format", required=True, choices=["mask", "rle", "polygon"])
    p.add_argument("--out", required=True)
    p.add_argument("--simplify", type=float, default=0.0, help="Douglas-Peucker tolerance (px) for polygon output")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("infer", help="run segmentation on a folder of real images (overlays + JSON/Markdown results)")
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="results/infer")
    p.add_argument("--manifest", default=None, help="samples manifest JSON (adds dataset/license info)")
    p.add_argument("--mask-dir", default=None, help="optional folder with <stem>_mask.png ground-truth masks")
    p.add_argument("--no-postprocess", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--note", default="")
    _add_backend_args(p)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("serve", help="start the FastAPI segmentation service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-postprocess", action="store_true")
    _add_backend_args(p)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, ImportError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
