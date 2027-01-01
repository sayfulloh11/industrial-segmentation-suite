"""FastAPI service: ``GET /healthz``, ``GET /``, ``POST /api/segment``.

``POST /api/segment`` accepts either
* ``multipart/form-data``: field ``file`` plus optional ``postprocess``, ``min_area``, ``close_radius``,
  ``return_overlay``, ``return_rle``, or
* ``application/json``: ``{"image_base64": "...", "postprocess": true, "return_overlay": false, ...}``.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from .. import __version__
from ..codecs import encode_rle_string, label_map_to_rle_dict
from ..models import Segmenter, build_segmenter
from ..morphology import label_statistics, postprocess_labels
from ..reporting import make_inference_overlay
from ..taxonomy import CLASS_NAMES, NUM_CLASSES

DEFAULT_MAX_UPLOAD = 8 * 1024 * 1024


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(value: Any, default: int, name: str, low: int = 0, high: int = 10000) -> int:
    if value is None or value == "":
        return default
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not low <= out <= high:
        raise ValueError(f"{name} must be within [{low}, {high}]")
    return out


def _decode_image(data: bytes) -> tuple[Image.Image, np.ndarray]:
    try:
        with Image.open(io.BytesIO(data)) as im:
            pil = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("uploaded content is not a readable image") from exc
    return pil, np.asarray(pil)


def create_app(
    segmenter: Segmenter | None = None,
    default_postprocess: bool | None = None,
    default_min_area: int | None = None,
    default_close_radius: int | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    seg = segmenter or build_segmenter(os.environ.get("SEG_SUITE_BACKEND", "reference"))
    post_default = default_postprocess if default_postprocess is not None else _env_bool("SEG_SUITE_POSTPROCESS", True)
    min_area_default = default_min_area if default_min_area is not None else _env_int("SEG_SUITE_MIN_AREA", 25)
    close_default = default_close_radius if default_close_radius is not None else _env_int("SEG_SUITE_CLOSE_RADIUS", 2)
    max_bytes = max_upload_bytes or _env_int("SEG_SUITE_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD)

    app = FastAPI(title="seg_suite — segmentation API", version=__version__)
    app.state.segmenter = seg

    @app.get("/")
    def index() -> dict[str, Any]:
        return {
            "service": "seg_suite",
            "version": __version__,
            "segmenter": seg.name,
            "classes": list(seg.class_names),
            "endpoints": {"health": "/healthz", "segment": "POST /api/segment"},
        }

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "segmenter": seg.name, "segmenter_info": seg.info(),
                "classes": list(seg.class_names), "default_postprocess": post_default,
                "default_min_area": min_area_default, "default_close_radius": close_default}

    @app.post("/api/segment")
    async def segment(request: Request) -> JSONResponse:
        try:
            payload = await _read_payload(request, max_bytes)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        if payload["image_bytes"] is None:
            return JSONResponse(status_code=400, content={"detail": "no image provided (file or image_base64)"})
        try:
            postprocess = _parse_bool(payload["postprocess"], post_default)
            min_area = _parse_int(payload["min_area"], min_area_default, "min_area", 0, 1_000_000)
            close_radius = _parse_int(payload["close_radius"], close_default, "close_radius", 0, 64)
            pil, arr = _decode_image(payload["image_bytes"])
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        started = time.perf_counter()
        raw = seg.predict(arr)
        labels = postprocess_labels(raw, num_classes=NUM_CLASSES, min_area=min_area, close_radius=close_radius) \
            if postprocess else raw
        latency_ms = (time.perf_counter() - started) * 1000.0

        total = int(labels.size)
        pixel_counts = {CLASS_NAMES[c]: int((labels == c).sum()) for c in range(1, NUM_CLASSES)}
        stats = label_statistics(labels, NUM_CLASSES)
        body: dict[str, Any] = {
            "segmenter": seg.name,
            "image": {"width": int(pil.size[0]), "height": int(pil.size[1])},
            "postprocess": postprocess,
            "min_area": min_area,
            "close_radius": close_radius,
            "latency_ms": round(latency_ms, 3),
            "classes": list(seg.class_names),
            "pixel_counts": pixel_counts,
            "pixel_share": {k: round(v / max(1, total), 6) for k, v in pixel_counts.items()},
            "instances": {CLASS_NAMES[int(k)]: int(v["components"]) for k, v in stats.items()},
        }
        if payload["return_rle"]:
            rle = label_map_to_rle_dict(labels)
            body["rle"] = {name: {"counts": counts, "compressed": encode_rle_string(counts)}
                           for name, counts in rle.items()}
        if payload["return_overlay"]:
            overlay = make_inference_overlay(pil, labels, title=f"seg_suite service | {seg.name}")
            buf = io.BytesIO()
            overlay.save(buf, format="PNG")
            body["overlay_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return JSONResponse(content=body)

    return app


async def _read_payload(request: Request, max_bytes: int) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    payload: dict[str, Any] = {
        "image_bytes": None, "postprocess": None, "min_area": None, "close_radius": None,
        "return_overlay": False, "return_rle": False,
    }
    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            data = await upload.read()
            if len(data) > max_bytes:
                raise ValueError(f"image exceeds the {max_bytes} byte upload limit")
            payload["image_bytes"] = data
        payload["postprocess"] = form.get("postprocess")
        payload["min_area"] = form.get("min_area")
        payload["close_radius"] = form.get("close_radius")
        payload["return_overlay"] = _parse_bool(form.get("return_overlay", False))
        payload["return_rle"] = _parse_bool(form.get("return_rle", False))
        return payload
    if "application/json" in content_type:
        try:
            data = await request.json()
        except Exception as exc:
            raise ValueError("request body is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        b64 = data.get("image_base64")
        if b64:
            if isinstance(b64, str) and "," in b64 and b64.strip().startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("image_base64 is not valid base64") from exc
            if len(raw_bytes) > max_bytes:
                raise ValueError(f"image exceeds the {max_bytes} byte upload limit")
            payload["image_bytes"] = raw_bytes
        payload["postprocess"] = data.get("postprocess")
        payload["min_area"] = data.get("min_area")
        payload["close_radius"] = data.get("close_radius")
        payload["return_overlay"] = _parse_bool(data.get("return_overlay", False))
        payload["return_rle"] = _parse_bool(data.get("return_rle", False))
        return payload
    raise ValueError("unsupported content type; use multipart/form-data or application/json")


app = create_app()
