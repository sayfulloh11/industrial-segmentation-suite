import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from seg_suite.codecs import rle_to_mask
from seg_suite.models import ReferenceRuleSegmenter
from seg_suite.service.app import create_app


@pytest.fixture(scope="module")
def frame_png(sample_image) -> bytes:
    image, _ = sample_image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(segmenter=ReferenceRuleSegmenter()))


def test_index_and_healthz(client):
    health = client.get("/healthz")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok" and data["segmenter"] == "reference-rule"
    assert data["classes"] == ["background", "crack", "corrosion", "pole", "hazard_zone"]
    index = client.get("/")
    assert index.status_code == 200 and index.json()["service"] == "seg_suite"


def test_segment_multipart_with_rle_and_overlay(client, frame_png):
    resp = client.post("/api/segment", files={"file": ("frame.png", frame_png, "image/png")},
                       data={"postprocess": "true", "min_area": "25", "close_radius": "2",
                             "return_rle": "true", "return_overlay": "true"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["segmenter"] == "reference-rule"
    assert data["image"] == {"width": 160, "height": 128}
    assert data["postprocess"] is True and data["min_area"] == 25
    assert data["latency_ms"] > 0
    total_fg = sum(data["pixel_counts"].values())
    assert total_fg > 0 and total_fg < 160 * 128
    assert set(data["pixel_counts"]) == {"crack", "corrosion", "pole", "hazard_zone"}
    assert sum(data["pixel_share"].values()) == pytest.approx(total_fg / (160 * 128), abs=1e-4)
    assert set(data["instances"]) == {"crack", "corrosion", "pole", "hazard_zone"}
    assert data["instances"]["pole"] >= 1
    # RLE decodes back to masks whose pixel count matches pixel_counts
    for name, payload in data["rle"].items():
        mask = rle_to_mask(payload["counts"], 128, 160)
        assert int(mask.sum()) == data["pixel_counts"][name]
        assert "compressed" in payload and payload["compressed"]
    overlay = base64.b64decode(data["overlay_png_base64"])
    with Image.open(io.BytesIO(overlay)) as im:
        assert im.size[1] > 0 and im.size[0] > 160  # two-panel side-by-side


def test_segment_json_base64_and_postprocess_toggle(client, frame_png):
    b64 = "data:image/png;base64," + base64.b64encode(frame_png).decode("ascii")
    on = client.post("/api/segment", json={"image_base64": b64, "postprocess": True}).json()
    off = client.post("/api/segment", json={"image_base64": b64, "postprocess": False}).json()
    assert on["postprocess"] is True and off["postprocess"] is False
    assert "overlay_png_base64" not in on and "rle" not in on
    assert sum(on["pixel_counts"].values()) != sum(off["pixel_counts"].values())


def test_segment_error_handling(client, frame_png):
    assert client.post("/api/segment", json={"min_area": 20}).status_code == 400
    assert client.post("/api/segment", files={"file": ("x.png", b"not-image", "image/png")}).status_code == 400
    assert client.post("/api/segment", files={"file": ("x.png", frame_png, "image/png")},
                       data={"min_area": "-5"}).status_code == 400
    assert client.post("/api/segment", content=b"hello", headers={"content-type": "text/plain"}).status_code == 400
    assert client.post("/api/segment", json={"image_base64": "!!!bad!!!"}).status_code == 400


def test_upload_size_limit(frame_png):
    small = TestClient(create_app(segmenter=ReferenceRuleSegmenter(), max_upload_bytes=16))
    resp = small.post("/api/segment", files={"file": ("f.png", frame_png, "image/png")})
    assert resp.status_code == 400 and "upload limit" in resp.json()["detail"]


def test_blank_image_has_no_foreground(client):
    buf = io.BytesIO()
    Image.fromarray(np.full((48, 64, 3), 168, dtype=np.uint8)).save(buf, format="PNG")
    resp = client.post("/api/segment", files={"file": ("blank.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert sum(data["pixel_counts"].values()) == 0
