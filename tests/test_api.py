from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import RESULTS_DIR
from backend.app.domain import SegmentationResult
from backend.app.main import app
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook

RULES = {
    "fallback_name": "仅矿物含量（未达定名条件）",
    "rules": [{"name": "石英岩（推测）", "conditions": [{"mineral": "quartz", "min": 0.5}]}],
}


class StubSegmenter:
    def __init__(self, class_names):
        self.class_names = class_names

    def segment(self, image_bgr):
        mask = np.zeros(image_bgr.shape[:2], dtype=np.int32)
        return SegmentationResult(mask=mask, class_names=self.class_names)


def make_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def client():
    app.state.segmenter = StubSegmenter(["quartz", "feldspar"])
    app.state.book = MineralBook(DEFAULT_MINERALS_PATH)
    app.state.rules = RULES
    return TestClient(app)


def test_minerals_list():
    client = TestClient(app)
    response = client.get("/api/minerals")
    assert response.status_code == 200
    keys = {item["key"] for item in response.json()}
    assert "quartz" in keys


def test_mineral_detail_and_missing():
    client = TestClient(app)
    assert client.get("/api/minerals/quartz").json()["name_zh"] == "石英"
    assert client.get("/api/minerals/unknown").status_code == 404


def test_classify_rock_endpoint():
    client = TestClient(app)
    response = client.post("/api/classify-rock", json={"ratios": {"quartz": 0.62}})
    assert response.status_code == 200
    assert response.json()["name"] == "石英岩（推测）"


def test_predict_success(client):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["quality"]["ok"] is True
    assert data["segments"][0]["class"] == "quartz"
    assert data["segments"][0]["ratio"] == pytest.approx(1.0)
    assert data["rock"]["name"] == "石英岩（推测）"
    assert data["overlay_url"].startswith("/static/results/")
    filename = data["overlay_url"].rsplit("/", 1)[-1]
    assert (RESULTS_DIR / filename).is_file()


def test_predict_filters_background(client, monkeypatch):
    monkeypatch.setattr(
        app.state, "segmenter", StubSegmenter(["background", "quartz", "feldspar"])
    )
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    classes = [segment["class"] for segment in data["segments"]]
    assert "background" not in classes
    assert classes == ["quartz", "feldspar"]


class HalfConfidenceSegmenter:
    class_names = ["quartz", "feldspar"]

    def segment(self, image_bgr):
        height, width = image_bgr.shape[:2]
        mask = np.zeros((height, width), dtype=np.int32)
        confidence = np.ones((height, width), dtype=np.float32)
        confidence[:, : width // 2] = 0.1
        return SegmentationResult(
            mask=mask, class_names=self.class_names, confidence=confidence
        )


def test_predict_reports_unknown_ratio(client, monkeypatch):
    monkeypatch.setattr(app.state, "segmenter", HalfConfidenceSegmenter())
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    data = response.json()
    assert data["unknown_ratio"] == pytest.approx(0.5, abs=0.02)
    assert data["ood"] is True
    quartz = next(s for s in data["segments"] if s["class"] == "quartz")
    assert quartz["ratio"] == pytest.approx(0.5, abs=0.02)
    assert quartz["confidence"] == pytest.approx(1.0, abs=0.01)


def test_predict_rejects_blurred_image(client):
    image = np.full((300, 300, 3), 128, dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    data = response.json()
    assert data["quality"]["ok"] is False
    assert data["segments"] == []


def test_predict_requires_model(client, monkeypatch):
    monkeypatch.setattr(app.state, "segmenter", None)
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    assert response.status_code == 503


def test_root_serves_frontend():
    if not Path("frontend/index.html").exists():
        pytest.skip("frontend 尚未就位")
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "薄片分析" in response.text
