from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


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


def test_root_serves_frontend():
    if not Path("frontend/index.html").exists():
        pytest.skip("frontend 尚未就位")
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "薄片分析" in response.text
