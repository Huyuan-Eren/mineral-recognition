import uuid
from dataclasses import asdict

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, UploadFile

from backend.app.config import OOD_THRESHOLD, RESULTS_DIR
from backend.app.schemas import RatiosRequest
from backend.app.services.overlay import PALETTE_BGR, imwrite_u, render_overlay
from backend.app.services.quality import check_quality
from backend.app.services.rock_naming import classify_rock

router = APIRouter()


def _bgr_to_hex(color: tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % (color[2], color[1], color[0])


@router.post("/api/predict")
async def predict(request: Request, image: UploadFile) -> dict:
    raw = await image.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解码图像")

    report = check_quality(img)
    if not report.ok:
        return {
            "quality": {"ok": False, "warnings": report.warnings},
            "segments": [],
            "rock": None,
            "minerals": [],
            "overlay_url": None,
            "unknown_ratio": 0.0,
            "ood": False,
        }

    segmenter = getattr(request.app.state, "segmenter", None)
    if segmenter is None:
        raise HTTPException(status_code=503, detail="分割模型未加载")

    result = segmenter.segment(img)
    height, width = img.shape[:2]
    mask = cv2.resize(
        result.mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.int32)
    if result.confidence is None:
        confidence = np.ones((height, width), dtype=np.float32)
    else:
        confidence = cv2.resize(
            result.confidence, (width, height), interpolation=cv2.INTER_LINEAR
        )
    rejected = confidence < OOD_THRESHOLD
    valid = ~rejected
    total_pixels = int(mask.size)
    class_count = len(result.class_names)
    counts = (
        np.bincount(mask[valid].reshape(-1), minlength=class_count)
        if valid.any()
        else np.zeros(class_count, dtype=np.int64)
    )
    ratios = {
        name: float(counts[index]) / total_pixels
        for index, name in enumerate(result.class_names)
    }
    unknown_ratio = float(rejected.mean()) if total_pixels else 0.0
    verdict = classify_rock(ratios, request.app.state.rules)

    segments = []
    minerals = []
    background_index = (
        result.class_names.index("background")
        if "background" in result.class_names
        else None
    )
    for index, name in enumerate(result.class_names):
        if index == background_index:
            continue
        class_pixels = (mask == index) & valid
        mean_confidence = (
            float(confidence[class_pixels].mean()) if class_pixels.any() else 0.0
        )
        color = PALETTE_BGR[index % len(PALETTE_BGR)]
        segments.append(
            {
                "class": name,
                "ratio": round(float(ratios.get(name, 0.0)), 4),
                "color": _bgr_to_hex(color),
                "confidence": round(mean_confidence, 4),
            }
        )
        card = request.app.state.book.maybe_get(name)
        if card is not None and ratios.get(name, 0.0) > 0:
            minerals.append(asdict(card))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex
    filename = f"{file_id}_overlay.png"
    overlay_mask = mask.copy()
    if background_index is not None:
        overlay_mask[rejected] = background_index
    imwrite_u(
        RESULTS_DIR / filename,
        render_overlay(img, overlay_mask, PALETTE_BGR, skip_index=background_index),
    )

    return {
        "quality": {"ok": True, "warnings": []},
        "segments": segments,
        "rock": {
            "name": verdict.name,
            "confidence": verdict.confidence,
            "rule_trace": verdict.rule_trace,
        },
        "minerals": minerals,
        "overlay_url": f"/static/results/{filename}",
        "unknown_ratio": round(unknown_ratio, 4),
        "ood": unknown_ratio >= 0.5,
        "ood_threshold": OOD_THRESHOLD,
    }


@router.post("/api/classify-rock")
def classify_rock_endpoint(request: Request, payload: RatiosRequest) -> dict:
    verdict = classify_rock(payload.ratios, request.app.state.rules)
    return {
        "name": verdict.name,
        "confidence": verdict.confidence,
        "rule_trace": verdict.rule_trace,
    }


@router.get("/api/minerals")
def list_minerals(request: Request) -> list[dict]:
    return [asdict(card) for card in request.app.state.book.all()]


@router.get("/api/minerals/{key}")
def get_mineral(request: Request, key: str) -> dict:
    card = request.app.state.book.maybe_get(key)
    if card is None:
        raise HTTPException(status_code=404, detail="未找到该矿物")
    return asdict(card)
