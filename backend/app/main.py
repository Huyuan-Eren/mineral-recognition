from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from backend.app.config import FRONTEND_DIR
from backend.app.schemas import RatiosRequest
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook
from backend.app.services.rock_naming import DEFAULT_RULES_PATH, classify_rock, load_rules

app = FastAPI(title="Mineral Thin Section API")
app.state.book = MineralBook(DEFAULT_MINERALS_PATH)
app.state.rules = load_rules(DEFAULT_RULES_PATH)
app.state.segmenter = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "segmenter", None) is not None,
    }


@app.get("/api/minerals")
def list_minerals() -> list[dict]:
    return [asdict(card) for card in app.state.book.all()]


@app.get("/api/minerals/{key}")
def get_mineral(key: str) -> dict:
    card = app.state.book.maybe_get(key)
    if card is None:
        raise HTTPException(status_code=404, detail="未找到该矿物")
    return asdict(card)


@app.post("/api/classify-rock")
def classify_rock_endpoint(request: Request, payload: RatiosRequest) -> dict:
    verdict = classify_rock(payload.ratios, app.state.rules)
    return {
        "name": verdict.name,
        "confidence": verdict.confidence,
        "rule_trace": verdict.rule_trace,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
