from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
import json
import logging

from backend.app.config import (
    APP_PROFILE,
    FRONTEND_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    RUNTIME_DIR,
    TILE_BATCH,
    TILE_MAX_SIDE,
    TILE_OVERLAP,
)
from backend.app.services.inference import EnsembleSegmenter, Segmenter
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook
from backend.app.services.overlay import ORE_PALETTE_BGR, PALETTE_BGR
from backend.app.services.rock_naming import DEFAULT_RULES_PATH, load_rules

app = FastAPI(title="Mineral Thin Section API")

APP_DATA_DIR = Path(__file__).resolve().parent / "data"
if APP_PROFILE == "ore":
    ACTIVE_MODELS_DIR = PROJECT_ROOT / "models" / "ore"
    MINERALS_PATH = APP_DATA_DIR / "minerals_ore.json"
    app.state.rules = None
    app.state.palette = ORE_PALETTE_BGR
else:
    ACTIVE_MODELS_DIR = MODELS_DIR
    MINERALS_PATH = DEFAULT_MINERALS_PATH
    app.state.rules = load_rules(DEFAULT_RULES_PATH)
    app.state.palette = PALETTE_BGR

app.state.book = MineralBook(MINERALS_PATH)
app.state.segmenter = None

MODEL_PATH = ACTIVE_MODELS_DIR / "model.onnx"
ENSEMBLE_DIR = ACTIVE_MODELS_DIR / "ensemble"
CLASS_NAMES_PATH = ACTIVE_MODELS_DIR / "class_names.json"
if CLASS_NAMES_PATH.exists():
    ensemble_paths = sorted(ENSEMBLE_DIR.glob("*.onnx"))
    try:
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        if len(app.state.palette) < len(class_names):
            raise RuntimeError(
                f"调色板 {len(app.state.palette)} 色不足以覆盖 {len(class_names)} 类"
            )
        if ensemble_paths:
            app.state.segmenter = EnsembleSegmenter.from_paths(
                ensemble_paths,
                CLASS_NAMES_PATH,
                max_side=TILE_MAX_SIDE or None,
                overlap=TILE_OVERLAP,
                batch_size=TILE_BATCH,
            )
        elif MODEL_PATH.exists():
            app.state.segmenter = Segmenter.from_path(
                MODEL_PATH,
                CLASS_NAMES_PATH,
                max_side=TILE_MAX_SIDE or None,
                overlap=TILE_OVERLAP,
                batch_size=TILE_BATCH,
            )
    except Exception as error:
        logging.getLogger(__name__).exception("模型加载失败: %s", error)
        app.state.segmenter = None
        app.state.load_error = str(error)

app.include_router(router)

RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "profile": APP_PROFILE,
        "model_loaded": getattr(app.state, "segmenter", None) is not None,
        "load_error": getattr(app.state, "load_error", None),
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
