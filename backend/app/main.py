from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.config import FRONTEND_DIR, MODELS_DIR, RUNTIME_DIR
from backend.app.services.inference import EnsembleSegmenter, Segmenter
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook
from backend.app.services.rock_naming import DEFAULT_RULES_PATH, load_rules

app = FastAPI(title="Mineral Thin Section API")
app.state.book = MineralBook(DEFAULT_MINERALS_PATH)
app.state.rules = load_rules(DEFAULT_RULES_PATH)
app.state.segmenter = None

MODEL_PATH = MODELS_DIR / "model.onnx"
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
if CLASS_NAMES_PATH.exists():
    ensemble_paths = sorted(ENSEMBLE_DIR.glob("*.onnx"))
    try:
        if ensemble_paths:
            app.state.segmenter = EnsembleSegmenter.from_paths(
                ensemble_paths, CLASS_NAMES_PATH
            )
        elif MODEL_PATH.exists():
            app.state.segmenter = Segmenter.from_path(MODEL_PATH, CLASS_NAMES_PATH)
    except Exception:
        app.state.segmenter = None

app.include_router(router)

RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(RUNTIME_DIR)), name="static")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "segmenter", None) is not None,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
