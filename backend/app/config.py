import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", RUNTIME_DIR / "results"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
FRONTEND_DIR = PROJECT_ROOT / "frontend"
OOD_THRESHOLD = float(os.environ.get("OOD_THRESHOLD", "0.5"))
OOD_RATIO_THRESHOLD = float(os.environ.get("OOD_RATIO_THRESHOLD", "0.5"))
APP_PROFILE = os.environ.get("APP_PROFILE", "rock")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "60000000"))
RESULTS_KEEP = int(os.environ.get("RESULTS_KEEP", "80"))
DISPLAY_MAX_SIDE = int(os.environ.get("DISPLAY_MAX_SIDE", "1600"))
TILE_MAX_SIDE = max(0, int(os.environ.get("TILE_MAX_SIDE", "0")))
TILE_OVERLAP = min(0.9, max(0.0, float(os.environ.get("TILE_OVERLAP", "0.125"))))
TILE_BATCH = min(32, max(1, int(os.environ.get("TILE_BATCH", "8"))))
