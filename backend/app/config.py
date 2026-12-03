import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", RUNTIME_DIR / "results"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
FRONTEND_DIR = PROJECT_ROOT / "frontend"
OOD_THRESHOLD = float(os.environ.get("OOD_THRESHOLD", "0.5"))
