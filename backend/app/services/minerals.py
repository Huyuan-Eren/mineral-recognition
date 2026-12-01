import json
from pathlib import Path

from backend.app.domain import MineralCard

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_MINERALS_PATH = DATA_DIR / "minerals.json"

REQUIRED_FIELDS = [
    "key",
    "name_zh",
    "name_en",
    "formula",
    "hardness",
    "cleavage",
    "luster",
    "optical",
    "occurrence",
]


class MineralBook:
    def __init__(self, path: Path | str):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in raw:
            missing = [name for name in REQUIRED_FIELDS if not item.get(name)]
            if missing:
                raise ValueError(f"矿物条目 {item.get('key', '?')} 缺少字段: {missing}")
        self._items = {item["key"]: MineralCard(**item) for item in raw}

    def get(self, key: str) -> MineralCard:
        return self._items[key]

    def maybe_get(self, key: str) -> MineralCard | None:
        return self._items.get(key)

    def all(self) -> list[MineralCard]:
        return list(self._items.values())
