import json
from pathlib import Path

from backend.app.services.minerals import MineralBook

DATA_DIR = Path(__file__).resolve().parents[1] / "backend/app/data"
CLASS_SET = Path(__file__).resolve().parents[1] / "training/class_sets/ore_v2.json"


def test_ore_knowledge_base_covers_class_set():
    class_set = json.loads(CLASS_SET.read_text(encoding="utf-8"))
    class_keys = set(class_set["labels"].values())
    book = MineralBook(DATA_DIR / "minerals_ore.json")
    card_keys = {card.key for card in book.all()}

    assert class_set["version"] == "ore_v2"
    assert class_keys <= card_keys
    for card in book.all():
        assert "R≈" in card.optical or "反射率" in card.optical
