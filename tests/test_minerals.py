import json
from pathlib import Path

import pytest

from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook


def test_get_known_mineral():
    book = MineralBook(DEFAULT_MINERALS_PATH)
    card = book.get("quartz")
    assert card.name_zh == "石英"
    assert card.formula == "SiO₂"
    assert book.maybe_get("not_exist") is None


def test_seed_book_has_ten_entries_with_required_fields():
    book = MineralBook(DEFAULT_MINERALS_PATH)
    assert len(book.all()) >= 30
    for card in book.all():
        assert card.formula
        assert card.hardness
        assert card.optical


def test_book_covers_dataset_classes_when_available():
    names_path = Path("models/class_names.json")
    if not names_path.exists():
        pytest.skip("class_names.json 尚未生成")
    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    book = MineralBook(DEFAULT_MINERALS_PATH)
    missing = [name for name in class_names if name != "background" and book.maybe_get(name) is None]
    assert missing == [], f"知识库缺少类别: {missing}"


def test_book_covers_v2_classes_when_available():
    names_path = Path("models/v2/class_names.json")
    if not names_path.exists():
        pytest.skip("v2 class_names.json 尚未生成")
    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    book = MineralBook(DEFAULT_MINERALS_PATH)
    missing = [name for name in class_names if name != "background" and book.maybe_get(name) is None]
    assert missing == [], f"知识库缺少 v2 类别: {missing}"


def test_invalid_entry_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"key": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        MineralBook(path)
