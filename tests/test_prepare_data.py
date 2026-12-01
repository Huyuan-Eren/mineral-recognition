import csv

from training.prepare_data import read_manifest, split_by_slide, write_manifest


def make_records(slide_count=10, per_slide=3):
    records = []
    for slide in range(slide_count):
        for index in range(per_slide):
            records.append(
                {
                    "slide_id": f"s{slide}",
                    "image": f"s{slide}_{index}.png",
                    "mask": f"s{slide}_{index}_m.png",
                }
            )
    return records


def test_no_slide_appears_in_two_splits():
    splits = split_by_slide(make_records())
    seen: dict[str, set[str]] = {}
    for split, records in splits.items():
        for record in records:
            seen.setdefault(record["slide_id"], set()).add(split)
    assert all(len(parts) == 1 for parts in seen.values())
    assert len(seen) == 10


def test_all_records_assigned_and_deterministic():
    records = make_records()
    first = split_by_slide(records)
    second = split_by_slide(records)
    total = sum(len(part) for part in first.values())
    assert total == len(records)
    assert [r["image"] for r in first["train"]] == [r["image"] for r in second["train"]]
    assert [r["image"] for r in first["test"]] == [r["image"] for r in second["test"]]


def test_three_splits_are_non_empty_for_ten_slides():
    splits = split_by_slide(make_records())
    assert splits["train"] and splits["val"] and splits["test"]


def test_single_slide_goes_to_train():
    splits = split_by_slide(make_records(slide_count=1, per_slide=2))
    assert len(splits["train"]) == 2
    assert splits["val"] == []
    assert splits["test"] == []


def test_manifest_csv(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(
        [{"slide_id": "s0", "image": "a.png", "mask": "a_m.png"}], path
    )
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["slide_id"] == "s0"
    assert rows[0]["image"] == "a.png"


def test_read_manifest_roundtrip(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(
        [{"slide_id": "s0", "image": "a.png", "mask": "a_m.png", "classes": "quartz"}],
        path,
    )
    rows = read_manifest(path)
    assert rows == [
        {"slide_id": "s0", "image": "a.png", "mask": "a_m.png", "classes": "quartz"}
    ]
