from training.kfold import kfold_by_slide


def make_records(slide_count=10, per_slide=2):
    records = []
    for slide in range(slide_count):
        for index in range(per_slide):
            records.append(
                {
                    "slide_id": f"s{slide}",
                    "image": f"s{slide}_{index}.png",
                    "mask": f"s{slide}_{index}_m.png",
                    "classes": "quartz",
                }
            )
    return records


def test_folds_have_no_slide_overlap():
    records = make_records()
    folds = kfold_by_slide(records, k=5, seed=42)
    for fold in folds:
        train_slides = {r["slide_id"] for r in fold["train"]}
        val_slides = {r["slide_id"] for r in fold["val"]}
        assert not (train_slides & val_slides)


def test_each_slide_is_validated_exactly_once():
    records = make_records()
    folds = kfold_by_slide(records, k=5, seed=42)
    seen = []
    for fold in folds:
        seen.extend({r["slide_id"] for r in fold["val"]})
    assert sorted(seen) == [f"s{i}" for i in range(10)]


def test_all_records_assigned_and_deterministic():
    records = make_records()
    first = kfold_by_slide(records, k=5, seed=42)
    second = kfold_by_slide(records, k=5, seed=42)
    assert sum(len(f["val"]) for f in first) == len(records)
    assert [len(f["val"]) for f in first] == [len(f["val"]) for f in second]
    assert [r["image"] for r in first[0]["train"]] == [
        r["image"] for r in second[0]["train"]
    ]
