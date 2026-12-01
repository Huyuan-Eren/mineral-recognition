import argparse
import csv
import random
from pathlib import Path


def split_by_slide(
    records: list[dict],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict]]:
    slides = sorted({record["slide_id"] for record in records})
    rng = random.Random(seed)
    rng.shuffle(slides)
    total = len(slides)
    if total >= 3:
        n_train = max(1, int(total * ratios[0]))
        n_val = max(1, int(total * ratios[1]))
        if n_train + n_val >= total:
            n_val = max(1, total - n_train - 1)
    else:
        n_train, n_val = total, 0

    train_slides = set(slides[:n_train])
    val_slides = set(slides[n_train : n_train + n_val])
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for record in records:
        if record["slide_id"] in train_slides:
            splits["train"].append(record)
        elif record["slide_id"] in val_slides:
            splits["val"].append(record)
        else:
            splits["test"].append(record)
    return splits


def write_manifest(records: list[dict], path: Path | str) -> None:
    if not records:
        raise ValueError("records 为空")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def read_manifest(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    if args.manifest:
        records = read_manifest(args.manifest)
    else:
        if args.data_dir is None:
            raise SystemExit("需要 --data-dir 或 --manifest")
        records = []
        for image_path in sorted((args.data_dir / "images").glob("*.png")):
            mask_path = args.data_dir / "masks" / image_path.name
            if mask_path.exists():
                records.append(
                    {
                        "slide_id": image_path.stem.split("_")[0],
                        "image": str(image_path),
                        "mask": str(mask_path),
                    }
                )
    if not records:
        raise SystemExit("没有可划分的样本")

    splits = split_by_slide(records, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, part in splits.items():
        if not part:
            print(f"{split}: 0 images (skipped)")
            continue
        write_manifest(part, args.out_dir / f"{split}.csv")
        print(f"{split}: {len(part)} images")


if __name__ == "__main__":
    main()
