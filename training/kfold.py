import argparse
import random
from pathlib import Path

from training.prepare_data import read_manifest, write_manifest


def kfold_by_slide(records: list[dict], k: int = 5, seed: int = 42) -> list[dict]:
    slides = sorted({record["slide_id"] for record in records})
    rng = random.Random(seed)
    rng.shuffle(slides)

    buckets: list[list[str]] = [[] for _ in range(k)]
    for index, slide in enumerate(slides):
        buckets[index % k].append(slide)

    folds = []
    for bucket in buckets:
        val_slides = set(bucket)
        train_slides = set(slides) - val_slides
        folds.append(
            {
                "train": [r for r in records if r["slide_id"] in train_slides],
                "val": [r for r in records if r["slide_id"] in val_slides],
            }
        )
    return folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", default=Path("data/processed/train.csv"), type=Path)
    parser.add_argument("--val-manifest", default=Path("data/processed/val.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("data/processed/kfold"), type=Path)
    parser.add_argument("--folds", default=5, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    records = read_manifest(args.train_manifest) + read_manifest(args.val_manifest)
    folds = kfold_by_slide(records, args.folds, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for index, fold in enumerate(folds):
        write_manifest(fold["train"], args.out_dir / f"fold{index}_train.csv")
        write_manifest(fold["val"], args.out_dir / f"fold{index}_val.csv")
        train_slides = {r["slide_id"] for r in fold["train"]}
        val_slides = {r["slide_id"] for r in fold["val"]}
        train_classes = {c for r in fold["train"] for c in r["classes"].split()}
        print(
            f"fold{index}: train={len(fold['train'])} val={len(fold['val'])} "
            f"slides={len(train_slides)}/{len(val_slides)} "
            f"train_classes={len(train_classes)}"
        )


if __name__ == "__main__":
    main()
