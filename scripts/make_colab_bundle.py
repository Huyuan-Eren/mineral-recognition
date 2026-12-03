import argparse
import csv
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def manifest_paths(processed_dir: Path) -> list[Path]:
    paths = [processed_dir / f"{split}.csv" for split in SPLITS]
    kfold_dir = processed_dir / "kfold"
    if kfold_dir.exists():
        paths.extend(sorted(kfold_dir.glob("*.csv")))
    return [path for path in paths if path.exists()]


def collect_data_paths(processed_dir: Path) -> list[str]:
    needed: set[str] = set()
    for manifest in manifest_paths(processed_dir):
        with manifest.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for key in ("image", "mask"):
                    needed.add(row[key].replace("\\", "/"))
    return sorted(needed)


def collect_code_files(processed_dir: Path, models_dir: Path) -> list[Path]:
    files = [path for path in (PROJECT_ROOT / "training").rglob("*.py")]
    files += list((PROJECT_ROOT / "training" / "class_sets").glob("*.json"))
    files.append(PROJECT_ROOT / "training" / "requirements.txt")
    files.append(models_dir / "class_names.json")
    files.extend(manifest_paths(processed_dir))
    files.append(processed_dir / "class_names.json")
    return [path for path in files if path.exists()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=PROJECT_ROOT / "colab_bundle.zip", type=Path)
    parser.add_argument(
        "--processed-dir", default=PROJECT_ROOT / "data" / "processed", type=Path
    )
    parser.add_argument("--models-dir", default=PROJECT_ROOT / "models", type=Path)
    args = parser.parse_args()
    processed_dir = args.processed_dir.resolve()
    models_dir = args.models_dir.resolve()

    data_paths = collect_data_paths(processed_dir)
    missing = [path for path in data_paths if not (PROJECT_ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 个数据文件，例如 {missing[0]}")

    files = collect_code_files(processed_dir, models_dir) + [
        PROJECT_ROOT / path for path in data_paths
    ]
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())

    size_mb = args.out.stat().st_size / 1048576
    print(f"bundle: {args.out}")
    print(f"files: {len(files)} | data pairs: {len(data_paths) // 2} | size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
