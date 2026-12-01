import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from training.naming import slide_id

PREVIEW_PALETTE_BGR = [
    (0, 0, 0),
    (158, 121, 78),
    (43, 142, 242),
    (232, 79, 78),
    (112, 88, 89),
    (87, 166, 151),
    (84, 174, 234),
    (155, 144, 68),
    (84, 53, 253),
    (60, 157, 252),
    (238, 124, 88),
    (200, 200, 60),
]


def imread_u(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags)


def imwrite_u(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"无法编码 {path}")
    buffer.tofile(str(path))


def shape_polygon(shape: dict) -> np.ndarray | None:
    points = np.asarray(shape.get("points", []), dtype=np.float32)
    if points.ndim != 2 or len(points) < 2:
        return None
    if shape.get("shape_type") == "rectangle" and len(points) == 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        points = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
        )
    if len(points) < 3:
        return None
    return points


def rasterize_shapes(
    shapes: list[dict], width: int, height: int, label_to_index: dict[str, int]
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    items = []
    for shape in shapes:
        index = label_to_index.get(shape.get("label"))
        if index is None:
            continue
        polygon = shape_polygon(shape)
        if polygon is None:
            continue
        area = abs(cv2.contourArea(polygon.astype(np.int32)))
        if area <= 0:
            continue
        items.append((area, polygon, index))
    for _, polygon, index in sorted(items, key=lambda item: -item[0]):
        cv2.fillPoly(mask, [polygon.astype(np.int32)], int(index))
    return mask


def convert_dataset(
    data_dir: Path,
    out_dir: Path,
    class_set_path: Path,
    models_dir: Path,
    previews: int = 6,
) -> dict:
    class_set = json.loads(Path(class_set_path).read_text(encoding="utf-8"))
    labels: dict[str, str] = class_set["labels"]
    keys = ["background"] + list(dict.fromkeys(labels.values()))
    key_to_index = {key: index for index, key in enumerate(keys)}
    label_to_index = {label: key_to_index[key] for label, key in labels.items()}

    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    if previews:
        (out_dir / "previews").mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    skipped: list[str] = []
    polygons_per_class: Counter = Counter()
    images_per_class: defaultdict[str, set] = defaultdict(set)
    pixels_per_class: Counter = Counter()

    for json_path in sorted(Path(data_dir).glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        width = int(data["imageWidth"])
        height = int(data["imageHeight"])
        mask = rasterize_shapes(data.get("shapes", []), width, height, label_to_index)
        if int((mask > 0).sum()) == 0:
            skipped.append(json_path.stem)
            continue

        present = sorted(
            {keys[index] for index in np.unique(mask).tolist() if index > 0}
        )
        for index in np.unique(mask).tolist():
            if index > 0:
                pixels_per_class[keys[index]] += int((mask == index).sum())
        for shape in data.get("shapes", []):
            label = shape.get("label")
            if label in label_to_index:
                polygons_per_class[keys[label_to_index[label]]] += 1
                images_per_class[keys[label_to_index[label]]].add(json_path.stem)

        mask_path = masks_dir / f"{json_path.stem}.png"
        imwrite_u(mask_path, mask)

        records.append(
            {
                "slide_id": slide_id(json_path.stem),
                "image": json_path.with_suffix(".jpg").as_posix(),
                "mask": mask_path.as_posix(),
                "classes": " ".join(present),
            }
        )

        if len(records) <= previews:
            image = imread_u(json_path.with_suffix(".jpg"))
            if image is not None:
                canvas = image.copy()
                for index, color in enumerate(PREVIEW_PALETTE_BGR):
                    canvas[mask == index] = color
                preview = cv2.addWeighted(image, 0.45, canvas, 0.55, 0)
                imwrite_u(out_dir / "previews" / f"{json_path.stem}.png", preview)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["slide_id", "image", "mask", "classes"]
        )
        writer.writeheader()
        writer.writerows(records)

    names_path = Path(models_dir) / "class_names.json"
    names_path.parent.mkdir(parents=True, exist_ok=True)
    names_text = json.dumps(keys, ensure_ascii=False, indent=2)
    names_path.write_text(names_text, encoding="utf-8")
    (out_dir / "class_names.json").write_text(names_text, encoding="utf-8")

    report = {
        "class_set_version": class_set.get("version"),
        "converted": len(records),
        "skipped_zero_target": skipped,
        "class_stats": {
            key: {
                "polygons": polygons_per_class.get(key, 0),
                "images": len(images_per_class.get(key, set())),
                "pixels": pixels_per_class.get(key, 0),
            }
            for key in keys[1:]
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=Path("data/raw/Rock slice data and labels/All data and labels"),
        type=Path,
    )
    parser.add_argument("--out-dir", default=Path("data/processed"), type=Path)
    parser.add_argument(
        "--class-set", default=Path("training/class_sets/v1.json"), type=Path
    )
    parser.add_argument("--models-dir", default=Path("models"), type=Path)
    parser.add_argument("--previews", default=6, type=int)
    args = parser.parse_args()

    report = convert_dataset(
        args.data_dir, args.out_dir, args.class_set, args.models_dir, args.previews
    )
    print(f"converted: {report['converted']}")
    print(f"skipped(zero target): {len(report['skipped_zero_target'])}")
    for key, stats in report["class_stats"].items():
        print(f"  {key}: polygons={stats['polygons']} images={stats['images']} pixels={stats['pixels']}")


if __name__ == "__main__":
    main()
