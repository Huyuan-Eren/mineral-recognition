import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

NORMALIZE = {
    "oripment": "orpiment",
    "oripiment": "orpiment",
    "sphalerite": "sphalerite",
    "galena": "galena",
    "graphite": "graphite",
    "arsenopyrite": "arsenopyrite",
    "bismuthinite": "bismuthinite",
    "tetrahedrite": "tetrahedrite",
    "cinnabar": "cinnabar",
    "molybdenite": "molybdenite",
    "jamesonite": "jamesonite",
    "chalcocite": "chalcocite",
    "copper": "copper",
    "gold": "gold",
}


def normalize(label: str) -> str:
    key = (label or "").strip().lower()
    return NORMALIZE.get(key, key)


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path("marked_photos"), type=Path)
    parser.add_argument("--out", default=Path("docs/ore-labeled-audit.json"), type=Path)
    args = parser.parse_args()

    images = {}
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for path in args.root.rglob(pattern):
            images.setdefault(path.stem, path)

    by_stem: defaultdict[str, list[Path]] = defaultdict(list)
    for path in args.root.rglob("*.json"):
        by_stem[path.stem].append(path)

    usable = []
    missing_images = []
    duplicates = []
    empty = []

    for stem, paths in sorted(by_stem.items()):
        image_path = images.get(stem)
        entries = []
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            shapes = data.get("shapes", [])
            labels = Counter(normalize(shape.get("label")) for shape in shapes)
            area = sum(polygon_area(shape.get("points", [])) for shape in shapes)
            entries.append(
                {
                    "json": str(path.relative_to(args.root)),
                    "shapes": len(shapes),
                    "labels": dict(labels),
                    "area_px": int(area),
                }
            )
        if len(entries) > 1:
            same = len({json.dumps(entry["labels"], sort_keys=True) for entry in entries}) == 1
            duplicates.append({"stem": stem, "identical": same, "entries": entries})
        if image_path is None:
            missing_images.append({"stem": stem, "entries": entries})
            continue
        if all(entry["shapes"] == 0 for entry in entries):
            empty.append(stem)
            continue
        best = max(entries, key=lambda entry: entry["shapes"])
        usable.append(
            {
                "stem": stem,
                "image": str(image_path.relative_to(args.root)),
                "json": best["json"],
                "labels": best["labels"],
                "shapes": best["shapes"],
                "area_px": best["area_px"],
            }
        )

    per_class_images: defaultdict[str, set] = defaultdict(set)
    per_class_shapes: Counter = Counter()
    per_class_area: Counter = Counter()
    for item in usable:
        for label, count in item["labels"].items():
            per_class_images[label].add(item["stem"])
            per_class_shapes[label] += count
            per_class_area[label] += item["area_px"]

    summary = {
        "json_total": sum(len(paths) for paths in by_stem.values()),
        "image_total": len(images),
        "usable_pairs": len(usable),
        "missing_image_json": len(missing_images),
        "duplicate_stems": len(duplicates),
        "empty_json": len(empty),
        "classes": {
            label: {
                "images": len(per_class_images[label]),
                "shapes": per_class_shapes[label],
                "area_px": per_class_area[label],
            }
            for label in sorted(per_class_images)
        },
        "usable": usable,
        "missing_images": missing_images,
        "duplicates": duplicates,
        "empty": empty,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"json={summary['json_total']} images={summary['image_total']}")
    print(f"usable pairs={summary['usable_pairs']}")
    print(f"missing images={summary['missing_image_json']} duplicates={summary['duplicate_stems']} empty={summary['empty_json']}")
    print(f"{'class':<16}{'images':>8}{'shapes':>8}{'area_px':>12}")
    for label, stats in summary["classes"].items():
        print(f"{label:<16}{stats['images']:>8}{stats['shapes']:>8}{stats['area_px']:>12}")
    if duplicates:
        print("\n同名 JSON 冲突:")
        for item in duplicates:
            print(f"  {item['stem']} identical={item['identical']} {[e['shapes'] for e in item['entries']]}")
    if missing_images:
        print("\n缺图 JSON:", ", ".join(item["stem"] for item in missing_images))
    print("\nreport:", args.out)


if __name__ == "__main__":
    main()
