import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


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
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument(
        "--class-set", default=Path("training/class_sets/ore_v1.json"), type=Path
    )
    parser.add_argument("--labels", default=Path("data/ore_raw/labels.txt"), type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    class_set = json.loads(args.class_set.read_text(encoding="utf-8"))
    alias_to_key = class_set["labels"]
    known_keys = set(alias_to_key.values())
    whitelist = (
        {line.strip() for line in args.labels.read_text(encoding="utf-8").splitlines() if line.strip()}
        if args.labels.exists()
        else set()
    )

    shapes_per_label: Counter = Counter()
    images_per_label: defaultdict[str, set] = defaultdict(set)
    area_per_label: Counter = Counter()
    files = sorted(args.dir.glob("*.json"))
    empty_files = []

    for json_path in files:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        shapes = data.get("shapes", [])
        if not shapes:
            empty_files.append(json_path.name)
        for shape in shapes:
            label = shape.get("label")
            if not label:
                continue
            shapes_per_label[label] += 1
            images_per_label[label].add(json_path.stem)
            area_per_label[label] += polygon_area(shape.get("points", []))

    mapped = {label: alias_to_key[label] for label in shapes_per_label if label in alias_to_key}
    unknown = sorted(label for label in shapes_per_label if label not in alias_to_key)
    whitelisted_but_ignored = sorted(label for label in unknown if label in whitelist)
    typos = sorted(label for label in unknown if label.lower() in {k.lower() for k in alias_to_key})

    print(f"files={len(files)} annotated={len(files) - len(empty_files)} empty={len(empty_files)}")
    print(f"{'label':<16}{'key':<16}{'shapes':>8}{'images':>8}{'area_px':>12}")
    for label, count in shapes_per_label.most_common():
        print(
            f"{label:<16}{mapped.get(label, '-'):<16}{count:>8}"
            f"{len(images_per_label[label]):>8}{int(area_per_label[label]):>12}"
        )
    print("\nknown keys:", sorted(known_keys))
    if unknown:
        print("\n不在类别集里的标签（转换时会被忽略）:")
        for label in unknown:
            note = []
            if label in whitelist:
                note.append("在 labels.txt 白名单里，但类别集没有映射")
            if label in typos:
                note.append("疑似拼写错误")
            print(f"  - {label}  shapes={shapes_per_label[label]} {'；'.join(note)}")
    else:
        print("\n没有未知标签。")
    if empty_files:
        print("\n无标注文件:", ", ".join(empty_files[:10]))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "files": len(files),
                    "labels": {
                        label: {
                            "key": mapped.get(label),
                            "shapes": shapes_per_label[label],
                            "images": sorted(images_per_label[label]),
                            "area_px": int(area_per_label[label]),
                        }
                        for label in shapes_per_label
                    },
                    "unknown_labels": unknown,
                    "empty_files": empty_files,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print("\nreport:", args.out)


if __name__ == "__main__":
    main()
