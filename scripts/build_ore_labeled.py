import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

NORMALIZE = {
    "oripment": "orpiment",
    "oripiment": "orpiment",
}

# 同学在核对单上确认的取舍：stem -> 采用哪个文件夹的 JSON
DECISIONS = {
    "方铅矿（-）5": "新建文件夹",
    "闪锌矿（-）2": "新建文件夹",
    "闪锌矿（-）3": "新建文件夹",
    "闪锌矿（-）4": "新建文件夹",
    "闪锌矿（-）5": "已完成",
    "黄铁矿新（-）1": "已完成",
    "黄铁矿新（-）2": "已完成",
    "黄铁矿新（-）3": "已完成",
}

PATTERN = re.compile(r"^(?P<name>.*?)[（(](?P<pol>[+-])[）)]\s*(?P<rest>.*)$")


def normalize(label: str) -> str:
    key = (label or "").strip().lower()
    return NORMALIZE.get(key, key)


def parse_stem(stem: str):
    match = PATTERN.match(stem)
    if not match:
        return stem, "p", 1
    name = match.group("name").strip()
    pol = "c" if match.group("pol") == "+" else "p"
    rest = match.group("rest").strip()
    numbers = re.findall(r"\d+", rest)
    index = int(numbers[-1]) if numbers else 1
    extra = re.sub(r"\d+", "", rest).strip()
    base = f"{name}{extra}".strip()
    return base, pol, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path("marked_photos"), type=Path)
    parser.add_argument("--out", default=Path("data/ore_labeled"), type=Path)
    args = parser.parse_args()

    images = {}
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for path in args.root.rglob(pattern):
            images.setdefault(path.stem, path)

    by_stem: defaultdict[str, list[Path]] = defaultdict(list)
    for path in args.root.rglob("*.json"):
        by_stem[path.stem].append(path)

    args.out.mkdir(parents=True, exist_ok=True)
    groups: defaultdict[tuple, list] = defaultdict(list)
    skipped = []

    for stem, paths in sorted(by_stem.items()):
        image_path = images.get(stem)
        if image_path is None:
            skipped.append((stem, "缺图"))
            continue
        chosen = None
        if stem in DECISIONS:
            wanted = DECISIONS[stem]
            for path in paths:
                if path.parent.name == wanted:
                    chosen = path
                    break
        if chosen is None:
            chosen = max(paths, key=lambda p: len(json.loads(p.read_text(encoding="utf-8")).get("shapes", [])))
        data = json.loads(chosen.read_text(encoding="utf-8"))
        if not data.get("shapes"):
            skipped.append((stem, "空标注"))
            continue
        base, pol, index = parse_stem(stem)
        groups[(base, index)].append((stem, chosen, image_path, data, pol))

    slide_numbers = {}
    mapping_rows = []
    for (base, index) in sorted(groups):
        slide_numbers.setdefault((base, index), len(slide_numbers) + 1)

    for (base, index), items in sorted(groups.items()):
        slide = slide_numbers[(base, index)]
        for stem, json_path, image_path, data, pol in items:
            new_stem = f"{slide:03d}-01{pol}"
            target_image = args.out / f"{new_stem}.jpg"
            if not target_image.exists():
                Image.open(image_path).convert("RGB").save(target_image, quality=95)
            shapes = []
            for shape in data.get("shapes", []):
                shapes.append({**shape, "label": normalize(shape.get("label"))})
            payload = {
                "version": data.get("version", "5.4.1"),
                "flags": data.get("flags", {}),
                "shapes": shapes,
                "imagePath": target_image.name,
                "imageData": None,
                "imageHeight": data.get("imageHeight"),
                "imageWidth": data.get("imageWidth"),
            }
            (args.out / f"{new_stem}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            labels = Counter(shape["label"] for shape in shapes)
            mapping_rows.append(
                {
                    "new_name": new_stem,
                    "original_stem": stem,
                    "source_json": str(json_path.relative_to(args.root)),
                    "source_image": str(image_path.relative_to(args.root)),
                    "mineral_group": base,
                    "field_index": index,
                    "polarization": "正交(+)" if pol == "c" else "单偏光(-)",
                    "labels": " ".join(f"{k}:{v}" for k, v in labels.items()),
                }
            )

    with (args.out / "mapping.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_rows)

    class_images: defaultdict[str, set] = defaultdict(set)
    class_shapes: Counter = Counter()
    for row in mapping_rows:
        for item in row["labels"].split():
            label, count = item.split(":")
            class_images[label].add(row["new_name"])
            class_shapes[label] += int(count)

    print("pairs:", len(mapping_rows), "slides:", len(slide_numbers), "skipped:", len(skipped))
    for stem, reason in skipped:
        print("  skipped", stem, reason)
    print(f"{'class':<16}{'images':>8}{'shapes':>8}")
    for label in sorted(class_images):
        print(f"{label:<16}{len(class_images[label]):>8}{class_shapes[label]:>8}")
    print("mapping:", args.out / "mapping.csv")


if __name__ == "__main__":
    main()
