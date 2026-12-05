import csv
import json
from pathlib import Path

from PIL import Image

ROOT = Path("data/ore_public")
OUT = Path("data/ore_raw")
# pyrite_007 主体是 selenodantopaite，不属于六类目标，暂不进标注集
EXCLUDE = {"pyrite_007.png"}
LABELS = ["pyrite", "chalcopyrite", "galena", "sphalerite", "magnetite", "hematite"]

# 拼图按面板切分：(来源, 矿物检索词, [(left, upper, right, lower), ...])
PANELS = {
    "galena_016.png": ("galena", [(7, 7, 473, 357), (485, 7, 951, 357)]),
    "magnetite_025.png": ("magnetite", [(4, 4, 518, 332), (528, 4, 957, 332)]),
    "hematite_031.png": ("hematite", [(0, 327, 475, 693), (485, 327, 960, 693)]),
}


def _write_sample(stem, image: Image.Image, row, credits) -> None:
    image_path = OUT / f"{stem}.jpg"
    if not image_path.exists():
        image.convert("RGB").save(image_path, quality=95)
    with Image.open(image_path) as saved:
        width, height = saved.size

    json_path = OUT / f"{stem}.json"
    if not json_path.exists():
        json_path.write_text(
            json.dumps(
                {
                    "version": "5.4.1",
                    "flags": {},
                    "shapes": [],
                    "imagePath": image_path.name,
                    "imageData": None,
                    "imageHeight": height,
                    "imageWidth": width,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    credits.append(
        {
            "file": image_path.name,
            "search_key": row["mineral"],
            "source_title": row["title"],
            "author": row["author"],
            "license": row["license"],
            "page": row["page"],
            "note": row["note"],
        }
    )


def main() -> None:
    rows = list(
        csv.DictReader((ROOT / "classification.csv").open(encoding="utf-8"))
    )
    OUT.mkdir(parents=True, exist_ok=True)
    credits = []
    index = 0

    for row in rows:
        if row["category"] != "reflected_single":
            continue
        if Path(row["file"]).name in EXCLUDE:
            continue
        index += 1
        with Image.open(ROOT / row["file"]) as image:
            _write_sample(f"{index:02d}-01p", image, row, credits)

    for row in rows:
        if row["category"] != "reflected_panel":
            continue
        name = Path(row["file"]).name
        if name not in PANELS:
            continue
        _, boxes = PANELS[name]
        with Image.open(ROOT / row["file"]) as image:
            for box in boxes:
                index += 1
                _write_sample(f"{index:02d}-01p", image.crop(box), row, credits)

    with (OUT / "credits.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(credits[0].keys()))
        writer.writeheader()
        writer.writerows(credits)

    (OUT / "labels.txt").write_text("\n".join(LABELS) + "\n", encoding="utf-8")
    print("samples:", len(credits), "dir:", OUT)
    for item in credits:
        print(" ", item["file"], item["search_key"], item["license"])


if __name__ == "__main__":
    main()
