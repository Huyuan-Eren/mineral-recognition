import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=Path("data/processed_ore"), type=Path)
    parser.add_argument("--dst", default=Path("data/processed_ore_2k"), type=Path)
    parser.add_argument("--width", default=2048, type=int)
    args = parser.parse_args()

    rows = list(csv.DictReader((args.src / "manifest.csv").open(encoding="utf-8")))
    images_dir = args.dst / "images"
    masks_dir = args.dst / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    out_rows = []
    for row in rows:
        image = cv2.imdecode(np.fromfile(row["image"], np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(row["mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape[:2]
        scale = args.width / width
        new_size = (args.width, max(1, round(height * scale)))
        small_image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask, new_size, interpolation=cv2.INTER_NEAREST)

        stem = Path(row["image"]).stem
        image_path = images_dir / f"{stem}.jpg"
        mask_path = masks_dir / f"{stem}.png"
        cv2.imencode(".jpg", small_image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(image_path))
        cv2.imencode(".png", small_mask)[1].tofile(str(mask_path))

        out_rows.append(
            {
                "slide_id": row["slide_id"],
                "image": image_path.as_posix(),
                "mask": mask_path.as_posix(),
                "classes": row["classes"],
            }
        )

    with (args.dst / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    class_names = json.loads((args.src / "class_names.json").read_text(encoding="utf-8"))
    (args.dst / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("rows", len(out_rows), "dst", args.dst)


if __name__ == "__main__":
    main()
