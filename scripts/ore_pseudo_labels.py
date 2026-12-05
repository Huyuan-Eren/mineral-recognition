import argparse
import csv
import json
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

KEYWORDS = {
    "pyrite": ["pyrite", "py", "黄铁矿"],
    "chalcopyrite": ["chalcopyrite", "ccp", "黄铜矿"],
    "galena": ["galena", "gn", "方铅矿"],
    "sphalerite": ["sphalerite", "sp", "闪锌矿"],
    "magnetite": ["magnetite", "mag", "磁铁矿"],
    "hematite": ["hematite", "hem", "赤铁矿"],
}


def allowed_classes(row: dict) -> set[str]:
    text = f"{row['source_title']} {row['note']}".lower()
    found = set()
    for key, words in KEYWORDS.items():
        for word in words:
            if re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text):
                found.add(key)
                break
    return found


PROTOTYPES = {
    "pyrite": (190, 0.18, 25),
    "chalcopyrite": (180, 0.45, 60),
    "galena": (200, 0.04, 5),
    "sphalerite": (100, 0.10, 5),
    "magnetite": (135, 0.08, 5),
    "hematite": (160, 0.12, 0),
}
BRIGHT = {"pyrite", "chalcopyrite", "galena"}


def classify(mean_bgr: np.ndarray, allowed: set[str]) -> str | None:
    b, g, r = [float(v) for v in mean_bgr]
    value = max(r, g, b)
    saturation = (max(r, g, b) - min(r, g, b)) / value if value else 0.0
    yellowish = (r + g) / 2 - b

    if value < 70:
        return None
    if allowed <= BRIGHT and value < 140:
        return None
    if allowed.isdisjoint(BRIGHT) and (value >= 175 or saturation >= 0.25):
        return None

    best, best_distance = None, 1e9
    for key in allowed:
        proto_value, proto_saturation, proto_yellow = PROTOTYPES[key]
        distance = (
            ((value - proto_value) / 255) ** 2
            + (saturation - proto_saturation) ** 2
            + ((yellowish - proto_yellow) / 100) ** 2
        ) ** 0.5
        if distance < best_distance:
            best, best_distance = key, distance
    if best is None or best_distance > 0.55:
        return None
    return best


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float((a & b).sum())
    union = float((a | b).sum())
    return inter / union if union else 0.0


def mask_to_polygon(mask: np.ndarray, epsilon: float = 1.5):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 30:
        return None
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        return None
    return [[float(x), float(y)] for x, y in approx.reshape(-1, 2)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default=Path("data/ore_raw"), type=Path)
    parser.add_argument("--out-dir", default=Path("data/ore_pseudo_raw"), type=Path)
    parser.add_argument("--model", default="efficientsam:10m")
    parser.add_argument("--grid", default=48, type=int)
    parser.add_argument("--min-area", default=150, type=int)
    parser.add_argument("--max-area-frac", default=0.35, type=float)
    parser.add_argument("--limit", default=0, type=int)
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    import osam

    credits = {
        row["file"]: row
        for row in csv.DictReader((args.images_dir / "credits.csv").open(encoding="utf-8"))
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = osam.Client(device="cpu")

    images = sorted(args.images_dir.glob("*.jpg"))
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        images = [path for path in images if path.name in wanted]
    if args.limit:
        images = images[: args.limit]

    for image_path in images:
        started = time.time()
        bgr = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        allowed = allowed_classes(credits.get(image_path.name, {})) or set(KEYWORDS)

        candidates: list[np.ndarray] = []
        ys = np.arange(args.grid // 2, height, args.grid)
        xs = np.arange(args.grid // 2, width, args.grid)
        for y in ys:
            for x in xs:
                annotations = client.segment(
                    args.model,
                    rgb,
                    points=np.array([[x, y]], dtype=np.float32),
                    point_labels=np.array([1]),
                    keep_alive=60,
                )
                if not annotations:
                    continue
                mask = np.asarray(annotations[0].mask, dtype=bool)
                if mask.shape != (height, width):
                    mask = cv2.resize(
                        mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                area = int(mask.sum())
                if area < args.min_area or area > args.max_area_frac * height * width:
                    continue
                candidates.append(mask)

        candidates.sort(key=lambda item: int(item.sum()), reverse=True)
        unique: list[np.ndarray] = []
        for mask in candidates:
            if any(iou(mask, kept_mask) > 0.5 for kept_mask in unique):
                continue
            unique.append(mask)

        shapes = []
        for mask in unique:
            label = classify(bgr[mask].mean(axis=0), allowed)
            if label is None:
                continue
            polygon = mask_to_polygon(mask)
            if polygon is None:
                continue
            shapes.append(
                {
                    "label": label,
                    "points": polygon,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                }
            )

        if not shapes and unique:
            fallback = sorted(allowed)[0] if allowed else "pyrite"
            ranked = sorted(unique, key=lambda m: float(bgr[m].mean()), reverse=True)
            for mask in ranked[:5]:
                if float(bgr[mask].mean()) < 110:
                    continue
                polygon = mask_to_polygon(mask)
                if polygon is None:
                    continue
                shapes.append(
                    {
                        "label": fallback,
                        "points": polygon,
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {},
                    }
                )

        shutil.copy2(image_path, args.out_dir / image_path.name)
        (args.out_dir / f"{image_path.stem}.json").write_text(
            json.dumps(
                {
                    "version": "5.4.1",
                    "flags": {},
                    "shapes": shapes,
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
        print(
            f"{image_path.name}: candidates={len(candidates)} unique={len(unique)} shapes={len(shapes)} "
            f"{sorted({s['label'] for s in shapes})} "
            f"{round(time.time() - started, 1)}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
