import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from training.dataset import ThinSectionDataset, _imread
from training.evaluate import confusion_matrix, format_report, iou_per_class, pixel_accuracy
from training.train_seg import build_model, load_split


def _tile_starts(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def _preprocess_tile(tile_bgr: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(tile_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


def _tiled_probabilities(
    models,
    image_bgr: np.ndarray,
    num_classes: int,
    size: int,
    max_side: int,
    overlap: float,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, int, int]:
    models = list(models)
    height, width = image_bgr.shape[:2]
    if max_side and max(height, width) > max_side:
        scale = max_side / max(height, width)
        image_bgr = cv2.resize(
            image_bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    processed_height, processed_width = image_bgr.shape[:2]
    pad_bottom = max(0, size - processed_height)
    pad_right = max(0, size - processed_width)
    if pad_bottom or pad_right:
        image_bgr = cv2.copyMakeBorder(
            image_bgr, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101
        )
    height, width = image_bgr.shape[:2]
    stride = max(1, int(round(size * (1 - overlap))))
    coords = [
        (top, left)
        for top in _tile_starts(height, size, stride)
        for left in _tile_starts(width, size, stride)
    ]
    sums = np.zeros((height, width, num_classes), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    for model in models:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(coords), batch_size):
                chunk = coords[start : start + batch_size]
                batch = np.stack(
                    [
                        _preprocess_tile(
                            image_bgr[top : top + size, left : left + size], size
                        )
                        for top, left in chunk
                    ]
                )
                logits = model(torch.from_numpy(batch).to(device))
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
                for index, (top, left) in enumerate(chunk):
                    sums[top : top + size, left : left + size] += np.transpose(
                        probabilities[index], (1, 2, 0)
                    )
                    counts[top : top + size, left : left + size] += 1.0
    averaged = sums / counts[..., None]
    return averaged[:processed_height, :processed_width], processed_height, processed_width


def tiled_mask(
    model,
    image_bgr: np.ndarray,
    num_classes: int,
    size: int,
    max_side: int,
    overlap: float,
    batch_size: int,
    device: str,
) -> np.ndarray:
    averaged, _, _ = _tiled_probabilities(
        [model],
        image_bgr,
        num_classes,
        size,
        max_side,
        overlap,
        batch_size,
        device,
    )
    return averaged.argmax(axis=2).astype(np.int64)


def summarize(cm: np.ndarray, class_names: list[str], per_image: list[dict]) -> dict:
    ious = iou_per_class(cm)
    truth = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "iou": None if np.isnan(ious[index]) else float(ious[index]),
            "pixels": int(truth[index]),
            "predicted_pixels": int(predicted[index]),
        }

    def mean_over(indices):
        values = [ious[i] for i in indices if not np.isnan(ious[i])]
        return float(np.mean(values)) if values else 0.0

    all_indices = list(range(len(class_names)))
    mineral_indices = [i for i in all_indices if i != 0]
    present = [i for i in all_indices if truth[i] > 0]
    present_minerals = [i for i in present if i != 0]
    return {
        "mean_iou": mean_over(all_indices),
        "mean_iou_minerals": mean_over(mineral_indices),
        "mean_iou_present": mean_over(present),
        "mean_iou_present_minerals": mean_over(present_minerals),
        "pixel_accuracy": pixel_accuracy(cm),
        "per_class": per_class,
        "present_classes": [class_names[i] for i in present],
        "confusion_matrix": cm.tolist(),
        "per_image": sorted(
            per_image, key=lambda item: item["pixel_accuracy"]
        ),
    }


def evaluate_folds(
    checkpoints: Path,
    kfold_dir: Path,
    class_names: list[str],
    size: int,
    folds: int,
    arch: str,
) -> tuple[np.ndarray, list[dict]]:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image: list[dict] = []
    for fold in range(folds):
        state = torch.load(checkpoints / f"fold{fold}.pt", map_location="cpu")
        if int(state["num_classes"]) != num_classes:
            raise ValueError(
                f"fold{fold} 的类别数 {state['num_classes']} 与 {num_classes} 不一致"
            )
        model = build_model(arch, num_classes, pretrained=False)
        model.load_state_dict(state["model"])
        model.eval()

        images, masks = load_split(kfold_dir / f"fold{fold}_val.csv")
        dataset = ThinSectionDataset(images, masks, size)
        for index in range(len(dataset)):
            tensor, target = dataset[index]
            with torch.no_grad():
                logits = model(tensor.unsqueeze(0))
            pred = logits.argmax(dim=1)[0].numpy()
            target_np = target.numpy()
            cm += confusion_matrix(pred, target_np, num_classes)
            per_image.append(
                {
                    "fold": fold,
                    "image": images[index],
                    "pixel_accuracy": float((pred == target_np).mean()),
                }
            )
    return cm, per_image


def evaluate_folds_tiled(
    checkpoints: Path,
    kfold_dir: Path,
    class_names: list[str],
    size: int,
    folds: int,
    arch: str,
    max_side: int,
    overlap: float,
    batch_size: int,
    device: str,
    limit: int = 0,
) -> tuple[np.ndarray, list[dict]]:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image: list[dict] = []
    for fold in range(folds):
        state = torch.load(checkpoints / f"fold{fold}.pt", map_location="cpu")
        if int(state["num_classes"]) != num_classes:
            raise ValueError(
                f"fold{fold} 的类别数 {state['num_classes']} 与 {num_classes} 不一致"
            )
        model = build_model(arch, num_classes, pretrained=False).to(device)
        model.load_state_dict(state["model"])
        model.eval()

        images, masks = load_split(kfold_dir / f"fold{fold}_val.csv")
        if limit:
            images, masks = images[:limit], masks[:limit]
        for image_path, mask_path in zip(images, masks):
            image = _imread(image_path, cv2.IMREAD_COLOR)
            target = _imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if image is None or target is None:
                raise FileNotFoundError(f"无法读取 {image_path} 或 {mask_path}")
            pred = tiled_mask(
                model,
                image,
                num_classes,
                size,
                max_side,
                overlap,
                batch_size,
                device,
            )
            pred = cv2.resize(
                pred.astype(np.uint8),
                (target.shape[1], target.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int64)
            cm += confusion_matrix(pred, target, num_classes)
            per_image.append(
                {
                    "fold": fold,
                    "image": image_path,
                    "pixel_accuracy": float((pred == target).mean()),
                }
            )
    return cm, per_image


def evaluate_manifest_tiled(
    checkpoints: Path,
    manifest: Path,
    class_names: list[str],
    size: int,
    folds: int,
    arch: str,
    max_side: int,
    overlap: float,
    batch_size: int,
    device: str,
    limit: int = 0,
) -> tuple[np.ndarray, list[dict]]:
    num_classes = len(class_names)
    models = []
    for fold in range(folds):
        state = torch.load(checkpoints / f"fold{fold}.pt", map_location="cpu")
        if int(state["num_classes"]) != num_classes:
            raise ValueError(
                f"fold{fold} 的类别数 {state['num_classes']} 与 {num_classes} 不一致"
            )
        model = build_model(arch, num_classes, pretrained=False).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        models.append(model)

    images, masks = load_split(manifest)
    if limit:
        images, masks = images[:limit], masks[:limit]
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image: list[dict] = []
    for image_path, mask_path in zip(images, masks):
        image = _imread(image_path, cv2.IMREAD_COLOR)
        target = _imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None or target is None:
            raise FileNotFoundError(f"无法读取 {image_path} 或 {mask_path}")
        probabilities, _, _ = _tiled_probabilities(
            models,
            image,
            num_classes,
            size,
            max_side,
            overlap,
            batch_size,
            device,
        )
        pred = probabilities.argmax(axis=2).astype(np.int64)
        pred = cv2.resize(
            pred.astype(np.uint8),
            (target.shape[1], target.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int64)
        cm += confusion_matrix(pred, target, num_classes)
        per_image.append(
            {
                "image": image_path,
                "pixel_accuracy": float((pred == target).mean()),
            }
        )
    return cm, per_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--kfold-dir", default=Path("data/processed_v2/kfold"), type=Path)
    parser.add_argument(
        "--class-names", default=Path("data/processed_v2/class_names.json"), type=Path
    )
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--folds", default=5, type=int)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--max-side", default=0, type=int)
    parser.add_argument("--overlap", default=0.125, type=float)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--limit", default=0, type=int)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    if args.manifest:
        if not args.max_side:
            raise SystemExit("--manifest 需要同时指定 --max-side")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cm, per_image = evaluate_manifest_tiled(
            args.checkpoints,
            args.manifest,
            class_names,
            args.size,
            args.folds,
            args.arch,
            args.max_side,
            args.overlap,
            args.batch_size,
            device,
            args.limit,
        )
    elif args.max_side:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cm, per_image = evaluate_folds_tiled(
            args.checkpoints,
            args.kfold_dir,
            class_names,
            args.size,
            args.folds,
            args.arch,
            args.max_side,
            args.overlap,
            args.batch_size,
            device,
            args.limit,
        )
    else:
        cm, per_image = evaluate_folds(
            args.checkpoints,
            args.kfold_dir,
            class_names,
            args.size,
            args.folds,
            args.arch,
        )
    report = summarize(cm, class_names, per_image)
    report["checkpoints"] = str(args.checkpoints)
    report["kfold_dir"] = str(args.kfold_dir)
    report["folds"] = args.folds
    report["size"] = args.size
    report["max_side"] = args.max_side
    report["num_images"] = len(per_image)

    print(format_report(cm, class_names))
    print(
        f"mIoU_minerals={report['mean_iou_minerals']:.4f} "
        f"mIoU_present={report['mean_iou_present']:.4f} "
        f"mIoU_present_minerals={report['mean_iou_present_minerals']:.4f}"
    )
    print(f"images={len(per_image)}")
    worst = report["per_image"][:5]
    for item in worst:
        fold_label = item.get("fold", "manifest")
        print(f"worst: {item['pixel_accuracy']:.3f} {fold_label} {item['image']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
