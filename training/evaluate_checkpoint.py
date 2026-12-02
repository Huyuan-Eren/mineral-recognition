import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.dataset import ThinSectionDataset
from training.evaluate import (
    confusion_matrix,
    format_report,
    iou_per_class,
    mean_iou,
    pixel_accuracy,
)
from training.train_seg import build_model, load_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=Path("models/best.pt"), type=Path)
    parser.add_argument("--manifest", default=Path("data/processed/test.csv"), type=Path)
    parser.add_argument("--class-names", default=Path("models/class_names.json"), type=Path)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--out", default=Path("data/processed/test_metrics.json"), type=Path)
    args = parser.parse_args()

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    if num_classes != len(class_names):
        raise SystemExit(
            f"checkpoint 类别数 {num_classes} 与 class_names 长度 {len(class_names)} 不一致"
        )

    model = build_model(args.arch, num_classes, pretrained=False)
    model.load_state_dict(state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    images, masks = load_split(args.manifest)
    loader = DataLoader(
        ThinSectionDataset(images, masks, args.size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for batch_images, batch_masks in loader:
            logits = model(batch_images.to(device))
            pred = logits.argmax(dim=1).cpu().numpy()
            cm += confusion_matrix(pred, batch_masks.numpy(), num_classes)

    print(format_report(cm, class_names), flush=True)

    values = iou_per_class(cm)
    payload = {
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "images": len(images),
        "mean_iou": mean_iou(cm),
        "pixel_accuracy": pixel_accuracy(cm),
        "per_class": {
            name: {
                "iou": None if np.isnan(values[index]) else float(values[index]),
                "pixels": int(cm[index].sum()),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
