import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.dataset import ThinSectionDataset
from training.evaluate import (
    confusion_matrix,
    format_report,
    iou_per_class,
    mean_iou,
    pixel_accuracy,
)
from training.train_seg import build_model, load_split
from training.tta import ensemble_probabilities, tta_probabilities


def load_model(path: Path):
    state = torch.load(path, map_location="cpu")
    model = build_model("unet", int(state["num_classes"]), pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--manifest", default=Path("data/processed/test.csv"), type=Path)
    parser.add_argument("--class-names", default=Path("models/class_names.json"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--ood-image", type=Path)
    parser.add_argument("--ood-threshold", default=0.5, type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    models = [load_model(path) for path in args.checkpoints]
    num_classes = len(class_names)

    images, masks = load_split(args.manifest)
    dataset = ThinSectionDataset(images, masks, args.size)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for index in range(len(dataset)):
            image, mask = dataset[index]
            batch = image.unsqueeze(0)
            probabilities = []
            for model in models:
                if args.no_tta:
                    probabilities.append(torch.softmax(model(batch), dim=1))
                else:
                    probabilities.append(tta_probabilities(model, batch))
            merged = ensemble_probabilities(probabilities)
            prediction = merged.argmax(dim=1)[0].numpy()
            cm += confusion_matrix(prediction, mask.numpy(), num_classes)

    print(f"checkpoints={[str(p) for p in args.checkpoints]} tta={not args.no_tta}")
    print(format_report(cm, class_names), flush=True)

    class_iou = iou_per_class(cm)
    payload = {
        "checkpoints": [str(path) for path in args.checkpoints],
        "tta": not args.no_tta,
        "mean_iou": mean_iou(cm),
        "pixel_accuracy": pixel_accuracy(cm),
        "per_class": {
            name: {
                "iou": None if np.isnan(class_iou[i]) else float(class_iou[i]),
                "pixels": int(cm[i].sum()),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }

    if args.ood_image:
        import cv2

        from backend.app.services.inference import preprocess

        data = np.fromfile(str(args.ood_image), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        tensor = torch.from_numpy(preprocess(image, args.size))
        probabilities = []
        with torch.no_grad():
            for model in models:
                probabilities.append(
                    tta_probabilities(model, tensor)
                    if not args.no_tta
                    else torch.softmax(model(tensor), dim=1)
                )
        merged = ensemble_probabilities(probabilities)[0]
        confidence = merged.max(dim=0).values.numpy()
        unknown_ratio = float((confidence < args.ood_threshold).mean())
        payload["ood_unknown_ratio"] = unknown_ratio
        print(
            f"ood: unknown_ratio={unknown_ratio:.3f} at threshold={args.ood_threshold}",
            flush=True,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
