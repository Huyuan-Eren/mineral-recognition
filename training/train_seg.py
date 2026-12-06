import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

import segmentation_models_pytorch as smp

from training.class_balance import compute_class_weights, compute_image_weights
from training.crop_dataset import CropDataset
from training.dataset import ThinSectionDataset
from training.ema import ModelEMA, ema_warning
from training.evaluate import confusion_matrix, mean_iou
from training.losses import focal_cross_entropy


def load_split(manifest_path: Path) -> tuple[list[str], list[str]]:
    with Path(manifest_path).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row["image"] for row in rows], [row["mask"] for row in rows]


def build_model(arch: str, num_classes: int, pretrained: bool):
    weights = "imagenet" if pretrained else None
    model_class = smp.Unet if arch == "unet" else smp.DeepLabV3Plus
    return model_class(
        encoder_name="efficientnet-b0",
        encoder_weights=weights,
        in_channels=3,
        classes=num_classes,
    )


def evaluate(model, loader, num_classes: int, device: str) -> float:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            pred = logits.argmax(dim=1).cpu().numpy()
            cm += confusion_matrix(pred, masks.numpy(), num_classes)
    return mean_iou(cm)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", required=True, type=Path)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--loss", choices=["ce_dice", "ce", "focal_dice"], default="ce_dice"
    )
    parser.add_argument("--focal-gamma", default=2.0, type=float)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--class-weights", choices=["auto", "none"], default="auto")
    parser.add_argument("--class-balance", action="store_true")
    parser.add_argument("--ema-decay", default=0.0, type=float)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--crops-per-image", default=1, type=int)
    parser.add_argument("--crop-source", default=0, type=int)
    parser.add_argument("--foreground-prob", default=0.0, type=float)
    parser.add_argument("--val-crop", action="store_true")
    parser.add_argument("--num-workers", default=2, type=int)
    parser.add_argument("--out", default=Path("checkpoints/best.pt"), type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_images, train_masks = load_split(args.train_manifest)
    val_images, val_masks = load_split(args.val_manifest)
    source_size = args.crop_source or args.size

    class_weight_array = compute_class_weights(train_masks, args.num_classes)
    weight_tensor = None
    if args.class_weights == "auto":
        print(
            "class_weights=" + ",".join(f"{w:.3f}" for w in class_weight_array),
            flush=True,
        )
        weight_tensor = torch.tensor(
            class_weight_array, dtype=torch.float32, device=device
        )

    if args.crops_per_image > 1:
        train_dataset = CropDataset(
            train_images,
            train_masks,
            args.size,
            crops_per_image=args.crops_per_image,
            foreground_prob=args.foreground_prob,
            train=not args.no_augment,
            source_size=source_size,
            class_balance=args.class_balance,
            class_weights=class_weight_array if args.class_balance else None,
        )
        print(
            f"train=crop crops_per_image={args.crops_per_image} "
            f"source_size={source_size} foreground_prob={args.foreground_prob}",
            flush=True,
        )
    else:
        train_dataset = ThinSectionDataset(
            train_images, train_masks, args.size, train=not args.no_augment
        )

    sampler = None
    if args.class_balance:
        image_weights = compute_image_weights(train_masks, args.num_classes)
        repeats = args.crops_per_image if args.crops_per_image > 1 else 1
        sampler = WeightedRandomSampler(
            torch.as_tensor(np.repeat(image_weights, repeats), dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
        )
    print(
        f"loss={args.loss} class_balance={args.class_balance} "
        f"ema_decay={args.ema_decay}",
        flush=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    if args.val_crop:
        val_dataset = CropDataset(
            val_images, val_masks, args.size, center=True, source_size=source_size
        )
    else:
        val_dataset = ThinSectionDataset(val_images, val_masks, args.size)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(args.arch, args.num_classes, not args.no_pretrained).to(device)
    ce = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    dice = smp.losses.DiceLoss(mode="multiclass")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        warning = ema_warning(args.ema_decay, len(train_loader) * args.epochs)
        if warning:
            print(warning, flush=True)

    best = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            if args.loss == "ce":
                loss = ce(logits, masks)
            else:
                pixel_loss = (
                    focal_cross_entropy(
                        logits, masks, weight=weight_tensor, gamma=args.focal_gamma
                    )
                    if args.loss == "focal_dice"
                    else ce(logits, masks)
                )
                loss = 0.5 * pixel_loss + 0.5 * dice(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            running += loss.item()
        eval_model = ema.module if ema is not None else model
        score = evaluate(eval_model, val_loader, args.num_classes, device)
        scheduler.step()
        print(
            f"epoch={epoch} loss={running / len(train_loader):.4f} val_mIoU={score:.4f}",
            flush=True,
        )
        if score > best:
            best = score
            torch.save(
                {"model": eval_model.state_dict(), "num_classes": args.num_classes},
                args.out,
            )
            print("saved best model", flush=True)
    print(f"best_val_mIoU={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
