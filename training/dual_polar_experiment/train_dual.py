import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], size: int = 224):
        self.rows = rows
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        ppl = self.transform(Image.open(row["ppl"]).convert("RGB"))
        xpl = self.transform(Image.open(row["xpl"]).convert("RGB"))
        return ppl, xpl, int(row["label"])


class DualNet(nn.Module):
    def __init__(self, num_classes: int, use_xpl: bool = True, pretrained: bool = True):
        super().__init__()
        self.use_xpl = use_xpl
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Linear(features * (2 if use_xpl else 1), num_classes)

    def forward(self, ppl, xpl):
        feats = [self.backbone(ppl)]
        if self.use_xpl:
            feats.append(self.backbone(xpl))
        return self.head(torch.cat(feats, dim=1))


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def evaluate(model, loader, device) -> float:
    truth: list[int] = []
    pred: list[int] = []
    model.eval()
    with torch.no_grad():
        for ppl, xpl, labels in loader:
            logits = model(ppl.to(device), xpl.to(device))
            pred.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    return float(f1_score(truth, pred, average="macro", zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--size", default=224, type=int)
    parser.add_argument("--num-workers", default=2, type=int)
    parser.add_argument("--no-xpl", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", default=Path("checkpoints/dual.pt"), type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(
        PairDataset(load_rows(args.train), args.size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        PairDataset(load_rows(args.val), args.size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = DualNet(
        args.num_classes,
        use_xpl=not args.no_xpl,
        pretrained=not args.no_pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ppl, xpl, labels in train_loader:
            logits = model(ppl.to(device), xpl.to(device))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = evaluate(model, val_loader, device)
        print(f"epoch={epoch} val_macro_f1={score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save(
                {"model": model.state_dict(), "use_xpl": not args.no_xpl},
                args.out,
            )
    print(f"best_val_macro_f1={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
