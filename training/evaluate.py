import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    pred = pred.reshape(-1).astype(np.int64)
    target = target.reshape(-1).astype(np.int64)
    indices = target * num_classes + pred
    return np.bincount(indices, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    intersection = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1), np.nan)


def mean_iou(cm: np.ndarray) -> float:
    values = iou_per_class(cm)
    if not np.any(~np.isnan(values)):
        return 0.0
    return float(np.nanmean(values))


def pixel_accuracy(cm: np.ndarray) -> float:
    total = cm.sum()
    return float(np.diag(cm).sum() / total) if total else 0.0


def format_report(cm: np.ndarray, class_names: list[str]) -> str:
    values = iou_per_class(cm)
    lines = [f"{'class':<24}{'IoU':>8}{'pixels':>10}"]
    for index, name in enumerate(class_names):
        iou = "nan" if np.isnan(values[index]) else f"{values[index]:.3f}"
        lines.append(f"{name:<24}{iou:>8}{int(cm[index].sum()):>10}")
    lines.append(f"{'mIoU':<24}{mean_iou(cm):>8.3f}")
    lines.append(f"{'pixel_acc':<24}{pixel_accuracy(cm):>8.3f}")
    return "\n".join(lines)
