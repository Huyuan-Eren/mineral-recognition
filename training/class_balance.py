import cv2
import numpy as np


def _read_mask(path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def compute_class_weights(
    mask_paths, num_classes: int, max_weight: float = 10.0
) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    for path in mask_paths:
        mask = _read_mask(path)
        if mask is None:
            continue
        flat = mask.astype(np.int64).reshape(-1)
        counts += np.bincount(flat, minlength=num_classes)[:num_classes]

    total = int(counts.sum())
    if total == 0:
        return np.ones(num_classes, dtype=np.float32)

    frequency = counts / total
    weights = 1.0 / np.sqrt(np.maximum(frequency, 1e-8))
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.2, max_weight).astype(np.float32)
    weights[0] = min(float(weights[0]), 1.0)
    return weights


def compute_image_weights(
    mask_paths, num_classes: int, max_boost: float = 8.0
) -> np.ndarray:
    """Weight per image by the rarest class it contains, so single-image classes survive."""
    if not mask_paths:
        return np.zeros(0, dtype=np.float32)

    presence = np.zeros((len(mask_paths), num_classes), dtype=bool)
    for row, path in enumerate(mask_paths):
        mask = _read_mask(path)
        if mask is None:
            continue
        counts = np.bincount(
            mask.astype(np.int64).reshape(-1), minlength=num_classes
        )[:num_classes]
        presence[row] = counts > 0

    class_image_count = presence.sum(axis=0)
    raw = np.zeros(len(mask_paths), dtype=np.float64)
    for row in range(len(mask_paths)):
        present = np.flatnonzero(presence[row])
        if present.size:
            raw[row] = np.max(1.0 / np.sqrt(class_image_count[present]))

    mean = raw.mean()
    if mean <= 0:
        return np.ones(len(mask_paths), dtype=np.float32)
    return np.clip(raw / mean, 0.2, max_boost).astype(np.float32)
