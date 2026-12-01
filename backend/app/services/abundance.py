import numpy as np


def compute_abundance(mask: np.ndarray, class_names: list[str]) -> dict[str, float]:
    if mask.size == 0:
        return {name: 0.0 for name in class_names}
    if mask.max() >= len(class_names) or mask.min() < 0:
        raise ValueError("mask 中的类别标签超出 class_names 范围")
    counts = np.bincount(mask.reshape(-1), minlength=len(class_names))
    total = int(counts.sum())
    return {
        name: float(counts[index]) / total for index, name in enumerate(class_names)
    }
