import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist())
    effective = [label for label in labels if label in present]
    if not effective:
        return 0.0
    return float(
        f1_score(y_true, y_pred, labels=effective, average="macro", zero_division=0)
    )


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)
