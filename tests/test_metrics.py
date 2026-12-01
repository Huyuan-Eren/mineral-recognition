import numpy as np
import pytest

from training.evaluate import (
    confusion_matrix,
    iou_per_class,
    mean_iou,
    pixel_accuracy,
)


def test_confusion_matrix_counts():
    pred = np.array([[0, 1], [1, 1]])
    target = np.array([[0, 0], [1, 1]])
    cm = confusion_matrix(pred, target, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]


def test_mean_iou_and_accuracy():
    cm = np.array([[1, 1], [0, 2]])
    assert mean_iou(cm) == pytest.approx(7 / 12)
    assert pixel_accuracy(cm) == pytest.approx(0.75)


def test_iou_ignores_absent_classes():
    pred = np.zeros((2, 2), dtype=np.int64)
    target = np.zeros((2, 2), dtype=np.int64)
    cm = confusion_matrix(pred, target, 3)
    values = iou_per_class(cm)
    assert np.isnan(values[1]) and np.isnan(values[2])
    assert mean_iou(cm) == pytest.approx(1.0)
