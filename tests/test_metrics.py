import numpy as np
import pytest

from training.evaluate import (
    confusion_matrix,
    format_report,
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


def test_format_report_contains_per_class_and_summary():
    cm = np.array([[1, 1], [0, 2]])
    report = format_report(cm, ["class_a", "class_b"])
    assert "class_a" in report and "0.500" in report
    assert "class_b" in report and "0.667" in report
    assert "mIoU" in report and "0.583" in report
    assert "0.750" in report


def test_format_report_marks_absent_class_nan():
    cm = np.array([[2, 0], [0, 0]])
    report = format_report(cm, ["a", "b"])
    assert "nan" in report
