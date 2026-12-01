import numpy as np
import pytest

from training.dual_polar_experiment.compare import confusion, macro_f1


def test_perfect_predictions():
    truth = np.array([0, 1, 1, 0])
    assert macro_f1(truth, truth, labels=[0, 1]) == pytest.approx(1.0)


def test_confusion_shape_and_values():
    truth = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    cm = confusion(truth, pred, labels=[0, 1])
    assert cm.shape == (2, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    assert macro_f1(truth, pred, labels=[0, 1]) == pytest.approx(0.7333333, abs=1e-4)


def test_macro_f1_ignores_absent_class():
    truth = np.array([0, 0, 0, 0])
    pred = np.array([0, 0, 0, 0])
    assert macro_f1(truth, pred, labels=[0, 1]) == pytest.approx(1.0)
