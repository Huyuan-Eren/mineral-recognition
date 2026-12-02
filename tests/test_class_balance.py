import cv2
import numpy as np
import pytest

from training.class_balance import compute_class_weights


def write_mask(path, array):
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    buffer.tofile(str(path))


def test_minor_class_gets_larger_weight(tmp_path):
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[9, :] = 1
    path = tmp_path / "掩膜_1.png"
    write_mask(path, mask)

    weights = compute_class_weights([path], 2)
    assert weights.shape == (2,)
    assert weights[1] > weights[0] > 0


def test_empty_input_returns_ones():
    weights = compute_class_weights([], 4)
    assert np.allclose(weights, np.ones(4))
