import cv2
import numpy as np
import pytest

from training.class_balance import compute_class_weights, compute_image_weights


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


def test_image_with_rare_class_gets_larger_weight(tmp_path):
    paths = []
    for index in range(3):
        path = tmp_path / f"common{index}.png"
        write_mask(path, np.ones((10, 10), dtype=np.uint8))
        paths.append(path)
    rare_path = tmp_path / "rare.png"
    write_mask(rare_path, np.full((10, 10), 9, dtype=np.uint8))

    weights = compute_image_weights(paths + [rare_path], 10)

    assert weights.shape == (4,)
    assert weights[3] > weights[0] > 0


def test_image_weight_respects_max_boost(tmp_path):
    paths = []
    for index in range(10):
        path = tmp_path / f"common{index}.png"
        write_mask(path, np.ones((10, 10), dtype=np.uint8))
        paths.append(path)
    rare_path = tmp_path / "rare.png"
    write_mask(rare_path, np.full((10, 10), 9, dtype=np.uint8))

    weights = compute_image_weights(paths + [rare_path], 10, max_boost=1.5)

    assert weights.max() <= 1.5
