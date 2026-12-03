import cv2
import numpy as np
import pytest
import torch

from training.dataset import ThinSectionDataset


def test_dataset_returns_normalized_tensors(tmp_path):
    image_path = tmp_path / "a.png"
    mask_path = tmp_path / "a_m.png"
    cv2.imwrite(str(image_path), np.full((64, 64, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(mask_path), np.ones((64, 64), dtype=np.uint8))

    dataset = ThinSectionDataset([image_path], [mask_path], size=32)
    image, mask = dataset[0]

    assert tuple(image.shape) == (3, 32, 32)
    assert image.dtype.is_floating_point
    assert float(image.max()) <= 1.0
    assert tuple(mask.shape) == (32, 32)
    assert mask.dtype == torch.int64


def test_dataset_rejects_length_mismatch(tmp_path):
    image_path = tmp_path / "a.png"
    cv2.imwrite(str(image_path), np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        ThinSectionDataset([image_path], [])


def test_dataset_raises_when_file_missing(tmp_path):
    dataset = ThinSectionDataset([tmp_path / "nope.png"], [tmp_path / "nope_m.png"])
    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_dataset_reads_chinese_filenames(tmp_path):
    image_path = tmp_path / "变3堇青石角岩1-2.jpg"
    mask_path = tmp_path / "变3堇青石角岩1-2_mask.png"
    ok, buffer = cv2.imencode(".jpg", np.full((32, 32, 3), 180, dtype=np.uint8))
    assert ok
    buffer.tofile(str(image_path))
    ok, buffer = cv2.imencode(".png", np.zeros((32, 32), dtype=np.uint8))
    assert ok
    buffer.tofile(str(mask_path))

    dataset = ThinSectionDataset([image_path], [mask_path], size=16)
    image, mask = dataset[0]
    assert tuple(image.shape) == (3, 16, 16)
    assert tuple(mask.shape) == (16, 16)


def test_train_augmentation_keeps_shapes_and_labels(tmp_path):
    image_path = tmp_path / "a.png"
    mask_path = tmp_path / "a_m.png"
    cv2.imwrite(str(image_path), np.full((64, 64, 3), 150, dtype=np.uint8))
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, 32:] = 1
    cv2.imwrite(str(mask_path), mask)

    dataset = ThinSectionDataset([image_path], [mask_path], size=32, train=True)
    image, augmented_mask = dataset[0]
    assert tuple(image.shape) == (3, 32, 32)
    assert tuple(augmented_mask.shape) == (32, 32)
    assert set(augmented_mask.unique().tolist()) <= {0, 1}


def test_dataset_matches_serving_preprocess(tmp_path):
    from backend.app.services.inference import preprocess

    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, (48, 40, 3), dtype=np.uint8)
    image_path = tmp_path / "a.png"
    mask_path = tmp_path / "a_m.png"
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    buffer.tofile(str(image_path))
    cv2.imwrite(str(mask_path), np.zeros((48, 40), dtype=np.uint8))

    dataset = ThinSectionDataset([image_path], [mask_path], size=64)
    image, _ = dataset[0]
    served = preprocess(array, 64)[0]
    assert np.allclose(image.numpy(), served, atol=1e-6)
