import cv2
import numpy as np

from training.crop_dataset import CropDataset


def _write_pair(tmp_path, image, mask, name="a"):
    image_path = tmp_path / f"{name}.png"
    mask_path = tmp_path / f"{name}.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(mask_path), mask)
    return image_path, mask_path


def test_crop_keeps_image_and_mask_aligned(tmp_path):
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[100:500, 200:700] = 4
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image[:, :, 0] = mask
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset(
        [image_path], [mask_path], size=256, crops_per_image=5, train=False
    )
    for index in range(len(dataset)):
        image_tensor, mask_tensor = dataset[index]
        assert image_tensor.shape == (3, 256, 256)
        assert mask_tensor.shape == (256, 256)
        recovered = np.rint(image_tensor[2].numpy() * 255).astype(np.uint8)
        assert np.array_equal(recovered, mask_tensor.numpy().astype(np.uint8))


def test_foreground_sampling_includes_mineral(tmp_path):
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[520:540, 700:720] = 3
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        crops_per_image=10,
        foreground_prob=1.0,
        train=False,
    )
    hits = sum(int((dataset[index][1] == 3).any()) for index in range(len(dataset)))
    assert hits == len(dataset)


def test_center_crop_is_deterministic(tmp_path):
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[236:364, 336:464] = 7
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset(
        [image_path, image_path],
        [mask_path, mask_path],
        size=128,
        center=True,
        train=False,
    )
    for index in range(len(dataset)):
        _, mask_tensor = dataset[index]
        assert int((mask_tensor == 7).sum()) == 128 * 128


def test_small_image_is_padded(tmp_path):
    mask = np.zeros((100, 80), dtype=np.uint8)
    image = np.zeros((100, 80, 3), dtype=np.uint8)
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset([image_path], [mask_path], size=128, train=False)
    image_tensor, mask_tensor = dataset[0]
    assert image_tensor.shape == (3, 128, 128)
    assert mask_tensor.shape == (128, 128)


def test_source_size_resizes_crop_to_model_input(tmp_path):
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[100:500, 200:700] = 6
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image[:, :, 0] = mask
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        source_size=320,
        center=True,
        train=False,
    )
    image_tensor, mask_tensor = dataset[0]
    assert image_tensor.shape == (3, 128, 128)
    assert mask_tensor.shape == (128, 128)
    assert float((mask_tensor == 6).float().mean()) > 0.5


def _rare_class_pair(tmp_path):
    mask = np.zeros((800, 800), dtype=np.uint8)
    mask[0:700, :] = 1
    mask[750:780, 10:40] = 5
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    return _write_pair(tmp_path, image, mask)


def test_class_balance_oversamples_rare_class(tmp_path):
    image_path, mask_path = _rare_class_pair(tmp_path)
    weights = np.ones(23, dtype=np.float32)
    weights[5] = 50.0

    balanced = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        crops_per_image=200,
        foreground_prob=1.0,
        train=False,
        class_balance=True,
        class_weights=weights,
    )
    uniform = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        crops_per_image=200,
        foreground_prob=1.0,
        train=False,
    )

    balanced_hits = sum(
        int((balanced[index][1] == 5).any()) for index in range(len(balanced))
    )
    uniform_hits = sum(
        int((uniform[index][1] == 5).any()) for index in range(len(uniform))
    )

    assert balanced_hits >= 0.8 * len(balanced)
    assert uniform_hits <= 0.1 * len(uniform)


def test_class_balance_never_centres_on_background(tmp_path):
    mask = np.zeros((800, 800), dtype=np.uint8)
    mask[750:780, 10:40] = 3
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    image_path, mask_path = _write_pair(tmp_path, image, mask)
    weights = np.ones(23, dtype=np.float32)
    weights[0] = 1000.0

    dataset = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        crops_per_image=50,
        foreground_prob=1.0,
        train=False,
        class_balance=True,
        class_weights=weights,
    )

    assert all(
        int((dataset[index][1] == 3).any()) for index in range(len(dataset))
    )


def test_class_coords_are_capped(tmp_path):
    mask = np.ones((500, 500), dtype=np.uint8)
    image = np.zeros((500, 500, 3), dtype=np.uint8)
    image_path, mask_path = _write_pair(tmp_path, image, mask)

    dataset = CropDataset(
        [image_path],
        [mask_path],
        size=128,
        train=False,
        class_balance=True,
        class_weights=np.ones(23, dtype=np.float32),
        max_coords_per_class=1024,
    )

    ys, _ = dataset.class_coords(0)[1]
    assert len(ys) == 1024
