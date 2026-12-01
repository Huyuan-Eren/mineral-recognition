import cv2
import numpy as np

from training.dual_polar_experiment.align import align_images


def make_texture(seed=0, size=400):
    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 220, dtype=np.uint8)
    for _ in range(120):
        center = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        radius = int(rng.integers(4, 16))
        color = tuple(int(v) for v in rng.integers(0, 220, 3))
        cv2.circle(image, center, radius, color, -1)
    for _ in range(30):
        start = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        end = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        color = tuple(int(v) for v in rng.integers(0, 220, 3))
        cv2.line(image, start, end, color, 2)
    return image


def test_align_recovers_translation():
    ppl = make_texture()
    shift = np.float32([[1, 0, 6], [0, 1, 4]])
    xpl = cv2.warpAffine(ppl, shift, (ppl.shape[1], ppl.shape[0]))

    result = align_images(ppl, xpl)
    assert result is not None
    aligned, homography = result
    assert homography.shape == (3, 3)

    diff_aligned = np.abs(aligned.astype(np.float32) - ppl.astype(np.float32)).mean()
    diff_raw = np.abs(xpl.astype(np.float32) - ppl.astype(np.float32)).mean()
    assert diff_aligned < diff_raw


def test_blank_images_return_none():
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert align_images(blank, blank) is None
