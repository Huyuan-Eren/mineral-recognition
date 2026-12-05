import cv2
import numpy as np
from pathlib import Path


def imwrite_u(path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(Path(path).suffix or ".png", image)
    if not ok:
        raise ValueError(f"无法编码 {path}")
    buffer.tofile(str(path))


PALETTE_BGR = [
    (43, 43, 43),
    (47, 165, 255),
    (198, 172, 5),
    (255, 0, 181),
    (0, 135, 1),
    (207, 253, 0),
    (0, 255, 151),
    (200, 142, 255),
    (0, 0, 214),
    (140, 0, 211),
    (255, 226, 158),
    (0, 105, 154),
    (98, 105, 54),
    (255, 165, 175),
    (94, 82, 121),
    (144, 244, 253),
    (102, 110, 200),
    (131, 172, 147),
]


ORE_PALETTE_BGR = [
    (43, 43, 43),
    (47, 165, 255),
    (198, 172, 5),
    (255, 0, 181),
    (0, 135, 1),
    (0, 255, 151),
    (0, 0, 214),
    (217, 255, 198),
    (200, 142, 255),
    (140, 59, 140),
    (0, 78, 107),
    (70, 200, 0),
    (102, 110, 200),
    (98, 105, 54),
    (234, 107, 142),
    (107, 226, 255),
    (131, 172, 147),
    (255, 165, 175),
    (255, 226, 158),
    (158, 107, 158),
    (140, 0, 211),
    (207, 253, 0),
    (0, 105, 154),
]


def render_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    colors: list[tuple[int, int, int]],
    skip_index: int | None = None,
) -> np.ndarray:
    if mask.shape[:2] != image_bgr.shape[:2]:
        raise ValueError("mask 与图像尺寸不一致")
    canvas = image_bgr.copy()
    for index, color in enumerate(colors):
        if skip_index is not None and index == skip_index:
            continue
        canvas[mask == index] = color
    return cv2.addWeighted(image_bgr, 0.5, canvas, 0.5, 0)
