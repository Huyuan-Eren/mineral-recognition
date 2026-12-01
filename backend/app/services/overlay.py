import cv2
import numpy as np

PALETTE_BGR = [
    (158, 121, 78),
    (43, 142, 242),
    (232, 79, 78),
    (112, 88, 89),
    (87, 166, 151),
    (84, 174, 234),
    (155, 144, 68),
    (84, 53, 253),
    (60, 157, 252),
    (238, 124, 88),
    (0, 0, 0),
]


def render_overlay(
    image_bgr: np.ndarray, mask: np.ndarray, colors: list[tuple[int, int, int]]
) -> np.ndarray:
    if mask.shape[:2] != image_bgr.shape[:2]:
        raise ValueError("mask 与图像尺寸不一致")
    canvas = image_bgr.copy()
    for index, color in enumerate(colors):
        canvas[mask == index] = color
    return cv2.addWeighted(image_bgr, 0.5, canvas, 0.5, 0)
