import cv2
import numpy as np

from backend.app.services.overlay import PALETTE_BGR, render_overlay


def test_overlay_blends_selected_color():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.ones((10, 10), dtype=np.int32)
    colors = [(0, 0, 0), (255, 0, 0)]
    overlay = render_overlay(image, mask, colors)
    assert overlay.shape == image.shape
    assert overlay.dtype == np.uint8
    assert int(overlay[0, 0, 0]) in (127, 128)


def test_overlay_skips_background_index():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.int32)
    overlay = render_overlay(image, mask, [(255, 0, 0), (0, 0, 0)], skip_index=0)
    assert int(overlay.max()) == 0


def test_palette_covers_v2_classes_and_is_distinguishable():
    assert len(PALETTE_BGR) >= 18
    assert len(set(PALETTE_BGR)) == len(PALETTE_BGR)
    colors = np.array(PALETTE_BGR, dtype=np.uint8).reshape(1, -1, 3)
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(float)
    from itertools import combinations

    min_distance = min(
        np.linalg.norm(lab[i] - lab[j]) for i, j in combinations(range(len(lab)), 2)
    )
    assert min_distance >= 25, min_distance
