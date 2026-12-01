import numpy as np

from backend.app.services.overlay import render_overlay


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
