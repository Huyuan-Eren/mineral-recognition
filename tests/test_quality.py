import numpy as np

from backend.app.services.quality import check_quality


def test_sharp_image_passes():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    report = check_quality(image)
    assert report.ok is True
    assert report.warnings == []


def test_uniform_image_reports_blur():
    image = np.full((300, 300, 3), 128, dtype=np.uint8)
    report = check_quality(image)
    assert report.ok is False
    assert any("模糊" in warning for warning in report.warnings)


def test_small_image_reports_size():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    report = check_quality(image)
    assert any("过小" in warning for warning in report.warnings)


def test_overexposed_image_reports_brightness():
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    report = check_quality(image)
    assert any("过曝" in warning for warning in report.warnings)
