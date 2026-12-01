import numpy as np
import pytest

from backend.app.services.abundance import compute_abundance


def test_abundance_ratios_sum_to_one():
    mask = np.array([[0, 1], [1, 1]], dtype=np.int32)
    result = compute_abundance(mask, ["quartz", "feldspar"])
    assert result["quartz"] == pytest.approx(0.25)
    assert result["feldspar"] == pytest.approx(0.75)


def test_empty_mask_returns_zero_ratios():
    result = compute_abundance(np.zeros((0, 0), dtype=np.int32), ["a", "b"])
    assert result == {"a": 0.0, "b": 0.0}


def test_label_out_of_range_raises():
    with pytest.raises(ValueError):
        compute_abundance(np.array([[2]], dtype=np.int32), ["a", "b"])
