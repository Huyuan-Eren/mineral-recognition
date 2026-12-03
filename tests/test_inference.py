import numpy as np
import pytest

from backend.app.services.inference import (
    Segmenter,
    postprocess,
    preprocess,
    softmax_confidence,
)


def test_preprocess_shape_and_normalization():
    image = np.zeros((50, 40, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    tensor = preprocess(image, size=64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor[0, 0].mean() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_postprocess_takes_argmax():
    logits = np.zeros((1, 2, 2, 2), dtype=np.float32)
    logits[0, 1, :, :] = 1.0
    mask = postprocess(logits, ["a", "b"])
    assert mask.dtype == np.int32
    assert mask.tolist() == [[1, 1], [1, 1]]


def test_softmax_confidence_is_high_for_clear_logits():
    logits = np.zeros((1, 3, 2, 2), dtype=np.float32)
    logits[0, 2, :, :] = 5.0
    confidence = softmax_confidence(logits)
    assert confidence.shape == (2, 2)
    assert float(confidence.min()) > 0.9


def test_softmax_confidence_is_uniform_for_ties():
    logits = np.zeros((1, 2, 2, 2), dtype=np.float32)
    confidence = softmax_confidence(logits)
    assert np.allclose(confidence, 0.5)


class StubSession:
    def run(self, _outputs, feeds):
        batch = feeds["input"]
        return [np.zeros((1, 2, batch.shape[2], batch.shape[3]), dtype=np.float32)]


def test_segmenter_returns_mask_with_shape():
    segmenter = Segmenter(StubSession(), ["quartz", "feldspar"], size=128)
    result = segmenter.segment(np.zeros((100, 80, 3), dtype=np.uint8))
    assert result.mask.shape == (128, 128)
    assert result.class_names == ["quartz", "feldspar"]
    assert result.confidence is not None
    assert result.confidence.shape == (128, 128)
