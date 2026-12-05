import numpy as np
import pytest

from backend.app.services.inference import (
    EnsembleSegmenter,
    Segmenter,
    postprocess,
    preprocess,
    softmax_confidence,
    tiled_segment,
)


def test_preprocess_shape_and_scaling():
    image = np.zeros((50, 40, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    tensor = preprocess(image, size=64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor[0, 0].mean() == pytest.approx(1.0, abs=1e-4)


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


class FixedSession:
    def __init__(self, class_index):
        self.class_index = class_index

    def run(self, _outputs, feeds):
        batch = feeds["input"]
        logits = np.zeros((1, 2, batch.shape[2], batch.shape[3]), dtype=np.float32)
        logits[0, self.class_index] = 3.0
        return [logits]


def test_ensemble_segmenter_averages_agreeing_models():
    segmenter = EnsembleSegmenter(
        [FixedSession(1), FixedSession(1)], ["a", "b"], size=64
    )
    result = segmenter.segment(np.zeros((40, 40, 3), dtype=np.uint8))
    assert result.mask.tolist() == np.ones((64, 64), dtype=np.int32).tolist()
    assert float(result.confidence.min()) > 0.9


def test_ensemble_segmenter_reports_low_confidence_on_disagreement():
    segmenter = EnsembleSegmenter(
        [FixedSession(0), FixedSession(1)], ["a", "b"], size=64
    )
    result = segmenter.segment(np.zeros((40, 40, 3), dtype=np.uint8))
    assert result.confidence.mean() == pytest.approx(0.5, abs=0.01)


class BatchFixedSession:
    def __init__(self, class_index):
        self.class_index = class_index

    def run(self, _outputs, feeds):
        batch = feeds["input"]
        logits = np.zeros(
            (batch.shape[0], 2, batch.shape[2], batch.shape[3]), dtype=np.float32
        )
        logits[:, self.class_index] = 3.0
        return [logits]


def test_tiled_segment_downscales_long_side_and_covers_image():
    segmenter = Segmenter(BatchFixedSession(1), ["a", "b"], size=64, max_side=200)
    result = segmenter.segment(np.zeros((300, 400, 3), dtype=np.uint8))
    assert result.mask.shape == (150, 200)
    assert np.all(result.mask == 1)
    assert float(result.confidence.min()) > 0.9


def test_tiled_segment_handles_images_smaller_than_tile():
    segmenter = Segmenter(BatchFixedSession(1), ["a", "b"], size=64, max_side=128)
    result = segmenter.segment(np.zeros((40, 30, 3), dtype=np.uint8))
    assert result.mask.shape == (40, 30)
    assert np.all(result.mask == 1)


def test_tiled_segment_averages_ensemble_probabilities():
    result = tiled_segment(
        [BatchFixedSession(0), BatchFixedSession(1)],
        np.zeros((80, 80, 3), dtype=np.uint8),
        ["a", "b"],
        size=64,
        max_side=0,
    )
    assert float(result.confidence.mean()) == pytest.approx(0.5, abs=0.01)
