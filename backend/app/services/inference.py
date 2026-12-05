import json
from pathlib import Path

import cv2
import numpy as np

from backend.app.domain import SegmentationResult


def preprocess(image_bgr: np.ndarray, size: int = 512) -> np.ndarray:
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)


def postprocess(logits: np.ndarray, class_names: list[str]) -> np.ndarray:
    if logits.ndim != 4 or logits.shape[1] != len(class_names):
        raise ValueError("logits 形状与 class_names 不一致")
    return np.argmax(logits, axis=1)[0].astype(np.int32)


def softmax_confidence(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    probabilities = exponential / exponential.sum(axis=1, keepdims=True)
    return probabilities.max(axis=1)[0].astype(np.float32)


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def _tile_starts(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def tiled_segment(
    sessions,
    image_bgr: np.ndarray,
    class_names: list[str],
    size: int = 512,
    max_side: int = 1280,
    overlap: float = 0.25,
    batch_size: int = 8,
) -> SegmentationResult:
    sessions = list(sessions)
    height, width = image_bgr.shape[:2]
    if max_side and max(height, width) > max_side:
        scale = max_side / max(height, width)
        image_bgr = cv2.resize(
            image_bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    processed_height, processed_width = image_bgr.shape[:2]
    pad_bottom = max(0, size - processed_height)
    pad_right = max(0, size - processed_width)
    if pad_bottom or pad_right:
        image_bgr = cv2.copyMakeBorder(
            image_bgr, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101
        )
    height, width = image_bgr.shape[:2]

    stride = max(1, int(round(size * (1 - overlap))))
    coords = [
        (top, left)
        for top in _tile_starts(height, size, stride)
        for left in _tile_starts(width, size, stride)
    ]
    sums = np.zeros((height, width, len(class_names)), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    for session in sessions:
        for start in range(0, len(coords), batch_size):
            chunk = coords[start : start + batch_size]
            batch = np.stack(
                [preprocess(image_bgr[top : top + size, left : left + size], size)[0]
                 for top, left in chunk]
            )
            logits = session.run(None, {"input": batch})[0]
            probabilities = _softmax_batch(logits)
            for index, (top, left) in enumerate(chunk):
                sums[top : top + size, left : left + size] += np.transpose(
                    probabilities[index], (1, 2, 0)
                )
                counts[top : top + size, left : left + size] += 1.0
    sums /= counts[..., None]
    averaged = sums[:processed_height, :processed_width]
    mask = averaged.argmax(axis=2).astype(np.int32)
    confidence = averaged.max(axis=2).astype(np.float32)
    return SegmentationResult(
        mask=mask, class_names=list(class_names), confidence=confidence
    )


class Segmenter:
    def __init__(
        self,
        session,
        class_names: list[str],
        size: int = 512,
        max_side: int | None = None,
        overlap: float = 0.25,
        batch_size: int = 8,
    ):
        self.session = session
        self.class_names = list(class_names)
        self.size = size
        self.max_side = max_side
        self.overlap = overlap
        self.batch_size = batch_size

    @classmethod
    def from_path(
        cls,
        model_path,
        class_names_path,
        size: int = 512,
        max_side: int | None = None,
        overlap: float = 0.25,
        batch_size: int = 8,
    ) -> "Segmenter":
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        return cls(session, class_names, size, max_side, overlap, batch_size)

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        if self.max_side:
            return tiled_segment(
                [self.session],
                image_bgr,
                self.class_names,
                self.size,
                self.max_side,
                self.overlap,
                self.batch_size,
            )
        tensor = preprocess(image_bgr, self.size)
        logits = self.session.run(None, {"input": tensor})[0]
        mask = postprocess(logits, self.class_names)
        confidence = softmax_confidence(logits)
        return SegmentationResult(
            mask=mask, class_names=self.class_names, confidence=confidence
        )


class EnsembleSegmenter:
    def __init__(
        self,
        sessions,
        class_names: list[str],
        size: int = 512,
        max_side: int | None = None,
        overlap: float = 0.25,
        batch_size: int = 8,
    ):
        self.sessions = list(sessions)
        self.class_names = list(class_names)
        self.size = size
        self.max_side = max_side
        self.overlap = overlap
        self.batch_size = batch_size

    @classmethod
    def from_paths(
        cls,
        model_paths,
        class_names_path,
        size: int = 512,
        max_side: int | None = None,
        overlap: float = 0.25,
        batch_size: int = 8,
    ) -> "EnsembleSegmenter":
        import onnxruntime as ort

        sessions = [
            ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for path in model_paths
        ]
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        return cls(sessions, class_names, size, max_side, overlap, batch_size)

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        if self.max_side:
            return tiled_segment(
                self.sessions,
                image_bgr,
                self.class_names,
                self.size,
                self.max_side,
                self.overlap,
                self.batch_size,
            )
        tensor = preprocess(image_bgr, self.size)
        probabilities = []
        for session in self.sessions:
            logits = session.run(None, {"input": tensor})[0]
            shifted = logits - logits.max(axis=1, keepdims=True)
            exponential = np.exp(shifted)
            probabilities.append(exponential / exponential.sum(axis=1, keepdims=True))
        merged = np.mean(np.stack(probabilities, axis=0), axis=0)
        mask = merged.argmax(axis=1)[0].astype(np.int32)
        confidence = merged.max(axis=1)[0].astype(np.float32)
        return SegmentationResult(
            mask=mask, class_names=self.class_names, confidence=confidence
        )
