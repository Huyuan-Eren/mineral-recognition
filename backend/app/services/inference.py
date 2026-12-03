import json
from pathlib import Path

import cv2
import numpy as np

from backend.app.domain import SegmentationResult

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_bgr: np.ndarray, size: int = 512) -> np.ndarray:
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1))[None].astype(np.float32)


def postprocess(logits: np.ndarray, class_names: list[str]) -> np.ndarray:
    if logits.ndim != 4 or logits.shape[1] != len(class_names):
        raise ValueError("logits 形状与 class_names 不一致")
    return np.argmax(logits, axis=1)[0].astype(np.int32)


def softmax_confidence(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    probabilities = exponential / exponential.sum(axis=1, keepdims=True)
    return probabilities.max(axis=1)[0].astype(np.float32)


class Segmenter:
    def __init__(self, session, class_names: list[str], size: int = 512):
        self.session = session
        self.class_names = list(class_names)
        self.size = size

    @classmethod
    def from_path(cls, model_path, class_names_path, size: int = 512) -> "Segmenter":
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        return cls(session, class_names, size)

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        tensor = preprocess(image_bgr, self.size)
        logits = self.session.run(None, {"input": tensor})[0]
        mask = postprocess(logits, self.class_names)
        confidence = softmax_confidence(logits)
        return SegmentationResult(
            mask=mask, class_names=self.class_names, confidence=confidence
        )


class EnsembleSegmenter:
    def __init__(self, sessions, class_names: list[str], size: int = 512):
        self.sessions = list(sessions)
        self.class_names = list(class_names)
        self.size = size

    @classmethod
    def from_paths(cls, model_paths, class_names_path, size: int = 512) -> "EnsembleSegmenter":
        import onnxruntime as ort

        sessions = [
            ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for path in model_paths
        ]
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        return cls(sessions, class_names, size)

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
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
