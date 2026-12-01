import cv2
import numpy as np

from backend.app.domain import QualityReport


def check_quality(
    image_bgr: np.ndarray,
    min_side: int = 256,
    blur_threshold: float = 60.0,
    dark_level: int = 5,
    bright_level: int = 250,
    extreme_ratio: float = 0.9,
) -> QualityReport:
    warnings: list[str] = []
    height, width = image_bgr.shape[:2]
    if min(height, width) < min_side:
        warnings.append(f"图像过小：{width}x{height}，建议至少 {min_side}px")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_threshold:
        warnings.append("图像模糊：请重新对焦")

    if float((gray <= dark_level).mean()) > extreme_ratio:
        warnings.append("大面积欠曝：请调整照明")
    if float((gray >= bright_level).mean()) > extreme_ratio:
        warnings.append("大面积过曝：请降低照明")
    return QualityReport(ok=not warnings, warnings=warnings)
