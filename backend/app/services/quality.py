import cv2
import numpy as np

from backend.app.domain import QualityReport

QUALITY_MAX_SIDE = 1024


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
    longest = max(height, width)
    if longest > QUALITY_MAX_SIDE:
        scale = QUALITY_MAX_SIDE / longest
        gray_for_blur = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_for_blur = gray
    if cv2.Laplacian(gray_for_blur, cv2.CV_64F).var() < blur_threshold:
        warnings.append("图像模糊：请重新对焦")

    if float((gray <= dark_level).mean()) > extreme_ratio:
        warnings.append("大面积欠曝：请调整照明")
    if float((gray >= bright_level).mean()) > extreme_ratio:
        warnings.append("大面积过曝：请降低照明")
    return QualityReport(ok=not warnings, warnings=warnings)
