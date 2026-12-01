import cv2
import numpy as np


def align_images(
    ppl_bgr: np.ndarray, xpl_bgr: np.ndarray, max_features: int = 5000
) -> tuple[np.ndarray, np.ndarray] | None:
    orb = cv2.ORB_create(max_features)
    gray_ppl = cv2.cvtColor(ppl_bgr, cv2.COLOR_BGR2GRAY)
    gray_xpl = cv2.cvtColor(xpl_bgr, cv2.COLOR_BGR2GRAY)
    keypoints_ppl, descriptors_ppl = orb.detectAndCompute(gray_ppl, None)
    keypoints_xpl, descriptors_xpl = orb.detectAndCompute(gray_xpl, None)
    if descriptors_ppl is None or descriptors_xpl is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(descriptors_ppl, descriptors_xpl)
    if len(matches) < 10:
        return None
    matches = sorted(matches, key=lambda item: item.distance)[:200]

    points_ppl = np.float32([keypoints_ppl[m.queryIdx].pt for m in matches])
    points_xpl = np.float32([keypoints_xpl[m.trainIdx].pt for m in matches])
    homography, _ = cv2.findHomography(points_xpl, points_ppl, cv2.RANSAC, 5.0)
    if homography is None:
        return None

    aligned = cv2.warpPerspective(
        xpl_bgr,
        homography,
        (ppl_bgr.shape[1], ppl_bgr.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, homography
