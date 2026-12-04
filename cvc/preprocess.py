"""Classical OpenCV page clean-up: measure noise, denoise if noisy, upscale, deskew, Otsu binarisation."""
import cv2
import numpy as np


def estimate_noise(gray: np.ndarray) -> float:
    """Immerkaer fast noise estimate on the page as scanned (before any resizing)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    h, w = gray.shape
    s = np.abs(cv2.filter2D(gray.astype(np.float32), -1, k)).sum()
    return float(s * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    ink = cv2.resize(ink, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = ink.shape
    best, best_s = 0.0, -1.0
    for ang in np.arange(-max_angle, max_angle + 1e-6, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(ang), 1.0)
        prof = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1).astype(np.float64)
        sc = float(np.var(np.diff(prof)))
        if sc > best_s:
            best, best_s = float(ang), sc
    return best


def preprocess(gray: np.ndarray):
    """Return (clean binary page, log). Steps: non-local-means denoise, 1.6x upscale, deskew, Otsu binarisation.

    Denoising is always applied: the edge-based noise estimate above cannot tell noise from text strokes on short
    pages (it rated a clean page noisier than a mildly noisy one), so it is not used as a gate.
    """
    log = {"denoised": True}
    gray = cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=5, searchWindowSize=15)
    gray = cv2.resize(gray, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    ang = estimate_skew(gray)
    if abs(ang) >= 0.3:
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    log["deskew_deg"] = ang
    out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    return out, log
