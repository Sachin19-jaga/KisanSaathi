"""Image preprocessing for scanned Tamil pages.

Pipeline (each step is optional): auto-scale -> illumination normalisation -> light denoise
-> deskew -> (optional) adaptive binarisation. Tamil glyphs have thin loops, so we keep a
grey-level image as the default candidate and only binarise when it scores better.
"""
import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _otsu_inv(gray: np.ndarray) -> np.ndarray:
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def median_char_height(gray: np.ndarray) -> float:
    """Median height of connected components that look like glyphs (robust to speckle noise)."""
    h, w = gray.shape
    scale = 1.0
    if w > 2000:  # speed: estimate on a downscaled copy
        scale = 2000 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(gray, 3)  # measurement copy only: removes salt-and-pepper specks
    b = _otsu_inv(gray)
    n, _, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = (hs >= 5) & (hs <= 120) & (ws >= 2) & (ws <= 150) & (area >= 10)
    if keep.sum() < 20:
        return 0.0
    return float(np.median(hs[keep])) / scale


def auto_scale(gray: np.ndarray, target_h: float = 26.0, max_up: float = 3.0) -> tuple[np.ndarray, float]:
    """Upscale low-resolution scans so glyphs are ~target_h px tall (Tesseract works best at 25-40 px)."""
    ch = median_char_height(gray)
    if ch <= 0:
        return gray, 1.0
    s = float(np.clip(target_h / ch, 1.0, max_up))
    if s < 1.15:
        return gray, 1.0
    out = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return out, s


def illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the page background: removes shadows, yellowing, uneven light."""
    h, w = gray.shape
    f = 4
    small = cv2.resize(gray, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((5, 5), np.uint8))
    k = max(15, (min(small.shape) // 12) | 1)
    k = k if k % 2 else k + 1
    bg = cv2.medianBlur(small, k)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)


def denoise(gray: np.ndarray, strong: bool = False) -> np.ndarray:
    if strong:
        return cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=5, searchWindowSize=15)
    return cv2.medianBlur(gray, 3)


def estimate_skew(gray: np.ndarray, max_angle: float = 6.0) -> float:
    """Projection-profile estimate of the rotation (degrees, cv2 convention) that straightens the page.
    Apply it with rotate(gray, estimate_skew(gray))."""
    h, w = gray.shape
    s = 900 / max(h, w) if max(h, w) > 900 else 1.0
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    b = _otsu_inv(small)
    hh, ww = b.shape
    center = (ww / 2, hh / 2)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        r = cv2.warpAffine(b, m, (ww, hh), flags=cv2.INTER_NEAREST)
        return float(np.var(r.sum(axis=1)))

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.01, 0.2)
    return float(max(fine, key=score))


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.15:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def sauvola_binarize(gray: np.ndarray, char_h: float | None = None) -> np.ndarray:
    ch = char_h or median_char_height(gray) or 26.0
    window = int(max(25, min(ch * 2.5, 101))) | 1
    t = threshold_sauvola(gray, window_size=window, k=0.2)
    return ((gray > t) * 255).astype(np.uint8)


def make_base(gray: np.ndarray, *, autoscale: bool = True, preprocess: bool = True, deskew: bool = True,
              strong_denoise: bool = False) -> tuple[np.ndarray, dict]:
    """Common base image used by every OCR candidate (and by table detection)."""
    info = {"scale": 1.0, "skew": 0.0}
    if autoscale:
        gray, info["scale"] = auto_scale(gray)
    if not preprocess:
        return gray, info
    gray = illumination_normalize(gray)
    gray = denoise(gray, strong=strong_denoise)
    if deskew:
        info["skew"] = estimate_skew(gray)
        gray = rotate(gray, info["skew"])
    return gray, info


def apply_profile(base: np.ndarray, profile: str) -> np.ndarray:
    if profile == "gray":
        return base
    if profile == "sauvola":
        return sauvola_binarize(base)
    if profile == "noisy":
        return sauvola_binarize(denoise(base, strong=True))
    raise ValueError(f"Unknown OCR profile: {profile}")
