"""
Watermark Remover - Remove watermarks from images using computer vision techniques.

Provides multiple strategies:
  1. Inpainting  – Mask the watermark region and fill using surrounding pixels.
  2. Frequency filtering – Suppress repeating watermark patterns in the frequency domain.
  3. Auto-detect – Attempt to locate semi-transparent / light watermarks automatically.
"""

import cv2
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def _save_image(img: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, img)


# ---------------------------------------------------------------------------
# 1. Region-based inpainting
# ---------------------------------------------------------------------------

def remove_watermark_inpaint(
    image_path: str,
    output_path: str,
    region: tuple[int, int, int, int] | None = None,
    mask_path: str | None = None,
    inpaint_radius: int = 7,
    method: str = "telea",
) -> str:
    """Remove a watermark by inpainting a masked region.

    Parameters
    ----------
    image_path : str
        Path to the watermarked image.
    output_path : str
        Where to save the result.
    region : tuple (x, y, w, h), optional
        Rectangle that covers the watermark. Ignored when *mask_path* is given.
    mask_path : str, optional
        Path to a grayscale mask (white = watermark).
    inpaint_radius : int
        Neighbourhood size for the inpainting algorithm.
    method : str
        "telea" (default) or "ns" (Navier-Stokes).

    Returns
    -------
    str  – path to the saved output image.
    """
    img = _load_image(image_path)

    if mask_path:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask: {mask_path}")
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    elif region:
        x, y, w, h = region
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        mask[y : y + h, x : x + w] = 255
    else:
        raise ValueError("Provide either a region (x, y, w, h) or a mask_path.")

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    result = cv2.inpaint(img, mask, inpaint_radius, flag)
    _save_image(result, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 2. Auto-detect semi-transparent / light watermarks
# ---------------------------------------------------------------------------

def _detect_watermark_mask(
    img: np.ndarray,
    light_thresh: int = 200,
    min_area: int = 500,
    dilate_iter: int = 5,
) -> np.ndarray:
    """Heuristic: find bright, low-saturation regions that likely form a watermark."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Low saturation + high value → whitish / semi-transparent overlay
    low_sat = hsv[:, :, 1] < 50
    high_val = hsv[:, :, 2] > light_thresh

    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[low_sat & high_val] = 255

    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=dilate_iter)

    # Remove tiny blobs
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filtered, [cnt], -1, 255, cv2.FILLED)

    return filtered


def remove_watermark_auto(
    image_path: str,
    output_path: str,
    light_thresh: int = 200,
    min_area: int = 500,
    dilate_iter: int = 5,
    inpaint_radius: int = 7,
) -> str:
    """Try to auto-detect a light/semi-transparent watermark and remove it.

    Works best on images where the watermark is noticeably brighter or more
    washed-out than the surrounding content.

    Returns
    -------
    str  – path to the saved output image.
    """
    img = _load_image(image_path)
    mask = _detect_watermark_mask(img, light_thresh, min_area, dilate_iter)

    if cv2.countNonZero(mask) == 0:
        print("[warn] No watermark regions detected – saving copy unchanged.")
        _save_image(img, output_path)
        return output_path

    result = cv2.inpaint(img, mask, inpaint_radius, cv2.INPAINT_TELEA)
    _save_image(result, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 3. Frequency-domain filtering (for repeating / tiled watermarks)
# ---------------------------------------------------------------------------

def remove_watermark_frequency(
    image_path: str,
    output_path: str,
    notch_radius: int = 10,
    peak_threshold: float = 0.8,
) -> str:
    """Suppress periodic watermark patterns via notch filtering in the DFT.

    Best suited for repeating / tiled watermark patterns that create visible
    peaks in the frequency spectrum.

    Returns
    -------
    str  – path to the saved output image.
    """
    img = _load_image(image_path)
    channels = cv2.split(img)
    result_channels = []

    for ch in channels:
        rows, cols = ch.shape
        # Optimal DFT size
        m = cv2.getOptimalDFTSize(rows)
        n = cv2.getOptimalDFTSize(cols)
        padded = np.zeros((m, n), dtype=np.float32)
        padded[:rows, :cols] = ch

        dft = cv2.dft(padded.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
        log_mag = np.log1p(magnitude)
        norm_mag = log_mag / log_mag.max()

        # Mask out DC component so we don't suppress it
        cy, cx = m // 2, n // 2
        dc_mask = np.ones_like(norm_mag, dtype=bool)
        cv2.circle(
            dc_mask.view(np.uint8), (cx, cy), notch_radius * 3, 0, cv2.FILLED
        )

        # Find suspicious peaks
        peaks = (norm_mag > peak_threshold) & dc_mask
        coords = np.argwhere(peaks)

        # Build notch filter
        notch = np.ones((m, n, 2), dtype=np.float32)
        for py, px in coords:
            cv2.circle(notch[:, :, 0], (px, py), notch_radius, 0, cv2.FILLED)
            cv2.circle(notch[:, :, 1], (px, py), notch_radius, 0, cv2.FILLED)

        filtered_shift = dft_shift * notch
        filtered = np.fft.ifftshift(filtered_shift)
        restored = cv2.idft(filtered, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        restored = np.clip(restored[:rows, :cols], 0, 255).astype(np.uint8)
        result_channels.append(restored)

    result = cv2.merge(result_channels)
    _save_image(result, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 4. Color-range based removal (e.g. single-colour watermarks)
# ---------------------------------------------------------------------------

def remove_watermark_color(
    image_path: str,
    output_path: str,
    lower_color: tuple[int, int, int] = (0, 0, 200),
    upper_color: tuple[int, int, int] = (180, 50, 255),
    dilate_iter: int = 3,
    inpaint_radius: int = 7,
) -> str:
    """Remove a watermark by targeting a specific HSV colour range.

    Default range targets near-white overlays. Adjust *lower_color* and
    *upper_color* (HSV) to match your watermark colour.

    Returns
    -------
    str  – path to the saved output image.
    """
    img = _load_image(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, np.array(lower_color), np.array(upper_color))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=dilate_iter)

    if cv2.countNonZero(mask) == 0:
        print("[warn] No pixels matched the colour range – saving copy unchanged.")
        _save_image(img, output_path)
        return output_path

    result = cv2.inpaint(img, mask, inpaint_radius, cv2.INPAINT_TELEA)
    _save_image(result, output_path)
    return output_path
