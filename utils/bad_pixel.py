import numpy as np
from scipy.ndimage import median_filter


def bad_pixel_correction(
    raw: np.ndarray, threshold: float = 30.0, kernel_size: int = 3
) -> np.ndarray:
    median = median_filter(raw, size=kernel_size)
    diff = np.abs(raw.astype(np.float32) - median)
    mask = diff > threshold
    corrected = np.where(mask, median, raw)
    return corrected
