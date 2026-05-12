import numpy as np


def gamma_correction(
    rgb: np.ndarray, gamma: float = 2.2, scale: float = 1.0
) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    max_val = rgb.max()
    if max_val > 0:
        rgb_norm = rgb / max_val
    else:
        rgb_norm = rgb
    corrected = np.power(np.clip(rgb_norm, 0, 1), 1.0 / gamma)
    corrected = corrected * scale
    return corrected
