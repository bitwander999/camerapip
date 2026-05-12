import numpy as np


_DEFAULT_CCM = np.array([
    [1.8, -0.6, -0.2],
    [-0.3, 1.6, -0.3],
    [-0.1, -0.5, 1.6]
], dtype=np.float32)


def color_correction(
    rgb: np.ndarray, ccm: np.ndarray = None
) -> np.ndarray:
    if ccm is None:
        ccm = _DEFAULT_CCM
    rgb = rgb.astype(np.float32)
    h, w, c = rgb.shape
    pixels = rgb.reshape(-1, 3)
    corrected = pixels @ ccm.T
    corrected = corrected.reshape(h, w, 3)
    return np.clip(corrected, 0, None)
