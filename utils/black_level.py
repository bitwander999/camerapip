import numpy as np


def black_level_correction(raw: np.ndarray, black_level: int = 64) -> np.ndarray:
    raw = raw.astype(np.float32)
    corrected = np.maximum(raw - black_level, 0)
    return corrected
