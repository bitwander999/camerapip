import numpy as np


def white_balance_gray_world(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    mean_r = np.mean(rgb[:, :, 0])
    mean_g = np.mean(rgb[:, :, 1])
    mean_b = np.mean(rgb[:, :, 2])
    avg_gray = (mean_r + mean_g + mean_b) / 3.0
    gain_r = avg_gray / max(mean_r, 1e-6)
    gain_g = avg_gray / max(mean_g, 1e-6)
    gain_b = avg_gray / max(mean_b, 1e-6)
    balanced = rgb.copy()
    balanced[:, :, 0] *= gain_r
    balanced[:, :, 1] *= gain_g
    balanced[:, :, 2] *= gain_b
    return np.clip(balanced, 0, None)


def white_balance_perfect_reflector(
    rgb: np.ndarray, percentile: float = 99.0
) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    balanced = np.zeros_like(rgb)
    for c in range(3):
        max_val = np.percentile(rgb[:, :, c], percentile)
        if max_val > 0:
            balanced[:, :, c] = rgb[:, :, c] / max_val
        else:
            balanced[:, :, c] = rgb[:, :, c]
    balanced = np.clip(balanced, 0, None)
    return balanced
