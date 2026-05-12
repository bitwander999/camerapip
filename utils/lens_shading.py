import numpy as np


def _generate_gain_map(height: int, width: int, strength: float = 0.5) -> np.ndarray:
    cy, cx = height / 2.0, width / 2.0
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    dist = np.sqrt(((y - cy) / cy) ** 2 + ((x - cx) / cx) ** 2)
    gain = 1.0 + strength * dist ** 2
    return gain


def lens_shading_correction(
    image: np.ndarray, strength: float = 0.5
) -> np.ndarray:
    if image.ndim == 2:
        h, w = image.shape
        gain = _generate_gain_map(h, w, strength)
        corrected = image * gain
    elif image.ndim == 3:
        h, w, c = image.shape
        gain = _generate_gain_map(h, w, strength)
        corrected = image * gain[:, :, np.newaxis]
    else:
        raise ValueError(f"Unsupported image dimensions: {image.ndim}")
    return corrected
