import numpy as np
import cv2


def sharpen(
    rgb: np.ndarray,
    strength: float = 1.0,
    kernel_size: int = 3,
    sigma: float = 1.0,
) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(rgb, (kernel_size, kernel_size), sigma)
    sharpened = rgb + strength * (rgb - blurred)
    return np.clip(sharpened, 0, None)
