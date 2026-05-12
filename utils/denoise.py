import numpy as np
import cv2


def denoise(
    rgb: np.ndarray,
    method: str = "bilateral",
    h: float = 10.0,
    sigma_color: float = 30.0,
    sigma_space: float = 10.0,
) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    if method == "bilateral":
        if rgb.max() <= 1.0:
            rgb_uint8 = (rgb * 255).astype(np.uint8)
            denoised = cv2.bilateralFilter(rgb_uint8, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
            denoised = denoised.astype(np.float32) / 255.0
        else:
            denoised = cv2.bilateralFilter(rgb, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    elif method == "nlm":
        if rgb.max() <= 1.0:
            rgb_uint8 = (rgb * 255).astype(np.uint8)
            denoised = cv2.fastNlMeansDenoisingColored(rgb_uint8, None, h, h, 7, 21)
            denoised = denoised.astype(np.float32) / 255.0
        else:
            denoised = cv2.fastNlMeansDenoisingColored(
                rgb.astype(np.uint8), None, h, h, 7, 21
            )
    elif method == "gaussian":
        denoised = cv2.GaussianBlur(rgb, (3, 3), sigmaX=h * 0.1)
    else:
        raise ValueError(f"Unsupported denoise method: {method}")
    return denoised.astype(np.float32)
