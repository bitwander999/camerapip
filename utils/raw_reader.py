import os
import numpy as np
import cv2


def read_raw(file_path: str, width: int = 0, height: int = 0,
             bit_depth: int = 10, endian: str = "little") -> np.ndarray:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".npy":
        data = np.load(file_path)
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array from .npy, got shape {data.shape}")
        return data.astype(np.float32)

    if ext in (".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"):
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
        if img is None:
            raise IOError(f"Failed to read image: {file_path}")
        return img.astype(np.float32)

    if ext in (".raw", ".bin",):
        if width <= 0 or height <= 0:
            raise ValueError(
                f"raw_width and raw_height must be > 0 for .raw/.bin files "
                f"(got width={width}, height={height})"
            )
        dtype = np.uint16 if bit_depth > 8 else np.uint8
        raw_bytes = np.fromfile(file_path, dtype=dtype)
        expected = width * height
        if len(raw_bytes) < expected:
            raise ValueError(
                f"File too small: got {len(raw_bytes)} values, "
                f"expected {expected} (width={width}, height={height})"
            )
        raw_bytes = raw_bytes[:expected]
        data = raw_bytes.reshape(height, width).astype(np.float32)
        if endian == "big":
            data.byteswap(inplace=True)
        return data

    raise ValueError(f"Unsupported file extension: {ext}")
