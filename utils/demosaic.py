import numpy as np
from scipy.signal import convolve2d

_BAYER_PATTERNS = {
    "RGGB": ((0, 0), (0, 1), (1, 0), (1, 1)),
    "BGGR": ((1, 1), (1, 0), (0, 1), (0, 0)),
    "GBRG": ((0, 1), (0, 0), (1, 1), (1, 0)),
    "GRBG": ((1, 0), (1, 1), (0, 0), (0, 1)),
}


def demosaic(raw: np.ndarray, pattern: str = "RGGB", method: str = "bilinear") -> np.ndarray:
    if pattern.upper() not in _BAYER_PATTERNS:
        raise ValueError(
            f"Unsupported Bayer pattern: {pattern}. "
            f"Supported: {list(_BAYER_PATTERNS.keys())}"
        )
    if method == "bilinear":
        return _demosaic_bilinear(raw, pattern.upper())
    elif method == "malvar":
        return _demosaic_malvar(raw, pattern.upper())
    else:
        raise ValueError(f"Unsupported demosaic method: {method}")


def _get_channel_masks(h: int, w: int, pattern: str):
    even_row = np.arange(h)[:, np.newaxis] % 2 == 0
    even_col = np.arange(w)[np.newaxis, :] % 2 == 0
    if pattern == "RGGB":
        r_mask = even_row & even_col
        gr_mask = even_row & ~even_col
        gb_mask = ~even_row & even_col
        b_mask = ~even_row & ~even_col
    elif pattern == "BGGR":
        b_mask = even_row & even_col
        gb_mask = even_row & ~even_col
        gr_mask = ~even_row & even_col
        r_mask = ~even_row & ~even_col
    elif pattern == "GBRG":
        gb_mask = even_row & even_col
        gr_mask = even_row & ~even_col
        b_mask = ~even_row & even_col
        r_mask = ~even_row & ~even_col
    elif pattern == "GRBG":
        gr_mask = even_row & even_col
        gb_mask = even_row & ~even_col
        r_mask = ~even_row & even_col
        b_mask = ~even_row & ~even_col
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")
    return r_mask, gr_mask, gb_mask, b_mask


def _demosaic_bilinear(raw: np.ndarray, pattern: str) -> np.ndarray:
    h, w = raw.shape
    raw_f = raw.astype(np.float32)
    r_mask, gr_mask, gb_mask, b_mask = _get_channel_masks(h, w, pattern)

    full_R = raw_f * r_mask
    full_G = raw_f * (gr_mask | gb_mask)
    full_B = raw_f * b_mask

    kernel_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 4.0

    full_R = convolve2d(full_R, kernel_g, mode="same", boundary="symm")
    full_G = convolve2d(full_G, kernel_g, mode="same", boundary="symm")
    full_B = convolve2d(full_B, kernel_g, mode="same", boundary="symm")

    full_R[r_mask] = raw_f[r_mask]
    full_G[gr_mask | gb_mask] = raw_f[gr_mask | gb_mask]
    full_B[b_mask] = raw_f[b_mask]

    rgb = np.stack([full_R, full_G, full_B], axis=-1)
    return np.clip(rgb, 0, None)


def _demosaic_malvar(raw: np.ndarray, pattern: str) -> np.ndarray:
    h, w = raw.shape
    raw_f = raw.astype(np.float32)
    r_mask, gr_mask, gb_mask, b_mask = _get_channel_masks(h, w, pattern)

    full_R = np.zeros_like(raw_f)
    full_G = np.zeros_like(raw_f)
    full_B = np.zeros_like(raw_f)

    full_R[r_mask] = raw_f[r_mask]
    full_G[gr_mask] = raw_f[gr_mask]
    full_G[gb_mask] = raw_f[gb_mask]
    full_B[b_mask] = raw_f[b_mask]

    kernel_g_at_rb = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
    kernel_h = np.array([[0, 0, 0], [1, 0, 1], [0, 0, 0]], dtype=np.float32) / 2.0
    kernel_45 = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.float32) / 4.0

    delta_g_at_r = raw_f - full_R
    delta_g_at_b = raw_f - full_B

    full_R_interp = convolve2d(full_R, kernel_g_at_rb, mode="same", boundary="symm")
    full_B_interp = convolve2d(full_B, kernel_g_at_rb, mode="same", boundary="symm")

    full_G_est = np.where(r_mask, full_R_interp + convolve2d(delta_g_at_r, kernel_h, mode="same", boundary="symm"), full_G)
    full_G_est = np.where(b_mask, full_B_interp + convolve2d(delta_g_at_b, kernel_h, mode="same", boundary="symm"), full_G_est)

    full_R_est = np.where(gr_mask | gb_mask, full_G_est + convolve2d(delta_g_at_r, kernel_h, mode="same", boundary="symm"), full_R)
    full_B_est = np.where(gr_mask | gb_mask, full_G_est + convolve2d(delta_g_at_b, kernel_h, mode="same", boundary="symm"), full_B)

    full_R_est = np.where(b_mask, full_B_est + convolve2d(raw_f - full_B, kernel_45, mode="same", boundary="symm"), full_R_est)
    full_B_est = np.where(r_mask, full_R_est + convolve2d(raw_f - full_R, kernel_45, mode="same", boundary="symm"), full_B_est)

    rgb = np.stack([full_R_est, full_G_est, full_B_est], axis=-1)
    return np.clip(rgb, 0, None)
