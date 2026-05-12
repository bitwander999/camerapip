from dataclasses import dataclass, field
import numpy as np


@dataclass
class PipeConfig:
    raw_source: str = ""

    bayer_pattern: str = "RGGB"
    demosaic_method: str = "bilinear"
    white_balance_method: str = "gray_world"
    denoise_method: str = "bilateral"
    black_level: int = 64
    lens_shading_strength: float = 0.4
    bad_pixel_threshold: float = 30.0
    color_matrix: np.ndarray = None
    gamma: float = 2.2
    sharpen_strength: float = 0.5
    verbose: bool = True

    raw_width: int = 0
    raw_height: int = 0
    raw_bit_depth: int = 10
    raw_endian: str = "little"

    def __post_init__(self):
        if self.color_matrix is None:
            self.color_matrix = np.array([
                [1.8, -0.6, -0.2],
                [-0.3, 1.6, -0.3],
                [-0.1, -0.5, 1.6]
            ], dtype=np.float32)
