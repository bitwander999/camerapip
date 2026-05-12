import numpy as np
from utils import (
    black_level_correction,
    lens_shading_correction,
    bad_pixel_correction,
    demosaic,
    white_balance_gray_world,
    white_balance_perfect_reflector,
    color_correction,
    gamma_correction,
    denoise,
    sharpen,
)
from utils.raw_reader import read_raw
from utils.config import PipeConfig


def fullpipe(config: PipeConfig) -> np.ndarray:
    raw_source = config.raw_source
    if not raw_source:
        raise ValueError("PipeConfig.raw_source must be provided")

    if config.verbose:
        print(f"[Load] RAW file: {raw_source}")
    raw = read_raw(
        raw_source,
        width=config.raw_width,
        height=config.raw_height,
        bit_depth=config.raw_bit_depth,
        endian=config.raw_endian,
    )

    x = raw.astype(np.float32)
    if config.verbose:
        print(f"[Loaded] shape: {x.shape}, range: [{x.min():.1f}, {x.max():.1f}]")
        print(f"[1/9] Black Level Correction (black_level={config.black_level})")
    x = black_level_correction(x, black_level=config.black_level)

    if config.verbose:
        print(f"[2/9] Lens Shading Correction (strength={config.lens_shading_strength})")
    x = lens_shading_correction(x, strength=config.lens_shading_strength)

    if config.verbose:
        print(f"[3/9] Bad Pixel Correction (threshold={config.bad_pixel_threshold})")
    x = bad_pixel_correction(x, threshold=config.bad_pixel_threshold)

    if config.verbose:
        print(f"[4/9] Demosaic (pattern={config.bayer_pattern}, method={config.demosaic_method})")
    x = demosaic(x, pattern=config.bayer_pattern, method=config.demosaic_method)

    if config.white_balance_method == "gray_world":
        if config.verbose:
            print(f"[5/9] White Balance - Gray World")
        x = white_balance_gray_world(x)
    elif config.white_balance_method == "perfect_reflector":
        if config.verbose:
            print(f"[5/9] White Balance - Perfect Reflector")
        x = white_balance_perfect_reflector(x)
    else:
        raise ValueError(f"Unsupported white_balance_method: {config.white_balance_method}")

    if config.verbose:
        print(f"[6/9] Color Correction (CCM)")
    x = color_correction(x, ccm=config.color_matrix)

    if config.verbose:
        print(f"[7/9] Gamma Correction (gamma={config.gamma})")
    x = gamma_correction(x, gamma=config.gamma)

    if config.verbose:
        print(f"[8/9] Denoise (method={config.denoise_method})")
    x = denoise(x, method=config.denoise_method)

    if config.verbose:
        print(f"[9/9] Sharpen (strength={config.sharpen_strength})")
    x = sharpen(x, strength=config.sharpen_strength)

    x = np.clip(x, 0, 1.0)
    return x


if __name__ == "__main__":
    import tempfile
    import os

    print("CameraPipe ISP Pipeline")
    print("=" * 50)
    print()
    print("Usage:")
    print("  from fullpipe import fullpipe")
    print("  from utils.config import PipeConfig")
    print()
    print("  config = PipeConfig(")
    print("      raw_source='path/to/raw_image.raw',")
    print("      bayer_pattern='BGGR',")
    print("      gamma=2.4,")
    print("      verbose=True,")
    print("  )")
    print("  result = fullpipe(config)")
    print()

    with tempfile.TemporaryDirectory() as tmpdir:
        demo_raw_path = os.path.join(tmpdir, "demo_raw.npy")
        h, w = 128, 128
        demo_raw = np.random.randint(0, 1023, (h, w)).astype(np.float32)
        np.save(demo_raw_path, demo_raw)

        config = PipeConfig(
            raw_source=demo_raw_path,
            bayer_pattern="RGGB",
            demosaic_method="bilinear",
            white_balance_method="gray_world",
            verbose=True,
        )
        result = fullpipe(config)
        print(f"\nOutput shape: {result.shape}, range: [{result.min():.3f}, {result.max():.3f}]")
