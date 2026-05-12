# CameraPipe

**CameraPipe** is a Python implementation of a camera imaging pipeline (ISP — Image Signal Processing Pipeline), covering 9 core stages from RAW sensor data to the final viewable image.

## Pipeline

```
RAW → Black Level Correction → Lens Shading Correction → Bad Pixel Correction → Demosaic → White Balance → Color Correction → Gamma Correction → Denoise → Sharpen → Output
```

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | Black Level Correction | Subtract sensor dark current offset, ensure non-negative |
| 2 | Lens Shading Correction | Compensate for lens vignetting |
| 3 | Bad Pixel Correction | Median filter detection and replacement of defective pixels |
| 4 | Demosaic | Convert Bayer RAW to RGB, supporting 4 Bayer patterns |
| 5 | White Balance | Gray World / Perfect Reflector methods |
| 6 | Color Correction | 3×3 CCM color space mapping |
| 7 | Gamma Correction | Non-linear luminance mapping |
| 8 | Denoise | Bilateral filter / NLM / Gaussian filter |
| 9 | Sharpen | Unsharp Mask |

## Installation

### Dependencies

- Python >= 3.8
- numpy
- opencv-python
- scipy

```bash
pip install numpy opencv-python scipy
```

## Quick Start

```python
from fullpipe import fullpipe
from utils.config import PipeConfig

config = PipeConfig(
    raw_source="sensor_raw.raw",
    bayer_pattern="RGGB",
    gamma=2.2,
    verbose=True,
)
result = fullpipe(config)

# result is a (H, W, 3) float32 image with pixel values in [0, 1]
```

### Custom Configuration

```python
config = PipeConfig(
    raw_source="sensor_raw.raw",
    bayer_pattern="BGGR",
    demosaic_method="malvar",
    white_balance_method="perfect_reflector",
    denoise_method="nlm",
    black_level=64,
    gamma=2.4,
    sharpen_strength=0.8,
    lens_shading_strength=0.3,
    bad_pixel_threshold=40.0,
    verbose=True,
    raw_width=1920,      # required for .raw/.bin files
    raw_height=1080,
    raw_bit_depth=10,
)
result = fullpipe(config)
```

## PipeConfig Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `raw_source` | `""` | RAW file path (required) |
| `bayer_pattern` | `"RGGB"` | Bayer pattern: `RGGB`, `BGGR`, `GBRG`, `GRBG` |
| `demosaic_method` | `"bilinear"` | Demosaic algorithm: `bilinear`, `malvar` |
| `white_balance_method` | `"gray_world"` | White balance: `gray_world`, `perfect_reflector` |
| `denoise_method` | `"bilateral"` | Denoise: `bilateral`, `nlm`, `gaussian` |
| `black_level` | `64` | Black level offset |
| `lens_shading_strength` | `0.4` | Lens shading correction strength |
| `bad_pixel_threshold` | `30.0` | Bad pixel detection threshold |
| `gamma` | `2.2` | Gamma value |
| `sharpen_strength` | `0.5` | Sharpening strength |
| `verbose` | `True` | Print processing logs |
| `raw_width` | `0` | RAW image width (for .raw/.bin files) |
| `raw_height` | `0` | RAW image height (for .raw/.bin files) |
| `raw_bit_depth` | `10` | RAW bit depth |
| `raw_endian` | `"little"` | Endianness: `little`, `big` |

## Supported RAW File Formats

| Extension | Description |
|-----------|-------------|
| `.npy` | NumPy array file, must be a 2D array |
| `.png`, `.jpg`, `.tiff`, `.bmp` | Common image formats (read as grayscale with OpenCV) |
| `.raw`, `.bin` | Raw binary data, requires `raw_width` and `raw_height` |

## Project Structure

```
camerapipe/
├── fullpipe.py              # Pipeline entry point
├── utils/
│   ├── __init__.py           # Module exports
│   ├── config.py             # PipeConfig class
│   ├── raw_reader.py         # RAW file reader
│   ├── black_level.py        # Black level correction
│   ├── lens_shading.py       # Lens shading correction
│   ├── bad_pixel.py          # Bad pixel correction
│   ├── demosaic.py           # Demosaic
│   ├── white_balance.py      # White balance
│   ├── color_correction.py   # Color correction
│   ├── gamma.py              # Gamma correction
│   ├── denoise.py            # Denoise
│   └── sharpen.py            # Sharpen
```

## License

[MIT](LICENSE)
