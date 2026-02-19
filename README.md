# Watermark Remover

Python tool to remove watermarks from images using OpenCV. Provides four removal strategies depending on your watermark type.

## Install

```bash
pip install -r requirements.txt
```

## Usage

### 1. Inpaint (known region or mask)

If you know where the watermark is, supply a bounding box or a mask image:

```bash
# Using a rectangle (x, y, width, height in pixels)
python cli.py inpaint photo.png -r 100,50,300,80

# Using a mask image (white pixels = watermark)
python cli.py inpaint photo.png -m mask.png

# Choose Navier-Stokes instead of Telea
python cli.py inpaint photo.png -r 100,50,300,80 --method ns
```

### 2. Auto-detect (light / semi-transparent watermarks)

Attempts to find bright, low-saturation overlays automatically:

```bash
python cli.py auto photo.png

# Tune detection sensitivity
python cli.py auto photo.png -t 180 --min-area 300 --dilate 7
```

### 3. Frequency filter (repeating / tiled watermarks)

Suppresses periodic patterns in the frequency domain:

```bash
python cli.py frequency photo.png

# Adjust peak detection
python cli.py frequency photo.png --notch-radius 15 --peak-threshold 0.7
```

### 4. Colour-range removal (single-colour watermarks)

Targets a specific HSV colour range:

```bash
# Default targets near-white overlays
python cli.py color photo.png

# Custom HSV range (e.g. red watermark)
python cli.py color photo.png --lower 0,100,100 --upper 10,255,255
```

### Common options

| Flag | Description |
|------|-------------|
| `-o`, `--output` | Output file path (default: `<name>_clean.<ext>`) |
| `--radius` | Inpainting neighbourhood radius (default: 7) |

## Python API

```python
from watermark_remover import (
    remove_watermark_inpaint,
    remove_watermark_auto,
    remove_watermark_frequency,
    remove_watermark_color,
)

# Inpaint a known region
remove_watermark_inpaint("photo.png", "clean.png", region=(100, 50, 300, 80))

# Auto-detect and remove
remove_watermark_auto("photo.png", "clean.png")

# Frequency filtering
remove_watermark_frequency("photo.png", "clean.png")

# Colour-range targeting
remove_watermark_color("photo.png", "clean.png", lower_color=(0, 0, 200), upper_color=(180, 50, 255))
```

## Tips

- **Start with `auto`** – it works well for typical white/grey semi-transparent watermarks.
- If `auto` misses the watermark, try lowering `-t` (threshold) or increasing `--dilate`.
- For text watermarks in a known position, `inpaint` with a tight region gives the cleanest results.
- For tiled/repeating watermarks across the whole image, `frequency` is the best fit.
- You can combine techniques: run `frequency` first, then `auto` on the result.
