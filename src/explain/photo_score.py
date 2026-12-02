"""Heuristic placeholder for photo quality; this is not a trained image model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import laplace


def score_photo(image_path: str | Path) -> dict[str, float]:
    """Return heuristic quality, brightness, and clutter scores in [0, 1].

    Quality is a saturating transform of Laplacian variance (sharpness);
    brightness is mean grayscale luminance; clutter is normalized edge density.
    These image statistics cannot identify composition or semantic quality.
    A pretrained MobileNet/NIMA scorer can replace this function behind the
    same interface when real listing images are available.
    """
    path = Path(image_path)
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        pixels = np.asarray(gray, dtype=np.float64) / 255.0
    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError(f"Image must contain a non-empty grayscale plane: {path}")

    sharpness = float(np.var(laplace(pixels)))
    quality = sharpness / (sharpness + 0.02)
    brightness = float(np.mean(pixels))
    vertical = np.diff(pixels, axis=0, prepend=pixels[:1, :])
    horizontal = np.diff(pixels, axis=1, prepend=pixels[:, :1])
    gradient = np.hypot(vertical, horizontal)
    edge_density = float(np.mean(gradient >= 0.12))
    clutter = min(edge_density / 0.35, 1.0)
    return {
        "quality": float(np.clip(quality, 0.0, 1.0)),
        "brightness": float(np.clip(brightness, 0.0, 1.0)),
        "clutter": float(np.clip(clutter, 0.0, 1.0)),
    }
