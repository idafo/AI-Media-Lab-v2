"""Directional and impact accents for HWC RGB uint8 frames."""
import numpy as np


def streak(rgb, dx, dy, mix):
    """Extend a five-tap trail by (dx, dy) pixels, positive right/down."""
    if not 0 <= mix <= 1:
        raise ValueError("mix must be in [0, 1]")
    if mix == 0 or (dx == 0 and dy == 0):
        return rgb
    h, w = rgb.shape[:2]
    x = np.arange(w)
    y = np.arange(h)
    result = rgb.astype(np.float32)
    result *= 1 - mix * 0.8
    for i in range(1, 5):
        cols = np.clip(x - round(dx * i / 4), 0, w - 1)
        rows = np.clip(y - round(dy * i / 4), 0, h - 1)
        result += rgb[rows[:, None], cols] * np.float32(mix / 5)
    return np.rint(result).astype(np.uint8)


def impact(rgb, contrast):
    """Monotone S-curve with fixed black/white and midpoint slope contrast."""
    if not 1 <= contrast <= 1.5:
        raise ValueError("contrast must be in [1, 1.5]")
    x = np.arange(256, dtype=np.float64) / 255
    y = x + 2 * (contrast - 1) * x * (1 - x) * (2 * x - 1)
    lut = np.rint(255 * y).astype(np.uint8)
    # Keep near-white and near-black tones distinct from the endpoints.
    lut[1:-1] = np.clip(lut[1:-1], 1, 254)
    return lut[rgb]
