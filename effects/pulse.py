"""RGB8 camera pulses. Times in seconds, center in normalized image coordinates."""

import numpy as np


def envelope(t, accents, attack, release, curve=1.0):
    """Combine overlapping pulses smoothly, keeping each peak at unity."""
    if min(attack, release, curve) <= 0:
        raise ValueError("Pulse durations and curve must be positive")
    remaining = 1.0
    for marker in accents:
        distance = abs(t - marker) / (attack if t < marker else release)
        if distance < 1:
            # Warp smoothstep symmetrically in time with a positive power.
            a = (1 - distance) ** curve
            u = a / (a + distance ** curve)
            remaining *= 1 - u * u * (3 - 2 * u)
    return 1 - remaining


def pose(t, cfg):
    """Return camera magnification, radial spread and screen opacity."""
    accents = cfg["accents"]
    if cfg["curve"] <= 0.5:
        raise ValueError("curve must exceed 0.5 for smooth endpoints")
    zoom = envelope(t, accents, cfg["attack"], cfg["release"], cfg["curve"])
    blur = envelope(t, accents, cfg["blur_width"], cfg["blur_width"])
    flash = envelope(t, accents, cfg["flash_width"], cfg["flash_width"])
    return (1 + cfg["zoom"] * zoom, cfg["blur_strength"] * blur,
            cfg["flash_strength"] * flash)


def _axis(length, pivot, scale):
    origin = pivot * (length - 1)
    pos = origin + (np.arange(length) - origin) / scale
    pos = np.clip(pos, 0, length - 1)
    left = pos.astype(np.intp)
    return left, np.minimum(left + 1, length - 1), (pos - left).astype(np.float32)


def magnify(frame, center, scale):
    """Separable bilinear sampling; return float RGB to avoid intermediate rounding."""
    h, w, _ = frame.shape
    x0, x1, fx = _axis(w, center[0], scale)
    y0, y1, fy = _axis(h, center[1], scale)
    # Work in strips so neighboring rows stay in cache.
    output = np.empty(frame.shape, np.float32)
    for start in range(0, h, 32):
        rows = slice(start, start + 32)
        weight = fy[rows, None, None]
        tmp = frame[y0[rows]] * (1 - weight) + frame[y1[rows]] * weight
        output[rows] = (tmp.take(x0, axis=1) * (1 - fx[:, None])
                        + tmp.take(x1, axis=1) * fx[:, None])
    return output


def radial_blur(frame, center, scale, spread, samples):
    """Integrate from the camera scale inward, avoiding empty borders."""
    if spread == 0:
        return magnify(frame, center, scale)
    if samples < 2 or spread < 0:
        raise ValueError("Use at least two samples and nonnegative spread")
    result = magnify(frame, center, scale)
    for i in range(1, samples):
        result += magnify(frame, center, scale * (1 + spread * i / (samples - 1)))
    return result / samples


def screen(frame, tint, opacity):
    """Screen blend a colored light over float RGB in the 0..255 range."""
    light = np.asarray(tint, np.float32) * (opacity / 255)
    return frame + (255 - frame) * light


def render(frame, t, cfg):
    """Transform one HWC uint8 frame. Sample t at frame_index / output_fps."""
    scale, blur, flash = pose(t, cfg)
    scale *= cfg.get("base_scale", 1.0)
    if scale < 1 or not 0 <= flash <= 1:
        raise ValueError("Expected scale >= 1 and opacity in [0, 1]")
    if scale == 1 and not blur and not flash:
        return frame
    image = radial_blur(frame, cfg["center"], scale, blur, cfg["samples"])
    if flash:
        image = screen(image, cfg["tint"], flash)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)
