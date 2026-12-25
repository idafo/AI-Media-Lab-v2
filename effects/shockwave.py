"""Radial shockwave with bounded geometry cache."""
from functools import lru_cache

import numpy as np
from engine.graph import register
from effects.turbulent_displacement import warp


@lru_cache(maxsize=2)
def _radial_geometry(height, width, center_x, center_y):
    """Cache immutable pixel offsets, radius and inverse radius."""
    y, x = np.ogrid[:height, :width]
    x = np.broadcast_to(
        x.astype(np.float32) - np.float32(center_x * (width - 1)),
        (height, width),
    ).copy()
    y = np.broadcast_to(
        y.astype(np.float32) - np.float32(center_y * (height - 1)),
        (height, width),
    ).copy()
    radius = np.hypot(x, y)
    inverse_radius = 1.0 / np.maximum(radius, 1.0)

    for array in (x, y, radius, inverse_radius):
        array.setflags(write=False)
    return x, y, radius, inverse_radius


@register("shockwave")
def shockwave(rgb, center=(.5, .5), radius=.3, width=.06, strength=.012):
    if width <= 0:
        raise ValueError("width")
    h, w = rgb.shape[:2]
    x, y, distance, inverse_distance = _radial_geometry(
        h, w, float(center[0]), float(center[1])
    )
    u = (distance / h - radius) / width
    profile = u * np.exp(-.5 * u * u)
    displacement = (strength * h) * profile * inverse_distance
    dx = x * displacement
    dy = y * displacement
    return warp(rgb, dx, dy)
