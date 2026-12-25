import numpy as np
from engine.graph import register

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None


def resize(a, shape):
    for axis, length in enumerate(shape):
        if a.shape[axis] == length:
            continue
        p = ((np.arange(length) + .5) * a.shape[axis] / length - .5).clip(0, a.shape[axis] - 1)
        left = p.astype(int)
        weight = (p - left).astype("f").reshape((-1, 1) if axis == 0 else (1, -1))
        a = a.take(left, axis) * (1 - weight) + a.take(np.minimum(left + 1, a.shape[axis] - 1), axis) * weight
    return a


def pool(a):
    h, w = a.shape
    if h % 2 or w % 2:
        a = np.pad(a, ((0, h % 2), (0, w % 2)), mode="edge")
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * .25


def blur(a, r):
    """Symmetric edge-padded box blur, applied horizontally and vertically twice."""
    if r <= 0:
        return a
    size = 2 * r + 1
    for _ in range(2):
        for axis in (1, 0):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r, r)
            padded = np.pad(a, pad, mode="edge")
            prefix = np.cumsum(padded, axis=axis, dtype=np.float64)
            zero_shape = list(prefix.shape)
            zero_shape[axis] = 1
            prefix = np.concatenate((np.zeros(zero_shape, dtype=np.float64), prefix), axis=axis)
            if axis == 0:
                a = (prefix[size:] - prefix[:-size]) / size
            else:
                a = (prefix[:, size:] - prefix[:, :-size]) / size
    return a.astype("f")


def bright(rgb, threshold):
    if not 0 <= threshold < 1:
        raise ValueError("threshold")
    luma = .25 * rgb[:, :, 0] + .65 * rgb[:, :, 1] + .10 * rgb[:, :, 2]
    return np.maximum(luma - threshold, 0) / (1 - threshold)


def tint(a, color, gain):
    """Single-pass RGB scaling followed by in-place clipping."""
    out = np.empty((*a.shape, 3), dtype=np.float32)
    scale = np.asarray(color, dtype=np.float32) * np.float32(gain)
    np.multiply(a[..., None], scale, out=out)
    np.clip(out, 0, 1, out=out)
    return out


def _resize_and_tint(a, shape, color, gain):
    """Resize the final glow layer and tint it, with a safe NumPy fallback."""
    h, w = shape
    if _cv2 is not None:
        resized = _cv2.resize(a, (w, h), interpolation=_cv2.INTER_LINEAR)
    else:
        resized = resize(a, shape)
    return tint(resized, color, gain)


@register("deep_glow")
def glow(rgb, threshold=.48, radius=.012, gain=1, color=(1, .68, .34)):
    h, w = rgb.shape[:2]
    if radius <= 0:
        raise ValueError("radius")
    a = pool(bright(rgb, threshold))
    r = max(1, round(h * radius / 2))
    medium = pool(a)
    wide = pool(pool(medium))
    halo = .40 * blur(a, r) + .35 * resize(blur(medium, r), a.shape) + .25 * resize(blur(wide, r), a.shape)
    return _resize_and_tint(halo, (h, w), color, gain)
