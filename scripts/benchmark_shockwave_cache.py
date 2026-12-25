"""Benchmark cached radial geometry for animated shockwave.

Production files are not modified. Compares current implementation with an
experimental bounded cache of pixel coordinates, radius and normalized directions.
"""
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 9
RADII = (0.20, 0.24, 0.28, 0.32, 0.36, 0.40)


@lru_cache(maxsize=2)
def radial_geometry(height, width, cx, cy):
    import numpy as np
    y, x = np.ogrid[:height, :width]
    x = (x.astype(np.float32) - np.float32(cx * (width - 1)))
    y = (y.astype(np.float32) - np.float32(cy * (height - 1)))
    # Materialize broadcasted arrays once, then keep cached arrays immutable.
    x = np.broadcast_to(x, (height, width)).copy()
    y = np.broadcast_to(y, (height, width)).copy()
    radius = np.hypot(x, y)
    inv_radius = 1.0 / np.maximum(radius, 1.0)
    for arr in (x, y, radius, inv_radius):
        arr.setflags(write=False)
    return x, y, radius, inv_radius


def cached_shockwave(rgb, center, radius, width, strength):
    import numpy as np
    h, w = rgb.shape[:2]
    x, y, r, inv_r = radial_geometry(h, w, float(center[0]), float(center[1]))
    u = (r / h - radius) / width
    s = (strength * h) * (u * np.exp(-0.5 * u * u)) * inv_r
    dx = x * s
    dy = y * s
    from effects.turbulent_displacement import warp
    return warp(rgb, dx, dy)


def median_ms(fn):
    values = []
    output = None
    fn()  # warm-up
    for _ in range(REPEATS):
        start = time.perf_counter()
        output = fn()
        values.append((time.perf_counter() - start) * 1000)
    import numpy as np
    return float(np.median(values)), output


def run_size(label, width, height):
    import numpy as np
    import effects
    from effects.shockwave import shockwave

    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * 0.45
    rgb[..., 1] = y / max(1, height - 1) * 0.35
    rgb[..., 2] = 0.18 + 0.08 * np.sin(x / 23) * np.cos(y / 19)
    rgb[height // 4:3 * height // 4, width // 4:3 * width // 4] += (0.35, 0.3, 0.25)
    rgb.clip(0, 1, out=rgb)

    baseline_samples = []
    cached_samples = []
    max_mae = 0.0
    max_error = 0.0

    for radius in RADII:
        params = dict(center=(.5, .5), radius=radius, width=.06, strength=.012)
        baseline_ms, baseline = median_ms(lambda: shockwave(rgb, **params))
        cached_ms, cached = median_ms(lambda: cached_shockwave(rgb, **params))
        baseline_samples.append(baseline_ms)
        cached_samples.append(cached_ms)
        max_mae = max(max_mae, float(np.mean(np.abs(baseline - cached))))
        max_error = max(max_error, float(np.max(np.abs(baseline - cached))))
        if not np.isfinite(cached).all():
            raise RuntimeError("cached implementation produced non-finite output")

    base = float(np.median(baseline_samples))
    fast = float(np.median(cached_samples))
    return {
        "resolution": f"{width}x{height}",
        "animated_radii_tested": len(RADII),
        "baseline_median_ms": round(base, 2),
        "cached_median_ms": round(fast, 2),
        "speedup": round(base / fast, 2),
        "max_mae": round(max_mae, 9),
        "max_abs_error": round(max_error, 9),
        "cache_entries": radial_geometry.cache_info().currsize,
        "cache_hits": radial_geometry.cache_info().hits,
    }


def main():
    print("AI MEDIA LAB V2 — SHOCKWAVE RADIAL CACHE EXPERIMENT")
    print("Synthetic frames only; production implementation is unchanged.")
    print(f"One warm-up + {REPEATS} measured runs per radius/backend.")
    for label, (width, height) in SIZES.items():
        radial_geometry.cache_clear()
        print(json.dumps(run_size(label, width, height)))
    print("CACHE EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
