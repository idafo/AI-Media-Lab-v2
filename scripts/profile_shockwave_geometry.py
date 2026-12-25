"""Fine-grained synthetic profiler for shockwave geometry stages.

Production shockwave.py is not modified. Reports per-stage median timings.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 9


def profile(width, height):
    import numpy as np

    h, w = height, width
    center = (.5, .5)
    radius, width_param, strength = .3, .06, .012
    results = {k: [] for k in ("coords", "distance", "wave_profile", "displacement", "warp", "total")}

    # Warm up NumPy's relevant kernels before collecting measurements.
    for _ in range(2):
        y, x = np.ogrid[:h, :w]
        xx = x.astype("f") - center[0] * (w - 1)
        yy = y.astype("f") - center[1] * (h - 1)
        rr = np.hypot(xx, yy)
        uu = (rr / h - radius) / width_param
        ss = strength * h * uu * np.exp(-.5 * uu * uu) / np.maximum(rr, 1)
        dx, dy = xx * ss, yy * ss

    from effects.turbulent_displacement import warp
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    for _ in range(REPEATS):
        start_total = time.perf_counter()

        t = time.perf_counter()
        y, x = np.ogrid[:h, :w]
        xx = x.astype("f") - center[0] * (w - 1)
        yy = y.astype("f") - center[1] * (h - 1)
        results["coords"].append(time.perf_counter() - t)

        t = time.perf_counter()
        rr = np.hypot(xx, yy)
        results["distance"].append(time.perf_counter() - t)

        t = time.perf_counter()
        uu = (rr / h - radius) / width_param
        profile = uu * np.exp(-.5 * uu * uu)
        results["wave_profile"].append(time.perf_counter() - t)

        t = time.perf_counter()
        ss = strength * h * profile / np.maximum(rr, 1)
        dx, dy = xx * ss, yy * ss
        results["displacement"].append(time.perf_counter() - t)

        t = time.perf_counter()
        out = warp(rgb, dx, dy)
        results["warp"].append(time.perf_counter() - t)

        results["total"].append(time.perf_counter() - start_total)

    return {
        "resolution": f"{w}x{h}",
        "runs": REPEATS,
        "median_ms": {k: round(float(np.median(v)) * 1000, 2) for k, v in results.items()},
        "sum_stage_medians_ms": round(sum(float(np.median(results[k])) for k in ("coords", "distance", "wave_profile", "displacement", "warp")) * 1000, 2),
    }


def main():
    print("AI MEDIA LAB V2 — SHOCKWAVE GEOMETRY MICROPROFILE")
    print("Synthetic frame only; production effect is unchanged.")
    for label, (width, height) in SIZES.items():
        print(json.dumps(profile(width, height)))
    print("MICROPROFILE COMPLETE")


if __name__ == "__main__":
    main()
