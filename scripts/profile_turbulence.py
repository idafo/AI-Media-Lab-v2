"""Stage profiler for turbulent_displacement; does not modify production effect code.

Synthetic frames only. Reports median wall time split into:
- resize calls (noise-field upscaling)
- warp call (image resampling)
- residual (noise generation and other Python/NumPy work)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 7


def profile_size(label, width, height):
    import numpy as np
    import effects
    import effects.turbulent_displacement as module

    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1) * 0.45
    image[..., 1] = y / max(1, height - 1) * 0.35
    image[..., 2] = 0.18
    image[height // 4:3 * height // 4, width // 4:3 * width // 4] += (0.35, 0.3, 0.25)
    image.clip(0, 1, out=image)

    original_resize = module.resize
    original_warp = module.warp
    measurements = []

    def run_once():
        stage = {"resize": 0.0, "warp": 0.0, "resize_calls": 0}

        def timed_resize(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_resize(*args, **kwargs)
            finally:
                stage["resize"] += time.perf_counter() - start
                stage["resize_calls"] += 1

        def timed_warp(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_warp(*args, **kwargs)
            finally:
                stage["warp"] += time.perf_counter() - start

        module.resize = timed_resize
        module.warp = timed_warp
        start = time.perf_counter()
        try:
            output = module.turbulence(
                image, phase=0.4, scale=12, strength=0.004, seed=7
            )
        finally:
            total = time.perf_counter() - start
            module.resize = original_resize
            module.warp = original_warp

        if output.shape != image.shape or not np.isfinite(output).all():
            raise RuntimeError("turbulence returned invalid output")
        residual = max(0.0, total - stage["resize"] - stage["warp"])
        return {
            "total_ms": total * 1000,
            "resize_ms": stage["resize"] * 1000,
            "warp_ms": stage["warp"] * 1000,
            "other_ms": residual * 1000,
            "resize_calls": stage["resize_calls"],
        }

    run_once()  # warm-up
    for _ in range(REPEATS):
        measurements.append(run_once())

    def median(key):
        return round(float(np.median([row[key] for row in measurements])), 2)

    print(json.dumps({
        "effect": "turbulent_displacement",
        "resolution": f"{width}x{height}",
        "runs": REPEATS,
        "total_median_ms": median("total_ms"),
        "resize_median_ms": median("resize_ms"),
        "warp_median_ms": median("warp_ms"),
        "other_median_ms": median("other_ms"),
        "resize_calls_per_run": int(np.median([row["resize_calls"] for row in measurements])),
    }))


def main():
    print("AI MEDIA LAB V2 — TURBULENCE STAGE PROFILE")
    print("Synthetic frames only; production algorithm is not modified.")
    print(f"One warm-up + {REPEATS} measured runs per resolution.")
    for label, (width, height) in SIZES.items():
        profile_size(label, width, height)
    print("PROFILE COMPLETE")


if __name__ == "__main__":
    main()
