"""Stage profiler for shockwave. Synthetic frames only; no production edits."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 7


def profile_size(width, height):
    import numpy as np
    import effects
    import effects.shockwave as module

    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1) * 0.45
    image[..., 1] = y / max(1, height - 1) * 0.35
    image[..., 2] = 0.18
    image[height // 4:3 * height // 4, width // 4:3 * width // 4] += (0.35, 0.3, 0.25)
    image.clip(0, 1, out=image)

    original_warp = module.warp
    samples = []

    def run_once():
        stage = {"warp_seconds": 0.0, "warp_calls": 0}

        def timed_warp(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_warp(*args, **kwargs)
            finally:
                stage["warp_seconds"] += time.perf_counter() - start
                stage["warp_calls"] += 1

        module.warp = timed_warp
        start = time.perf_counter()
        try:
            output = module.shockwave(image, center=(.5, .5), radius=.3, width=.06, strength=.012)
        finally:
            total = time.perf_counter() - start
            module.warp = original_warp

        if output.shape != image.shape or not np.isfinite(output).all():
            raise RuntimeError("shockwave returned invalid output")
        warp_ms = stage["warp_seconds"] * 1000
        total_ms = total * 1000
        return {
            "total_ms": total_ms,
            "warp_ms": warp_ms,
            "geometry_ms": max(0.0, total_ms - warp_ms),
            "warp_calls": stage["warp_calls"],
        }

    run_once()
    for _ in range(REPEATS):
        samples.append(run_once())

    def med(key):
        return round(float(np.median([s[key] for s in samples])), 2)

    return {
        "effect": "shockwave",
        "resolution": f"{width}x{height}",
        "runs": REPEATS,
        "total_median_ms": med("total_ms"),
        "warp_median_ms": med("warp_ms"),
        "geometry_median_ms": med("geometry_ms"),
        "warp_calls_per_run": int(np.median([s["warp_calls"] for s in samples])),
    }


def main():
    print("AI MEDIA LAB V2 — SHOCKWAVE STAGE PROFILE")
    print("Synthetic frames only; production algorithm is not modified.")
    print(f"One warm-up + {REPEATS} measured runs per resolution.")
    for label, (width, height) in SIZES.items():
        print(json.dumps(profile_size(width, height)))
    print("PROFILE COMPLETE")


if __name__ == "__main__":
    main()
