"""Repeatable CPU benchmark for representative effects at 360p and 720p.

Uses synthetic frames, one isolated process per effect/resolution.
Per worker: one warm-up, then five measured runs. No footage or video rendering.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EFFECTS = {
    "deep_glow": lambda fn, image: fn(image, radius=0.012),
    "turbulent_displacement": lambda fn, image: fn(image, phase=0.4, scale=12, strength=0.004, seed=7),
    "shockwave": lambda fn, image: fn(image, radius=0.3, width=0.06, strength=0.012),
    "energy_trails": lambda fn, image: fn(image, path=[[0.1, 0.8], [0.5, 0.5], [0.9, 0.2]], progress=0.7),
    "procedural_particles": lambda fn, image: fn(image, time=0.4, count=55, seed=10),
}
SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 5


def worker(name, width, height):
    import resource
    import numpy as np
    import effects
    from engine.graph import REGISTRY

    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1) * 0.45
    image[..., 1] = y / max(1, height - 1) * 0.35
    image[..., 2] = 0.18
    image[height // 4:3 * height // 4, width // 4:3 * width // 4] += (0.35, 0.3, 0.25)
    image.clip(0, 1, out=image)

    fn = EFFECTS[name]
    effect = REGISTRY[name]
    warmup = fn(effect, image)
    if warmup.shape != image.shape or not np.isfinite(warmup).all():
        raise RuntimeError(f"{name} warm-up returned invalid output")

    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        output = fn(effect, image)
        samples.append(time.perf_counter() - start)
        if output.shape != image.shape or not np.isfinite(output).all():
            raise RuntimeError(f"{name} returned invalid output")

    samples_ms = sorted(x * 1000 for x in samples)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({
        "effect": name,
        "resolution": f"{width}x{height}",
        "runs": REPEATS,
        "median_ms": round(float(np.median(samples_ms)), 2),
        "min_ms": round(samples_ms[0], 2),
        "max_ms": round(samples_ms[-1], 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        return

    print("AI MEDIA LAB V2 — REPEATABLE CPU EFFECT BENCHMARK")
    print("Synthetic frames only; no footage, rendering, or package installation.")
    print(f"One warm-up + {REPEATS} measured runs; isolated process per effect/resolution.")
    print()

    failures = 0
    for size_name, (width, height) in SIZES.items():
        for name in EFFECTS:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", name, str(width), str(height)]
            start = time.perf_counter()
            result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
            wall = time.perf_counter() - start
            if result.returncode:
                failures += 1
                print(f"[FAIL] {name} {size_name}: {result.stderr.strip()}")
                continue
            try:
                row = json.loads(result.stdout.strip().splitlines()[-1])
                row["process_wall_seconds"] = round(wall, 3)
                print(json.dumps(row))
            except (ValueError, IndexError):
                failures += 1
                print(f"[FAIL] Could not parse result for {name} {size_name}: {result.stdout}")

    print()
    if failures:
        print(f"BENCHMARK FAILED: {failures} measurement(s) failed.")
        raise SystemExit(1)
    print("BENCHMARK PASSED: all measurements completed.")


if __name__ == "__main__":
    main()
