"""Conservative CPU benchmark for representative effects at 360p and 720p.

Runs each effect in a fresh subprocess so peak RSS is isolated per measurement.
No source footage is opened and no video render is started.
"""
import json
import os
import subprocess
import sys
import time

EFFECTS = {
    "deep_glow": lambda fn, image: fn(image, radius=0.012),
    "turbulent_displacement": lambda fn, image: fn(image, phase=0.4, scale=12, strength=0.004, seed=7),
    "shockwave": lambda fn, image: fn(image, radius=0.3, width=0.06, strength=0.012),
    "energy_trails": lambda fn, image: fn(image, path=[[0.1, 0.8], [0.5, 0.5], [0.9, 0.2]], progress=0.7),
    "procedural_particles": lambda fn, image: fn(image, time=0.4, count=55, seed=10),
}
SIZES = {"360p": (640, 360), "720p": (1280, 720)}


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

    start = time.perf_counter()
    output = EFFECTS[name](REGISTRY[name], image)
    elapsed = time.perf_counter() - start
    if output.shape != image.shape or not np.isfinite(output).all():
        raise RuntimeError(f"{name} returned invalid output")
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({
        "effect": name,
        "resolution": f"{width}x{height}",
        "seconds": round(elapsed, 4),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        return

    print("AI MEDIA LAB V2 — CONSERVATIVE CPU EFFECT BENCHMARK")
    print("Synthetic frames only; no footage, rendering, or package installation.")
    print("Sizes: 360p and 720p. Each effect runs in an isolated process.")
    print()

    for size_name, (width, height) in SIZES.items():
        for name in EFFECTS:
            command = [sys.executable, __file__, "--worker", name, str(width), str(height)]
            start = time.perf_counter()
            result = subprocess.run(command, capture_output=True, text=True)
            wall = time.perf_counter() - start
            if result.returncode:
                print(f"[FAIL] {name} {size_name}: {result.stderr.strip()}")
                continue
            try:
                row = json.loads(result.stdout.strip().splitlines()[-1])
                row["wall_seconds"] = round(wall, 4)
                print(json.dumps(row))
            except (ValueError, IndexError):
                print(f"[FAIL] Could not parse result for {name} {size_name}: {result.stdout}")

    print()
    print("Benchmark complete. Compare 360p vs 720p; this is a CPU baseline, not a render-speed guarantee.")


if __name__ == "__main__":
    main()
