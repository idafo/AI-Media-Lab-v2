"""Interleaved fair benchmark for Procedural Particles candidates. Synthetic frames only."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
ROUNDS = 11


def synthetic_rgb(width, height):
    import numpy as np
    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * .55
    rgb[..., 1] = y / max(1, height - 1) * .45
    rgb[..., 2] = .15 + .2 * np.sin(x / 21) * np.cos(y / 17)
    return rgb.clip(0, 1)


def candidate(rgb, use_cv, fused, kwargs):
    import numpy as np
    import cv2
    import effects.procedural_particles as module

    h, w = rgb.shape[:2]
    field = np.zeros((h, w), "f")
    rng = np.random.default_rng(round(kwargs["seed"]))
    for phase, vx, vy, r in rng.random((round(kwargs["count"]), 4)):
        age = (kwargs["time"] / kwargs["lifetime"] + phase) % 1
        t = age * kwargs["lifetime"]
        speed = np.array(kwargs["velocity"]) + kwargs["spread"] * (np.array([vx, vy]) * 2 - 1)
        pos = np.array(kwargs["source"]) * [w, h] + h * (speed * t + [0, .5 * kwargs["gravity"] * t * t])
        prev = pos - h * .018 * (speed + [0, kwargs["gravity"] * t])
        module.stroke(field, prev, pos, max(.45, h * kwargs["size"] * (.4 + r)), np.sin(np.pi * age) ** .7)

    small = module.pool(field)
    blurred = module.blur(small, max(1, round(kwargs["size"] * h)))
    halo = (cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
            if use_cv else module.resize(blurred, field.shape))
    if fused:
        np.add(field, halo, out=field)
        return module.tint(field, kwargs["color"], kwargs["gain"])
    return module.tint(field + halo, kwargs["color"], kwargs["gain"])


def run_size(label, width, height):
    import numpy as np
    import effects.procedural_particles as module

    rgb = synthetic_rgb(width, height)
    kwargs = dict(time=.4, source=(.5, .7), velocity=(.25, -.48), gravity=.55,
                  spread=.28, lifetime=.72, count=55, seed=10,
                  color=(1, .43, .07), gain=1, size=.0015)
    funcs = {
        "baseline_production": lambda: module.sparks(rgb, **kwargs),
        "numpy_resize_current_composition": lambda: candidate(rgb, False, False, kwargs),
        "opencv_resize_current_composition": lambda: candidate(rgb, True, False, kwargs),
        "numpy_resize_fused_composition": lambda: candidate(rgb, False, True, kwargs),
        "opencv_resize_fused_composition": lambda: candidate(rgb, True, True, kwargs),
    }

    # Warm every path before timed rounds.
    references = {name: fn() for name, fn in funcs.items()}
    for name, output in references.items():
        if output.shape != rgb.shape or not np.isfinite(output).all():
            raise RuntimeError(f"invalid output from {name}")
    baseline = references["baseline_production"]
    accuracy = {}
    for name, output in references.items():
        delta = np.abs(output - baseline)
        accuracy[name] = {
            "mae": round(float(delta.mean()), 9),
            "max_abs_error": round(float(delta.max()), 9),
        }

    timings = {name: [] for name in funcs}
    order_rng = random.Random(20261224)
    names = list(funcs)
    for _ in range(ROUNDS):
        order = names[:]
        order_rng.shuffle(order)
        for name in order:
            start = time.perf_counter()
            funcs[name]()
            timings[name].append((time.perf_counter() - start) * 1000)

    results = {}
    for name in names:
        values = timings[name]
        med = float(np.median(values))
        results[name] = {
            "median_ms": round(med, 2),
            "min_ms": round(min(values), 2),
            "max_ms": round(max(values), 2),
            "speedup_vs_production": round(
                float(np.median(timings["baseline_production"])) / med, 3),
            **accuracy[name],
        }
    print(json.dumps({
        "resolution": f"{width}x{height}",
        "rounds_per_variant": ROUNDS,
        "results": results,
    }))


def main():
    print("AI MEDIA LAB V2 — INTERLEAVED PARTICLES BENCHMARK")
    print("Synthetic frames only; no production files changed.")
    print("All variants are warmed up, then measured in randomized interleaved order.")
    print(f"OpenCV {__import__('cv2').__version__}")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("INTERLEAVED PARTICLES BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()
