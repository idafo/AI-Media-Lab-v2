"""Isolated Tint optimization benchmark. Synthetic float32 layers only."""
import json
import random
import time
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from effects.deep_glow import tint

ROUNDS = 15
COLOR = np.asarray((1.0, .43, .07), dtype=np.float32)
GAIN = np.float32(1.35)


def tint_single_pass(a):
    out = np.empty((*a.shape, 3), dtype=np.float32)
    np.multiply(a[..., None], COLOR * GAIN, out=out)
    np.clip(out, 0, 1, out=out)
    return out


def median_ms(fn):
    fn()
    samples = []
    output = None
    for _ in range(ROUNDS):
        start = time.perf_counter()
        output = fn()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples)), output


def run(label, width, height):
    rng = np.random.default_rng(42)
    a = rng.random((height, width), dtype=np.float32)
    variants = {
        "production_tint": lambda: tint(a, COLOR, float(GAIN)),
        "single_pass_numpy": lambda: tint_single_pass(a),
    }

    outputs = {name: fn() for name, fn in variants.items()}
    reference = outputs["production_tint"]
    results = {}
    timings = {name: [] for name in variants}
    order_rng = random.Random(20261224)
    names = list(variants)

    for _ in range(ROUNDS):
        order = names[:]
        order_rng.shuffle(order)
        for name in order:
            start = time.perf_counter()
            variants[name]()
            timings[name].append((time.perf_counter() - start) * 1000)

    baseline_ms = float(np.median(timings["production_tint"]))
    for name in names:
        delta = np.abs(outputs[name] - reference)
        med = float(np.median(timings[name]))
        results[name] = {
            "median_ms": round(med, 3),
            "speedup_vs_production": round(baseline_ms / med, 3),
            "mae": float(delta.mean()),
            "max_abs_error": float(delta.max()),
            "all_finite": bool(np.isfinite(outputs[name]).all()),
        }

    print(json.dumps({
        "resolution": f"{width}x{height}",
        "rounds": ROUNDS,
        "results": results,
    }))


def main():
    print("AI MEDIA LAB V2 — TINT SINGLE-PASS EXPERIMENT")
    print("Synthetic float32 layers only; production tint is unchanged.")
    for label, (width, height) in {
        "360p": (640, 360), "720p": (1280, 720)
    }.items():
        run(label, width, height)
    print("TINT EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
