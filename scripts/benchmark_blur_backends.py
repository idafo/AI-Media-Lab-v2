"""Interleaved CPU benchmark for the existing NumPy blur and an OpenCV candidate.

Synthetic float32 grayscale fields only. This script does not modify production code.
The OpenCV candidate preserves the existing two-pass horizontal/vertical box-blur
sequence and BORDER_REPLICATE edge behavior.
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from effects.deep_glow import blur

try:
    import cv2
except ImportError as exc:
    raise SystemExit("OpenCV is required for this comparison; no packages are installed by this script.") from exc


def opencv_blur(a, radius):
    if radius <= 0:
        return a
    size = 2 * radius + 1
    out = np.asarray(a, dtype=np.float32)
    for _ in range(2):
        out = cv2.boxFilter(
            out, ddepth=-1, ksize=(size, 1), normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
        out = cv2.boxFilter(
            out, ddepth=-1, ksize=(1, size), normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
    return out.astype(np.float32, copy=False)


def median_ms(fn, a, radius, rounds):
    samples = []
    for _ in range(rounds):
        start = time.perf_counter_ns()
        fn(a, radius)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def main():
    print("AI MEDIA LAB V2 — BLUR BACKEND EXPERIMENT")
    print("Synthetic float32 fields only; production blur is unchanged.")
    print("Interleaved measurements; no footage, rendering, or package installation.")
    print("OpenCV:", cv2.__version__)
    rng = np.random.default_rng(20261224)

    for label, height, width in (
        ("360p", 360, 640),
        ("720p", 720, 1280),
    ):
        for radius in (1, 2, 4):
            field = rng.random((height, width), dtype=np.float32)
            expected = blur(field, radius)
            actual = opencv_blur(field, radius)
            abs_error = np.abs(actual - expected)
            mae = float(abs_error.mean())
            max_error = float(abs_error.max())
            finite = bool(np.isfinite(actual).all())

            # Warm both paths before timing.
            blur(field, radius)
            opencv_blur(field, radius)
            base_samples, cv_samples = [], []
            for run in range(11):
                order = (("numpy", blur), ("opencv", opencv_blur))
                if run % 2:
                    order = order[::-1]
                for name, fn in order:
                    start = time.perf_counter_ns()
                    fn(field, radius)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    (base_samples if name == "numpy" else cv_samples).append(elapsed)

            base_ms = statistics.median(base_samples)
            cv_ms = statistics.median(cv_samples)
            print(json.dumps({
                "resolution": label,
                "shape": [height, width],
                "radius": radius,
                "runs_per_backend": len(base_samples),
                "numpy_median_ms": round(base_ms, 3),
                "opencv_median_ms": round(cv_ms, 3),
                "speedup": round(base_ms / cv_ms, 3) if cv_ms else None,
                "mae": mae,
                "max_abs_error": max_error,
                "all_finite": finite,
            }))

            if not finite or max_error > 2e-5:
                raise SystemExit(
                    f"VALIDATION FAILED for {label}, radius={radius}: "
                    f"max_abs_error={max_error}"
                )

    print("BLUR EXPERIMENT COMPLETE — production code unchanged.")


if __name__ == "__main__":
    main()
