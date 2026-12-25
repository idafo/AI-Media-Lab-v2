"""Validate OpenCV remap as a drop-in backend for full turbulent displacement.

No production files are modified. Compares full effect output, edge behavior,
adjacent-phase temporal deltas, and repeated timing on synthetic frames.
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
PHASES = (0.0, 0.4, 1.2, 2.7)


def median_ms(fn):
    import numpy as np
    fn()
    samples = []
    result = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples)), result


def make_image(height, width):
    import numpy as np
    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1) * 0.45
    image[..., 1] = y / max(1, height - 1) * 0.35
    image[..., 2] = 0.18 + 0.08 * np.sin(x / 23) * np.cos(y / 19)
    image[height // 4:3 * height // 4, width // 4:3 * width // 4] += (0.35, 0.3, 0.25)
    return image.clip(0, 1)


def cv_warp_factory(cv2, width, height):
    import numpy as np
    y, x = np.mgrid[:height, :width]
    x = x.astype(np.float32)
    y = y.astype(np.float32)

    def cv_warp(rgb, dx, dy):
        map_x = (x + dx).astype(np.float32, copy=False)
        map_y = (y + dy).astype(np.float32, copy=False)
        return cv2.remap(
            rgb, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return cv_warp


def run_size(label, width, height):
    import numpy as np
    import cv2
    import effects.turbulent_displacement as module

    image = make_image(height, width)
    original_warp = module.warp
    cv_warp = cv_warp_factory(cv2, width, height)
    params = dict(scale=12, strength=0.004, seed=7)

    numpy_frames = {}
    cv_frames = {}
    numpy_times = []
    cv_times = []

    for phase in PHASES:
        def numpy_call():
            return module.turbulence(image, phase=phase, **params)

        module.warp = cv_warp
        try:
            def cv_call():
                return module.turbulence(image, phase=phase, **params)

            cv_ms, cv_out = median_ms(cv_call)
        finally:
            module.warp = original_warp

        numpy_ms, numpy_out = median_ms(numpy_call)
        numpy_frames[phase] = numpy_out
        cv_frames[phase] = cv_out
        numpy_times.append(numpy_ms)
        cv_times.append(cv_ms)

    errors = []
    for phase in PHASES:
        delta = np.abs(numpy_frames[phase] - cv_frames[phase])
        errors.append((float(delta.mean()), float(delta.max())))

    numpy_temporal = []
    cv_temporal = []
    for first, second in zip(PHASES, PHASES[1:]):
        numpy_temporal.append(float(np.mean(np.abs(numpy_frames[second] - numpy_frames[first]))))
        cv_temporal.append(float(np.mean(np.abs(cv_frames[second] - cv_frames[first]))))

    print(json.dumps({
        "resolution": f"{width}x{height}",
        "opencv_version": cv2.__version__,
        "phases_tested": len(PHASES),
        "numpy_full_effect_median_ms": round(float(np.median(numpy_times)), 2),
        "opencv_full_effect_median_ms": round(float(np.median(cv_times)), 2),
        "full_effect_speedup": round(float(np.median(numpy_times) / np.median(cv_times)), 2),
        "max_mae_across_phases": round(max(x[0] for x in errors), 9),
        "max_pixel_error_across_phases": round(max(x[1] for x in errors), 9),
        "temporal_delta_difference": round(float(np.mean(np.abs(np.array(numpy_temporal) - np.array(cv_temporal)))), 9),
        "all_outputs_finite": bool(all(np.isfinite(v).all() for v in list(numpy_frames.values()) + list(cv_frames.values()))),
    }))


def main():
    import cv2
    print("AI MEDIA LAB V2 — FULL TURBULENCE OPENCV VALIDATION")
    print("Synthetic frames only; production warp is not modified.")
    print(f"OpenCV {cv2.__version__}; {REPEATS} timing runs per phase/backend.")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
