"""Deep Glow optimization microbenchmarks; production implementation is untouched.

Compares current output against:
1) allocation-reduced in-place NumPy tint,
2) OpenCV final resize followed by in-place tint,
3) OpenCV final resize with a fused allocation-conscious resize+tint path.

Synthetic frames only. Reports median timing and numerical differences.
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


def median_ms(fn):
    import numpy as np
    fn()
    samples = []
    output = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        output = fn()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples)), output


def make_rgb(width, height):
    import numpy as np
    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * 0.8
    rgb[..., 1] = y / max(1, height - 1) * 0.75
    rgb[..., 2] = 0.18 + 0.25 * np.sin(x / 23) * np.cos(y / 19)
    rgb[height // 5:4 * height // 5, width // 5:4 * width // 5] += (0.25, 0.2, 0.15)
    return rgb.clip(0, 1)


def tint_optimized_inplace(a, color, gain):
    import numpy as np
    out = np.empty((*a.shape, 3), dtype=np.float32)
    np.multiply(a[..., None], np.asarray(color, dtype=np.float32), out=out)
    np.multiply(out, np.float32(gain), out=out)
    np.clip(out, 0, 1, out=out)
    return out


def glow_components(rgb, threshold, radius):
    import effects.deep_glow as module
    h, w = rgb.shape[:2]
    a = module.pool(module.bright(rgb, threshold))
    r = max(1, round(h * radius / 2))
    medium = module.pool(a)
    wide = module.pool(module.pool(medium))
    halo = (
        .40 * module.blur(a, r)
        + .35 * module.resize(module.blur(medium, r), a.shape)
        + .25 * module.resize(module.blur(wide, r), a.shape)
    )
    return halo


def cv_resize_float(a, target_shape, cv2):
    h, w = target_shape
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


def run_size(label, width, height):
    import numpy as np
    import cv2
    import effects
    import effects.deep_glow as module

    rgb = make_rgb(width, height)
    threshold, radius, gain, color = .48, .012, 1.0, (1, .68, .34)

    baseline_ms, baseline = median_ms(
        lambda: module.glow(rgb, threshold=threshold, radius=radius, gain=gain, color=color)
    )

    halo_ms, halo = median_ms(lambda: glow_components(rgb, threshold, radius))

    tint_only_ms, tint_only = median_ms(lambda: module.tint(halo, color, gain))
    optimized_tint_ms, optimized_tint_out = median_ms(lambda: tint_optimized_inplace(halo, color, gain))

    cv_final_ms, cv_final = median_ms(
        lambda: tint_optimized_inplace(cv_resize_float(halo, (height, width), cv2), color, gain)
    )

    # Compare OpenCV's resize+tint against the original custom resize+tint output.
    def current_resize_tint():
        return module.tint(module.resize(halo, (height, width)), color, gain)

    current_resize_ms, current_resize = median_ms(current_resize_tint)

    def errors(candidate, reference=baseline):
        delta = np.abs(candidate - reference)
        return {
            "mae": round(float(delta.mean()), 9),
            "max_abs_error": round(float(delta.max()), 9),
        }

    print(json.dumps({
        "resolution": f"{width}x{height}",
        "baseline_full_glow_ms": round(baseline_ms, 2),
        "halo_generation_ms": round(halo_ms, 2),
        "current_tint_only_ms": round(tint_only_ms, 2),
        "optimized_tint_only_ms": round(optimized_tint_ms, 2),
        "current_final_resize_plus_tint_ms": round(current_resize_ms, 2),
        "opencv_final_resize_plus_optimized_tint_ms": round(cv_final_ms, 2),
        "optimized_tint_error_vs_current_tint": errors(optimized_tint_out, tint_only),
        "opencv_resize_pipeline_error_vs_current_resize_tint": errors(cv_final, current_resize),
        "opencv_resize_pipeline_error_vs_baseline": errors(cv_final),
        "all_finite": bool(np.isfinite(baseline).all() and np.isfinite(optimized_tint_out).all() and np.isfinite(cv_final).all()),
    }))


def main():
    print("AI MEDIA LAB V2 — DEEP GLOW OPTIMIZATION EXPERIMENT")
    print("Synthetic frames only; production Deep Glow is unchanged.")
    print(f"One warm-up + {REPEATS} measured runs per variant.")
    print(f"OpenCV {__import__('cv2').__version__}")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("DEEP GLOW EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
