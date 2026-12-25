"""Energy Trails optimization experiments. Synthetic frames only; production effect is untouched."""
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


def synthetic_rgb(width, height):
    import numpy as np
    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * .55
    rgb[..., 1] = y / max(1, height - 1) * .45
    rgb[..., 2] = .15 + .2 * np.sin(x / 21) * np.cos(y / 17)
    return rgb.clip(0, 1)


def candidate_trail(rgb, path, progress, tail, width, gain, color, use_cv, fused):
    import numpy as np
    import cv2
    import effects.energy_trails as module

    h, w = rgb.shape[:2]
    pts = np.asarray(path, "f") * [w - 1, h - 1]
    if len(pts) < 2 or tail <= 0 or width <= 0:
        raise ValueError("trail geometry")
    field = np.zeros((h, w), "f")
    times = np.linspace(max(0, progress - tail), min(1, progress), 25)
    if times[-1] > times[0]:
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        line = np.stack([np.interp(times * dist[-1], dist, p) for p in pts.T], 1)
        for i, (a, b) in enumerate(zip(line, line[1:])):
            power = 1 - (progress - times[i + 1]) / tail
            module.stroke(field, a, b, max(.5, width * h * power), power)

    halo_small = module.blur(module.pool(field), max(1, round(width * h)))
    if use_cv:
        halo = cv2.resize(halo_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        halo = module.resize(halo_small, field.shape)

    if fused:
        # field is a private per-call buffer; accumulate halo in place to avoid field+halo allocation.
        np.add(field, halo, out=field)
        out = np.empty((h, w, 3), dtype=np.float32)
        np.multiply(field[..., None], np.asarray(color, dtype=np.float32), out=out)
        np.multiply(out, np.float32(gain), out=out)
        np.clip(out, 0, 1, out=out)
        return out
    return module.tint(field + halo, color, gain)


def run_size(label, width, height):
    import numpy as np
    import cv2
    import effects.energy_trails as module

    rgb = synthetic_rgb(width, height)
    kwargs = dict(path=((.2, .6), (.5, .4), (.8, .5)), progress=.72, tail=.32, width=.004, gain=.9, color=(.32, .7, 1))
    baseline_ms, baseline = median_ms(lambda: module.trail(rgb, **kwargs))

    variants = {}
    for name, use_cv, fused in (
        ("numpy_resize_current_composition", False, False),
        ("opencv_resize_current_composition", True, False),
        ("numpy_resize_fused_composition", False, True),
        ("opencv_resize_fused_composition", True, True),
    ):
        elapsed, output = median_ms(lambda: candidate_trail(rgb, use_cv=use_cv, fused=fused, **kwargs))
        delta = np.abs(output - baseline)
        variants[name] = {
            "median_ms": round(elapsed, 2),
            "speedup_vs_baseline": round(baseline_ms / elapsed, 3),
            "mae": round(float(delta.mean()), 9),
            "max_abs_error": round(float(delta.max()), 9),
            "all_finite": bool(np.isfinite(output).all()),
        }

    print(json.dumps({
        "resolution": f"{width}x{height}",
        "baseline_median_ms": round(baseline_ms, 2),
        "variants": variants,
    }))


def main():
    print("AI MEDIA LAB V2 — ENERGY TRAILS OPTIMIZATION EXPERIMENT")
    print("Synthetic frames only; production Energy Trails is unchanged.")
    print(f"One warm-up + {REPEATS} measured runs per variant.")
    print(f"OpenCV {__import__('cv2').__version__}")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("ENERGY TRAILS EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
