"""Procedural Particles optimization experiment. Synthetic frames only; production effect is untouched."""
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


def candidate(rgb, use_cv, fused, *, time_value=.4, source=(.5, .7),
              velocity=(.25, -.48), gravity=.55, spread=.28,
              lifetime=.72, count=55, seed=10, color=(1, .43, .07),
              gain=1, size=.0015):
    import numpy as np
    import cv2
    import effects.procedural_particles as module

    h, w = rgb.shape[:2]
    if lifetime <= 0 or count < 0 or size <= 0:
        raise ValueError("particle settings")
    rng = np.random.default_rng(round(seed))
    field = np.zeros((h, w), "f")
    for phase, vx, vy, r in rng.random((round(count), 4)):
        age = (time_value / lifetime + phase) % 1
        t = age * lifetime
        speed = np.array(velocity) + spread * (np.array([vx, vy]) * 2 - 1)
        pos = np.array(source) * [w, h] + h * (speed * t + [0, .5 * gravity * t * t])
        prev = pos - h * .018 * (speed + [0, gravity * t])
        module.stroke(field, prev, pos, max(.45, h * size * (.4 + r)), np.sin(np.pi * age) ** .7)

    small = module.pool(field)
    blurred = module.blur(small, max(1, round(size * h)))
    if use_cv:
        halo = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        halo = module.resize(blurred, field.shape)

    if fused:
        np.add(field, halo, out=field)
        return module.tint(field, color, gain)
    return module.tint(field + halo, color, gain)


def run_size(label, width, height):
    import numpy as np
    import effects.procedural_particles as module

    rgb = synthetic_rgb(width, height)
    kwargs = dict(time_value=.4, source=(.5, .7), velocity=(.25, -.48),
                  gravity=.55, spread=.28, lifetime=.72, count=55,
                  seed=10, color=(1, .43, .07), gain=1, size=.0015)

    baseline_ms, baseline = median_ms(lambda: module.sparks(
        rgb, time=kwargs["time_value"], source=kwargs["source"],
        velocity=kwargs["velocity"], gravity=kwargs["gravity"],
        spread=kwargs["spread"], lifetime=kwargs["lifetime"],
        count=kwargs["count"], seed=kwargs["seed"], color=kwargs["color"],
        gain=kwargs["gain"], size=kwargs["size"]))

    variants = {}
    for name, use_cv, fused in (
        ("numpy_resize_current_composition", False, False),
        ("opencv_resize_current_composition", True, False),
        ("numpy_resize_fused_composition", False, True),
        ("opencv_resize_fused_composition", True, True),
    ):
        elapsed, output = median_ms(lambda: candidate(
            rgb, use_cv=use_cv, fused=fused, **kwargs))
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
    print("AI MEDIA LAB V2 — PROCEDURAL PARTICLES OPTIMIZATION EXPERIMENT")
    print("Synthetic frames only; production Particles is unchanged.")
    print(f"One warm-up + {REPEATS} measured runs per variant.")
    print(f"OpenCV {__import__('cv2').__version__}")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("PARTICLES EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
