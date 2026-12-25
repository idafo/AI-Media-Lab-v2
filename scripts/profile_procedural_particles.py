"""Stage profiler for Procedural Particles. Synthetic frames only; production effect is untouched."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 7
STAGES = ("stroke", "blur", "pool", "resize", "tint")
STAGE_FUNCTIONS = {"stroke": "stroke", "blur": "blur", "pool": "pool",
                   "resize": "_resize_halo", "tint": "tint"}


def profile_size(width, height):
    import numpy as np
    import effects
    import effects.procedural_particles as module

    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * .55
    rgb[..., 1] = y / max(1, height - 1) * .45
    rgb[..., 2] = .15 + .2 * np.sin(x / 21) * np.cos(y / 17)
    rgb.clip(0, 1, out=rgb)

    originals = {stage: getattr(module, function) for stage, function in STAGE_FUNCTIONS.items()}
    samples = []

    def run_once():
        totals = {name: 0.0 for name in STAGES}
        counts = {name: 0 for name in STAGES}

        def make_wrapper(stage, fn):
            def wrapped(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    totals[stage] += time.perf_counter() - start
                    counts[stage] += 1
            return wrapped

        for name in STAGES:
            setattr(module, STAGE_FUNCTIONS[name], make_wrapper(name, originals[name]))

        start = time.perf_counter()
        try:
            output = module.sparks(
                rgb, time=.4, source=(.5, .7), velocity=(.25, -.48),
                gravity=.55, spread=.28, lifetime=.72, count=55,
                seed=10, color=(1, .43, .07), gain=1, size=.0015,
            )
        finally:
            total = time.perf_counter() - start
            for name in STAGES:
                setattr(module, STAGE_FUNCTIONS[name], originals[name])

        if output.shape != rgb.shape or not np.isfinite(output).all():
            raise RuntimeError("procedural_particles returned invalid output")

        stage_ms = {name: totals[name] * 1000 for name in STAGES}
        stage_ms["other"] = max(0.0, total * 1000 - sum(stage_ms.values()))
        return {"total": total * 1000, "stages": stage_ms, "counts": counts}

    run_once()
    for _ in range(REPEATS):
        samples.append(run_once())

    medians = {
        key: round(float(np.median([s["stages"][key] for s in samples])), 2)
        for key in (*STAGES, "other")
    }
    return {
        "effect": "procedural_particles",
        "resolution": f"{width}x{height}",
        "runs": REPEATS,
        "total_median_ms": round(float(np.median([s["total"] for s in samples])), 2),
        "stage_medians_ms": medians,
        "calls_per_run": {
            key: int(np.median([s["counts"][key] for s in samples]))
            for key in STAGES
        },
        "sum_stage_medians_ms": round(sum(medians.values()), 2),
    }


def main():
    print("AI MEDIA LAB V2 — PROCEDURAL PARTICLES STAGE PROFILE")
    print("Synthetic frames only; production algorithm is not modified.")
    print(f"One warm-up + {REPEATS} measured runs per resolution.")
    for label, (width, height) in SIZES.items():
        print(json.dumps(profile_size(width, height)))
    print("PARTICLES PROFILE COMPLETE")


if __name__ == "__main__":
    main()
