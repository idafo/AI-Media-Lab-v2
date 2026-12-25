"""Stage profiler for Energy Trails. Synthetic frames only; production effect is untouched."""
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


def profile_size(width, height):
    import numpy as np
    import effects
    import effects.energy_trails as module

    y, x = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = x / max(1, width - 1) * .55
    rgb[..., 1] = y / max(1, height - 1) * .45
    rgb[..., 2] = .15 + .2 * np.sin(x / 21) * np.cos(y / 17)
    rgb.clip(0, 1, out=rgb)

    originals = {name: getattr(module, name) for name in STAGES}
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
            setattr(module, name, make_wrapper(name, originals[name]))

        start = time.perf_counter()
        try:
            output = module.trail(rgb, progress=.72, tail=.32, width=.004, gain=.9)
        finally:
            total = time.perf_counter() - start
            for name in STAGES:
                setattr(module, name, originals[name])

        if output.shape != rgb.shape or not np.isfinite(output).all():
            raise RuntimeError("energy_trails returned invalid output")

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
        "effect": "energy_trails",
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
    print("AI MEDIA LAB V2 — ENERGY TRAILS STAGE PROFILE")
    print("Synthetic frames only; production algorithm is not modified.")
    print(f"One warm-up + {REPEATS} measured runs per resolution.")
    for label, (width, height) in SIZES.items():
        print(json.dumps(profile_size(width, height)))
    print("PROFILE COMPLETE")


if __name__ == "__main__":
    main()
