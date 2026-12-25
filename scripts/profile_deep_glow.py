"""Stage profiler for deep_glow; synthetic frames only, no production edits."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 7
STAGES = ("bright", "pool", "blur", "resize", "tint")


def profile_size(width, height):
    import numpy as np
    import effects
    import effects.deep_glow as module

    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1) * 0.8
    image[..., 1] = y / max(1, height - 1) * 0.75
    image[..., 2] = 0.18 + 0.25 * np.sin(x / 23) * np.cos(y / 19)
    image[height // 5:4 * height // 5, width // 5:4 * width // 5] += (0.25, 0.2, 0.15)
    image.clip(0, 1, out=image)

    originals = {name: getattr(module, name) for name in STAGES}
    samples = []

    def run_once():
        totals = {name: 0.0 for name in STAGES}
        counts = {name: 0 for name in STAGES}
        wrappers = {}

        for name in STAGES:
            original = originals[name]

            def make_wrapper(stage_name, fn):
                def wrapped(*args, **kwargs):
                    start = time.perf_counter()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        totals[stage_name] += time.perf_counter() - start
                        counts[stage_name] += 1
                return wrapped

            wrappers[name] = make_wrapper(name, original)
            setattr(module, name, wrappers[name])

        start = time.perf_counter()
        try:
            output = module.glow(image, threshold=.48, radius=.012, gain=1.0, color=(1, .68, .34))
        finally:
            total = time.perf_counter() - start
            for name in STAGES:
                setattr(module, name, originals[name])

        if output.shape != image.shape or not np.isfinite(output).all():
            raise RuntimeError("deep_glow returned invalid output")

        stage_ms = {name: totals[name] * 1000 for name in STAGES}
        stage_ms["other"] = max(0.0, total * 1000 - sum(stage_ms.values()))
        return {"total": total * 1000, "stages": stage_ms, "counts": counts}

    run_once()  # warm-up
    for _ in range(REPEATS):
        samples.append(run_once())

    medians = {
        key: round(float(np.median([s["stages"][key] for s in samples])), 2)
        for key in (*STAGES, "other")
    }
    total_median = round(float(np.median([s["total"] for s in samples])), 2)
    median_counts = {
        key: int(np.median([s["counts"][key] for s in samples]))
        for key in STAGES
    }
    return {
        "effect": "deep_glow",
        "resolution": f"{width}x{height}",
        "runs": REPEATS,
        "total_median_ms": total_median,
        "stage_medians_ms": medians,
        "calls_per_run": median_counts,
        "sum_stage_medians_ms": round(sum(medians.values()), 2),
    }


def main():
    print("AI MEDIA LAB V2 — DEEP GLOW STAGE PROFILE")
    print("Synthetic frames only; production algorithm is not modified.")
    print(f"One warm-up + {REPEATS} measured runs per resolution.")
    for label, (width, height) in SIZES.items():
        print(json.dumps(profile_size(width, height)))
    print("PROFILE COMPLETE")


if __name__ == "__main__":
    main()
