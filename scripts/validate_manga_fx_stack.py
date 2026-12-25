"""Synthetic visual integration check for the Manga FX stack.

No source footage is opened. This creates a small contact sheet from synthetic
frames so the five core effects can be inspected together before any AMV render.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# When executed as "python scripts/<file>.py", Python places scripts/ rather
# than the repository root at sys.path[0]. Add the project root explicitly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

import effects  # noqa: F401 - register all effects
from engine.graph import compose


WIDTH, HEIGHT = 640, 360
FRAME_COUNT = 8


def make_scene(t: float):
    h, w = HEIGHT, WIDTH
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = x / max(1, w - 1), y / max(1, h - 1)

    # Dark cinematic background with a restrained warm/cool gradient.
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(8 + 18 * (1 - yn) + 10 * xn, 0, 255)
    rgb[..., 1] = np.clip(12 + 15 * (1 - yn), 0, 255)
    rgb[..., 2] = np.clip(24 + 42 * xn + 18 * (1 - yn), 0, 255)

    # Abstract action silhouette built from simple shapes, not a real character.
    head = ((xn - .50) / .075) ** 2 + ((yn - .27) / .105) ** 2 <= 1
    torso = ((xn - .50) / .105) ** 2 + ((yn - .57) / .24) ** 2 <= 1
    arm_a = ((xn - (.39 - .025 * np.sin(t * np.pi))) / .16) ** 2 + ((yn - .43) / .045) ** 2 <= 1
    arm_b = ((xn - (.62 + .025 * np.sin(t * np.pi))) / .16) ** 2 + ((yn - .48) / .045) ** 2 <= 1
    subject = head | torso | arm_a | arm_b

    # Hard-edged graphic highlights give glow and displacement something to act on.
    rgb[subject] = (205, 218, 235)
    core = ((xn - .50) / .035) ** 2 + ((yn - .48) / .12) ** 2 <= 1
    rgb[core] = (255, 190, 105)

    # A bright diagonal slash / energy source.
    slash_dist = np.abs(yn - (.82 - .68 * xn + .025 * np.sin(t * 2 * np.pi)))
    slash = (slash_dist < .006) & (xn > .16) & (xn < .84)
    rgb[slash] = (255, 235, 190)

    subject_mask = subject.astype(np.float32)
    full_mask = np.ones((h, w), dtype=np.float32)
    return rgb, subject_mask, full_mask


def make_graph(t: float):
    return {
        "nodes": [
            {
                "effect": "turbulent_displacement",
                "mode": "normal",
                "opacity": .42,
                "mask": "subject",
                "params": {
                    "phase": t * 2 * np.pi,
                    "scale": 5,
                    "strength": .0018,
                    "seed": 17,
                    "backend": "auto",
                },
            },
            {
                "effect": "shockwave",
                "mode": "normal",
                "opacity": .62,
                "mask": "full",
                "params": {
                    "center": (.5, .52),
                    "radius": .12 + .30 * t,
                    "width": .065,
                    "strength": .010,
                },
            },
            {
                "effect": "deep_glow",
                "mode": "screen",
                "opacity": .88,
                "mask": "subject",
                "params": {
                    "threshold": .30,
                    "radius": .012,
                    "gain": 1.15,
                    "color": (1.0, .72, .43),
                },
            },
            {
                "effect": "energy_trails",
                "mode": "screen",
                "opacity": .95,
                "mask": "full",
                "params": {
                    "path": ((.16, .82), (.48, .48), (.84, .18)),
                    "progress": .25 + .70 * t,
                    "tail": .34,
                    "width": .004,
                    "gain": 1.0,
                    "color": (.35, .72, 1.0),
                },
            },
            {
                "effect": "procedural_particles",
                "mode": "screen",
                "opacity": .90,
                "mask": "full",
                "params": {
                    "time": .12 + .72 * t,
                    "source": (.50, .64),
                    "velocity": (.30, -.50),
                    "gravity": .50,
                    "spread": .30,
                    "lifetime": .80,
                    "count": 42,
                    "seed": 29,
                    "color": (1.0, .48, .13),
                    "gain": .90,
                    "size": .0018,
                },
            },
        ]
    }


def main():
    frames = []
    timings = []
    previous = None
    temporal_deltas = []

    for index in range(FRAME_COUNT):
        t = index / (FRAME_COUNT - 1)
        rgb, subject_mask, full_mask = make_scene(t)
        start = time.perf_counter()
        out = compose(
            rgb,
            make_graph(t),
            t,
            masks={"subject": subject_mask, "full": full_mask},
        )
        timings.append((time.perf_counter() - start) * 1000)

        if out.shape != (HEIGHT, WIDTH, 3) or out.dtype != np.uint8:
            raise RuntimeError(f"invalid output contract at frame {index}: {out.shape} {out.dtype}")
        if not np.isfinite(out).all():
            raise RuntimeError(f"non-finite output at frame {index}")
        if previous is not None:
            temporal_deltas.append(float(np.mean(np.abs(out.astype(np.float32) - previous))))
        previous = out.copy()

        # Label the frame for the contact sheet.
        cv2.putText(out, f"MANGA FX STACK  |  {index + 1}/{FRAME_COUNT}",
                    (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 240, 250), 1, cv2.LINE_AA)
        frames.append(out)

    # Four columns by two rows, 2560x720 contact sheet.
    rows = [np.hstack(frames[i:i + 4]) for i in (0, 4)]
    sheet = np.vstack(rows)
    output_path = "/content/manga_fx_stack_preview.png"
    if not cv2.imwrite(output_path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("failed to write preview PNG")

    report = {
        "status": "PASS",
        "source": "synthetic_only",
        "effects": [
            "turbulent_displacement", "shockwave", "deep_glow",
            "energy_trails", "procedural_particles",
        ],
        "frames": FRAME_COUNT,
        "resolution_per_frame": f"{WIDTH}x{HEIGHT}",
        "output_contract": "uint8 HWC RGB, finite",
        "median_frame_ms": round(float(np.median(timings)), 2),
        "max_frame_ms": round(float(np.max(timings)), 2),
        "mean_temporal_delta": round(float(np.mean(temporal_deltas)), 3),
        "preview": output_path,
    }
    print(json.dumps(report, indent=2))
    print("VISUAL PREVIEW READY — inspect the contact sheet before any footage render.")


if __name__ == "__main__":
    main()
