"""Render a synthetic Manga FX action beat for visual review.

This is a graphics integration demo only: no user footage, model inference,
package installation, or production render pipeline changes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import effects  # noqa: F401
from engine.graph import compose

W, H = 640, 360
FRAMES = 12


def draw_scene(t: float):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    y, x = np.mgrid[0:H, 0:W]
    # Deep ink-blue panel with a restrained radial light behind the action.
    glow = np.exp(-(((x - 250) / 270) ** 2 + ((y - 190) / 220) ** 2))
    frame[..., 0] = np.clip(7 + 17 * glow, 0, 255)
    frame[..., 1] = np.clip(8 + 14 * glow, 0, 255)
    frame[..., 2] = np.clip(18 + 34 * glow, 0, 255)

    # Manga speed lines radiate from the impact point, leaving the character readable.
    impact = (455, int(160 + 18 * np.sin(t * np.pi)))
    for i in range(54):
        angle = (i / 54) * 2 * np.pi
        inner = 42 + (i % 5) * 8
        outer = 180 + (i % 7) * 18
        p1 = (int(impact[0] + np.cos(angle) * inner), int(impact[1] + np.sin(angle) * inner))
        p2 = (int(impact[0] + np.cos(angle) * outer), int(impact[1] + np.sin(angle) * outer))
        color = (28, 38, 62) if i % 3 else (48, 54, 83)
        cv2.line(frame, p1, p2, color, 1, cv2.LINE_AA)

    # Character silhouette: deliberately graphic and anonymous, not a traced character.
    subject = np.zeros((H, W), dtype=np.float32)
    shift = int(10 * np.sin(t * np.pi))
    # Hair / head
    cv2.ellipse(subject, (205 + shift, 91), (37, 43), -12, 0, 360, 1, -1, cv2.LINE_AA)
    # Torso, coat tails, legs and a forward striking arm
    cv2.fillPoly(subject, [np.array([
        [177+shift, 126], [229+shift, 120], [260+shift, 205],
        [224+shift, 245], [165+shift, 211], [153+shift, 155]
    ], np.int32)], 1, cv2.LINE_AA)
    cv2.fillPoly(subject, [np.array([
        [170+shift, 195], [205+shift, 214], [174+shift, 316],
        [139+shift, 320], [151+shift, 251]
    ], np.int32)], 1, cv2.LINE_AA)
    cv2.fillPoly(subject, [np.array([
        [213+shift, 207], [249+shift, 204], [286+shift, 302],
        [259+shift, 321], [224+shift, 255]
    ], np.int32)], 1, cv2.LINE_AA)
    cv2.line(subject, (219+shift, 151), (323, 130), 1, 25, cv2.LINE_AA)
    # Hand / weapon grip
    cv2.circle(subject, (322, 130), 13, 1, -1, cv2.LINE_AA)

    # Ink the silhouette and add sparse white rim hatching.
    frame[subject > 0] = (5, 7, 13)
    for k in range(11):
        yy = 145 + k * 8
        cv2.line(frame, (169 + shift, yy), (188 + shift, yy + 13), (105, 117, 143), 1, cv2.LINE_AA)
    cv2.ellipse(frame, (205 + shift, 91), (37, 43), -12, 205, 315, (178, 191, 216), 2, cv2.LINE_AA)
    cv2.line(frame, (188 + shift, 91), (217 + shift, 88), (190, 202, 223), 2, cv2.LINE_AA)

    # Long slash with a bright core, slightly animated across the impact.
    slash_shift = int(18 * np.sin(t * np.pi))
    slash_a = (303, 147 - slash_shift)
    slash_b = (555, 49 + slash_shift)
    cv2.line(frame, slash_a, slash_b, (75, 157, 220), 8, cv2.LINE_AA)
    cv2.line(frame, slash_a, slash_b, (205, 232, 255), 2, cv2.LINE_AA)

    # Manga impact burst, halftone-like dots and panel frame.
    cv2.circle(frame, impact, int(20 + 48 * t), (105, 155, 207), 2, cv2.LINE_AA)
    for i in range(18):
        a = i * 2 * np.pi / 18
        p1 = (int(impact[0] + np.cos(a) * 15), int(impact[1] + np.sin(a) * 15))
        p2 = (int(impact[0] + np.cos(a) * (38 + 18 * t)), int(impact[1] + np.sin(a) * (38 + 18 * t)))
        cv2.line(frame, p1, p2, (190, 211, 238), 2 if i % 3 == 0 else 1, cv2.LINE_AA)
    for yy in range(20, 105, 9):
        for xx in range(405, 470, 9):
            if ((xx + yy) // 9) % 2 == 0:
                cv2.circle(frame, (xx, yy), 1, (52, 62, 89), -1)

    # Panel border and small editorial caption.
    cv2.rectangle(frame, (5, 5), (W - 6, H - 6), (164, 177, 205), 2)
    cv2.putText(frame, "IMPACT / FRAME STUDY", (18, 337),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (185, 198, 220), 1, cv2.LINE_AA)

    return frame, subject, impact


def graph_for(t: float, impact):
    cx, cy = impact[0] / (W - 1), impact[1] / (H - 1)
    return {"nodes": [
        {"effect": "turbulent_displacement", "opacity": .34, "mask": "subject",
         "params": {"phase": t * 2 * np.pi, "scale": 5, "strength": .0012, "seed": 21}},
        {"effect": "shockwave", "opacity": .78, "mask": "full",
         "params": {"center": (cx, cy), "radius": .10 + .34 * t, "width": .055, "strength": .012}},
        {"effect": "deep_glow", "mode": "screen", "opacity": .88, "mask": "subject",
         "params": {"threshold": .20, "radius": .014, "gain": 1.18, "color": (.42, .68, 1.0)}},
        {"effect": "saber", "mode": "screen", "opacity": .85, "mask": "full",
         "params": {"path": ((.47, .40 - .05*t), (.87, .14 + .05*t)), "width": .005,
                    "gain": 1.0, "color": (.55, .82, 1.0), "halo": .018}},
        {"effect": "energy_trails", "mode": "screen", "opacity": .82, "mask": "full",
         "params": {"path": ((.47, .40), (.66, .31), (.87, .14)), "progress": .28 + .70*t,
                    "tail": .42, "width": .006, "gain": .85, "color": (.30, .65, 1.0)}},
        {"effect": "procedural_particles", "mode": "screen", "opacity": .72, "mask": "full",
         "params": {"time": .10 + .78*t, "source": (cx, cy), "velocity": (.15, -.32),
                    "gravity": .18, "spread": .52, "lifetime": .86, "count": 52,
                    "seed": 31, "color": (1.0, .48, .18), "gain": .85, "size": .0018}},
        {"effect": "optical_flares", "mode": "screen", "opacity": .28, "mask": "full",
         "params": {"source": (cx, cy), "size": .075, "gain": .55, "ghosts": .12,
                    "color": (.55, .76, 1.0)}},
    ]}


def main():
    rendered, durations, deltas = [], [], []
    previous = None
    for i in range(FRAMES):
        t = i / (FRAMES - 1)
        base, subject, impact = draw_scene(t)
        start = time.perf_counter()
        out = compose(base, graph_for(t, impact), t,
                      masks={"subject": subject, "full": np.ones((H, W), np.float32)})
        durations.append((time.perf_counter() - start) * 1000)
        if out.shape != (H, W, 3) or out.dtype != np.uint8 or not np.isfinite(out).all():
            raise RuntimeError(f"invalid composed frame {i}")
        if previous is not None:
            deltas.append(float(np.mean(np.abs(out.astype(np.float32) - previous))))
        previous = out.copy()
        cv2.putText(out, f"MANGA FX ACTION TEST  {i+1:02d}/{FRAMES}",
                    (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 244, 252), 1, cv2.LINE_AA)
        rendered.append(out)

    rows = [np.hstack(rendered[i:i+4]) for i in range(0, FRAMES, 4)]
    sheet = np.vstack(rows)
    preview = "/content/manga_fx_action_preview.png"
    if not cv2.imwrite(preview, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("could not write contact sheet")

    video_path = "/content/manga_fx_action_preview.mp4"
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 12, (W, H))
    video_ok = writer.isOpened()
    if video_ok:
        for frame in rendered:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    print(json.dumps({
        "status": "PASS",
        "source": "synthetic_graphic_scene_only",
        "frames": FRAMES,
        "effects": ["turbulent_displacement", "shockwave", "deep_glow", "saber",
                    "energy_trails", "procedural_particles", "optical_flares"],
        "median_frame_ms": round(float(np.median(durations)), 2),
        "max_frame_ms": round(float(np.max(durations)), 2),
        "mean_temporal_delta": round(float(np.mean(deltas)), 3),
        "preview_png": preview,
        "preview_mp4": video_path if video_ok else None,
    }, indent=2))
    print("MANGA FX ACTION PREVIEW READY — inspect before using real footage.")


if __name__ == "__main__":
    main()
