"""Manga FX action beat v2: anticipation -> slash -> impact -> follow-through.

Synthetic artwork only. This is a visual integration test, not a production
footage pipeline and it does not alter any production effect implementation.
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

W, H, FPS, FRAMES = 640, 360, 60, 180
OUT_DIR = Path("/content")


def smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def phase_values(t):
    anticipation = 1.0 - smooth(.12, .38, t)
    swing = smooth(.20, .48, t) * (1.0 - smooth(.52, .78, t))
    impact = np.exp(-0.5 * ((t - .61) / .095) ** 2)
    follow = smooth(.60, .90, t)
    return anticipation, swing, impact, follow


def draw_scene(t):
    anticipation, swing, impact, follow = phase_values(t)
    frame = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    radial = np.exp(-(((xx - 390) / 300) ** 2 + ((yy - 180) / 240) ** 2))
    frame[..., 0] = np.clip(5 + 13 * radial, 0, 255)
    frame[..., 1] = np.clip(7 + 15 * radial, 0, 255)
    frame[..., 2] = np.clip(16 + 34 * radial, 0, 255)

    # The camera begins locked, then punches and settles around the impact.
    shake = impact * 7.0 * np.sin(t * 115.0)
    cam_x, cam_y = int(shake), int(-shake * .55)
    cx, cy = 432 + cam_x, 166 + cam_y

    # Background manga speed lines become denser during the strike.
    for i in range(72):
        a = i * (2 * np.pi / 72)
        inner = 28 + (i % 6) * 8
        outer = 175 + (i % 7) * 20
        p1 = (int(cx + np.cos(a) * inner), int(cy + np.sin(a) * inner))
        p2 = (int(cx + np.cos(a) * outer), int(cy + np.sin(a) * outer))
        c = (24, 31, 52) if i % 4 else (48, 57, 82)
        cv2.line(frame, p1, p2, c, 1, cv2.LINE_AA)

    # Three visibly different body poses across the action.
    lean = int(-13 * anticipation + 12 * swing + 4 * follow)
    body_x = 188 + int(13 * swing - 5 * follow) + cam_x
    body_y = 0 + cam_y
    head = (body_x + lean, 91 + int(4 * anticipation - 3 * swing) + body_y)
    torso = np.array([
        [body_x - 27, 128], [body_x + 24, 121],
        [body_x + 51 + int(10*swing), 205],
        [body_x + 16, 242], [body_x - 43, 210],
        [body_x - 50, 158]
    ], np.int32)
    torso[:, 1] += body_y

    subject = np.zeros((H, W), np.float32)
    cv2.ellipse(subject, head, (36, 42), -10, 0, 360, 1, -1, cv2.LINE_AA)
    cv2.fillPoly(subject, [torso], 1, cv2.LINE_AA)

    # Legs counterbalance the torso; the stance widens through the follow-through.
    left_leg = np.array([
        [body_x-38, 202], [body_x-3, 215],
        [body_x-25-int(8*follow), 319], [body_x-62, 322],
        [body_x-55, 252]
    ], np.int32)
    right_leg = np.array([
        [body_x+7, 211], [body_x+42, 204],
        [body_x+76+int(15*follow), 300], [body_x+48, 323],
        [body_x+18, 258]
    ], np.int32)
    left_leg[:, 1] += body_y
    right_leg[:, 1] += body_y
    cv2.fillPoly(subject, [left_leg, right_leg], 1, cv2.LINE_AA)

    # Weapon arm travels from a guarded pose to a full extension.
    shoulder = (body_x + 22, 151 + body_y)
    hand_start = (body_x + 3, 164 + body_y)
    hand_end = (body_x + 139, 112 + body_y)
    arm_u = smooth(.16, .55, t)
    hand = (
        int(hand_start[0] * (1-arm_u) + hand_end[0] * arm_u),
        int(hand_start[1] * (1-arm_u) + hand_end[1] * arm_u)
    )
    cv2.line(subject, shoulder, hand, 1, 24, cv2.LINE_AA)
    cv2.circle(subject, hand, 12, 1, -1, cv2.LINE_AA)

    # Ink silhouette, facial glint and coat hatching.
    frame[subject > 0] = (4, 6, 12)
    cv2.ellipse(frame, head, (36, 42), -10, 205, 318, (177, 194, 221), 2, cv2.LINE_AA)
    cv2.line(frame, (head[0]-12, head[1]-1), (head[0]+12, head[1]-4),
             (220, 232, 247), 2, cv2.LINE_AA)
    for k in range(10):
        y = 145 + k * 8 + body_y
        cv2.line(frame, (body_x-28, y), (body_x-10, y+12),
                 (112, 128, 153), 1, cv2.LINE_AA)

    # Slash geometry grows from a short preparatory glint into a long diagonal cut.
    slash_alpha = np.clip(swing + .35 * impact + .55 * follow, 0, 1)
    tip = (int(hand[0] + 170 * slash_alpha), int(hand[1] - 88 * slash_alpha))
    if slash_alpha > .035:
        cv2.line(frame, hand, tip, (62, 143, 222), max(1, int(10*slash_alpha)), cv2.LINE_AA)
        cv2.line(frame, hand, tip, (196, 232, 255), max(1, int(2*slash_alpha)), cv2.LINE_AA)

    # Impact ring is born at contact, expands, then breaks into fragments.
    ring_r = int(10 + 94 * smooth(.48, .72, t))
    if t > .47:
        cv2.circle(frame, (cx, cy), ring_r, (165, 205, 241), max(1, int(3*(1-follow))), cv2.LINE_AA)
        for i in range(22):
            a = i * 2*np.pi/22
            r0, r1 = ring_r*.72, ring_r*(1.12 + .15*np.sin(i*3))
            p1 = (int(cx+np.cos(a)*r0), int(cy+np.sin(a)*r0))
            p2 = (int(cx+np.cos(a)*r1), int(cy+np.sin(a)*r1))
            cv2.line(frame, p1, p2, (190, 218, 246), 2 if i%3 == 0 else 1, cv2.LINE_AA)

    # Panel framing, screentone patch and action lettering.
    for y in range(18, 116, 8):
        for x in range(500, 612, 8):
            if (x//8 + y//8) % 2 == 0:
                cv2.circle(frame, (x, y), 1, (46, 55, 79), -1)
    cv2.rectangle(frame, (5, 5), (W-6, H-6), (158, 177, 208), 2)
    if .48 < t < .76:
        cv2.putText(frame, "KRAK!", (410, 75), cv2.FONT_HERSHEY_DUPLEX,
                    .9, (208, 226, 249), 2, cv2.LINE_AA)
    labels = ["ANTICIPATION", "SLASH", "IMPACT", "FOLLOW-THROUGH"]
    idx = min(3, int(t * 4))
    cv2.putText(frame, labels[idx], (18, 337), cv2.FONT_HERSHEY_SIMPLEX,
                .46, (190, 204, 226), 1, cv2.LINE_AA)
    return frame, subject, hand, tip, (cx, cy), impact


def graph_for(t, subject, hand, tip, impact_center, impact):
    cx, cy = impact_center
    slash_path = (
        (hand[0]/(W-1), hand[1]/(H-1)),
        (tip[0]/(W-1), tip[1]/(H-1))
    )
    ring_strength = .015 * impact
    return {"nodes": [
        {"effect": "turbulent_displacement", "mode": "normal",
         "opacity": .55 * impact, "mask": "subject",
         "params": {"phase": t*9, "scale": 7, "strength": .0022, "seed": 21}},
        {"effect": "shockwave", "mode": "normal", "opacity": .92 * impact,
         "params": {"center": (cx/(W-1), cy/(H-1)),
                    "radius": .10 + .42*smooth(.48,.85,t),
                    "width": .045, "strength": ring_strength}},
        {"effect": "deep_glow", "mode": "screen", "opacity": .9,
         "mask": "subject",
         "params": {"threshold": .16, "radius": .016, "gain": 1.25,
                    "color": (.46,.70,1.0)}},
        {"effect": "saber", "mode": "screen", "opacity": .95 * np.clip(.25+impact+smooth(.65,.9,t),0,1),
         "params": {"path": slash_path, "width": .006, "gain": 1.15,
                    "color": (.52,.82,1.0), "halo": .02}},
        {"effect": "energy_trails", "mode": "screen", "opacity": .95,
         "params": {"path": (slash_path[0], ((slash_path[0][0]+slash_path[1][0])/2,
                                              (slash_path[0][1]+slash_path[1][1])/2),
                              slash_path[1]),
                    "progress": .25 + .72*smooth(.20,.70,t), "tail": .52,
                    "width": .008, "gain": 1.05, "color": (.30,.66,1.0)}},
        {"effect": "procedural_particles", "mode": "screen", "opacity": .95,
         "params": {"time": .04 + .90*t, "source": (cx/(W-1),cy/(H-1)),
                    "velocity": (.15,-.34), "gravity": .12, "spread": .72,
                    "lifetime": .92, "count": 86, "seed": 31,
                    "color": (1.0,.48,.18), "gain": 1.05, "size": .0022}},
        {"effect": "optical_flares", "mode": "screen", "opacity": .48*impact,
         "params": {"source": (cx/(W-1),cy/(H-1)), "size": .09,
                    "gain": .7, "ghosts": .16, "color": (.58,.78,1.0)}},
    ]}


def main():
    frames, frame_ms, diffs = [], [], []
    previous = None
    for i in range(FRAMES):
        t = i/(FRAMES-1)
        base, subject, hand, tip, center, impact = draw_scene(t)
        start = time.perf_counter()
        out = compose(base, graph_for(t, subject, hand, tip, center, impact), t,
                      masks={"subject": subject})
        frame_ms.append((time.perf_counter()-start)*1000)
        if out.shape != (H,W,3) or out.dtype != np.uint8 or not np.isfinite(out).all():
            raise RuntimeError(f"invalid output frame {i}")
        if previous is not None:
            diffs.append(float(np.mean(np.abs(out.astype(np.float32)-previous))))
        previous = out.copy()
        cv2.putText(out, f"ACTION V3  {i+1:03d}/{FRAMES}", (18,28),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (240,245,255), 1, cv2.LINE_AA)
        frames.append(out)

    thumb_w, thumb_h, cols = 256, 144, 10
    thumbs = [cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA) for frame in frames]
    rows = [np.hstack(thumbs[i:i+cols]) for i in range(0, len(thumbs), cols)]
    sheet = np.vstack(rows)
    png = str(OUT_DIR/"manga_fx_action_v3_contact.png")
    if not cv2.imwrite(png, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("contact sheet write failed")

    mp4 = str(OUT_DIR/"manga_fx_action_v3_60fps.mp4")
    writer = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W,H))
    if not writer.isOpened():
        raise RuntimeError("MP4 writer could not be opened")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    print(json.dumps({
        "status": "PASS", "frames": FRAMES, "fps": FPS, "duration_seconds": round(FRAMES/FPS, 2),
        "sequence": ["anticipation", "slash", "impact", "follow-through"],
        "effects": ["turbulent_displacement", "shockwave", "deep_glow", "saber",
                    "energy_trails", "procedural_particles", "optical_flares"],
        "median_frame_ms": round(float(np.median(frame_ms)),2),
        "max_frame_ms": round(float(np.max(frame_ms)),2),
        "mean_temporal_delta": round(float(np.mean(diffs)),3),
        "contact_sheet": png, "video": mp4
    }, indent=2))
    print("ACTION V3 READY — 180 frames at 60 fps; inspect contact sheet and MP4 before production integration.")


if __name__ == "__main__":
    main()
