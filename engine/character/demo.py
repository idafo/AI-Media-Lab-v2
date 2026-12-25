"""Deterministic starter character and animation manifest for Blender preview."""
import math
from .skeleton import Bone, Skeleton
from .pose import Pose
from .blender_bridge import rig_manifest


def build_demo_character():
    """Create a simple 2D humanoid rig in normalized coordinates."""
    skeleton = Skeleton([
        Bone("root", None, 0.0, math.pi / 2),
        Bone("torso", "root", 0.72, 0.0),
        Bone("neck", "torso", 0.12, 0.0),
        Bone("head", "neck", 0.20, 0.0),
        Bone("left_shoulder", "torso", 0.18, math.radians(90)),
        Bone("left_upper_arm", "left_shoulder", 0.38, math.radians(-30)),
        Bone("left_forearm", "left_upper_arm", 0.34, math.radians(-18)),
        Bone("right_shoulder", "torso", 0.18, math.radians(-90)),
        Bone("right_upper_arm", "right_shoulder", 0.38, math.radians(30)),
        Bone("right_forearm", "right_upper_arm", 0.34, math.radians(-18)),
        Bone("left_thigh", "root", 0.43, math.radians(165)),
        Bone("left_shin", "left_thigh", 0.42, math.radians(12)),
        Bone("right_thigh", "root", 0.43, math.radians(195)),
        Bone("right_shin", "right_thigh", 0.42, math.radians(-12)),
    ], root_position=(0.0, 0.0))
    return skeleton


def build_demo_animation(fps=24, duration_seconds=2.0):
    """Return a versioned, JSON-compatible looping idle/wave animation."""
    if not isinstance(fps, int) or fps < 1:
        raise ValueError("fps must be a positive integer")
    if not math.isfinite(float(duration_seconds)) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive and finite")
    skeleton = build_demo_character()
    frame_count = max(1, int(round(fps * duration_seconds)))
    frames = []
    for frame in range(frame_count + 1):
        t = frame / frame_count
        # Treat the duplicated terminal frame as phase zero. Trigonometric
        # functions at 2*pi can leave tiny residuals (e.g. 1e-17), which
        # break exact manifest loop-closure checks and can cause a seam.
        phase_t = 0.0 if frame == frame_count else t
        wave = math.sin(2.0 * math.pi * phase_t)
        breathe = math.sin(2.0 * math.pi * phase_t)
        pose = Pose(angles={
            "torso": 0.025 * breathe,
            "neck": -0.015 * breathe,
            "left_shoulder": 0.0,
            "left_upper_arm": 0.0,
            "left_forearm": 0.0,
            "right_shoulder": 0.0,
            "right_upper_arm": -0.10 + 0.06 * wave,
            "right_forearm": 0.10 + 0.42 * max(0.0, math.sin(math.pi * phase_t)),
            "left_thigh": 0.025 * wave,
            "right_thigh": -0.025 * wave,
            "left_shin": 0.0,
            "right_shin": 0.0,
        })
        solved = rig_manifest(skeleton, pose, t)
        frames.append({
            "frame": frame + 1,
            "time_seconds": t,
            "root_offset": list(pose.root_offset),
            "angles": dict(pose.angles),
            "bones": solved["bones"],
        })
    return {
        "schema": "ai-media-lab.character-animation.v1",
        "fps": fps,
        "duration_seconds": float(duration_seconds),
        "coordinate_system": "normalized_2d_x_right_y_up",
        "skeleton": rig_manifest(skeleton, Pose(), 0.0)["bones"],
        "frames": frames,
    }
