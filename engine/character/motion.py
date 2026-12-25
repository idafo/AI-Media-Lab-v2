"""Deterministic pose animation using the existing scalar/vector key evaluator."""
from dataclasses import dataclass
import math
from engine.keys import evaluate
from .pose import Pose


@dataclass(frozen=True)
class MotionClip:
    duration: float
    angle_tracks: dict[str, dict]
    root_track: dict | None = None

    def __post_init__(self):
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("clip duration must be positive and finite")
        for track in self.angle_tracks.values():
            if not isinstance(track, dict) or "keys" not in track:
                raise ValueError("each angle track must contain keys")


def evaluate_pose(clip: MotionClip, time_seconds: float) -> Pose:
    if not math.isfinite(time_seconds):
        raise ValueError("time must be finite")
    t = min(max(float(time_seconds), 0.0), clip.duration)
    angles = {name: float(evaluate(track, t)) for name, track in clip.angle_tracks.items()}
    root = (0.0, 0.0) if clip.root_track is None else tuple(evaluate(clip.root_track, t))
    return Pose(angles=angles, root_offset=root)
