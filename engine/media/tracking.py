"""Model-agnostic tracking data structures and quality metrics.

This module deliberately does not know about anime, characters, colors, masks,
or any particular source resolution. Coordinates are expressed in the decoded
working-frame coordinate system; callers must store the scale back to source.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TrackWindowQuality:
    frame_count: int
    point_count: int
    visible_ratio: float
    surviving_points_ratio: float
    median_path_length_px: float
    p90_step_px: float
    median_step_px: float
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_grid_queries(width: int, height: int, grid_size: int = 20,
                      margin: float = 0.04) -> np.ndarray:
    """Create generic CoTracker queries [N,3] in (t,x,y) format.

    Points are spread over the whole image, not tied to an object or a preset
    rectangle. The caller can change grid density based on image dimensions.
    """
    if width < 16 or height < 16:
        raise ValueError("working frame must be at least 16x16")
    if grid_size < 2:
        raise ValueError("grid_size must be >= 2")
    if not 0 <= margin < 0.25:
        raise ValueError("margin must be in [0, 0.25)")
    xs = np.linspace(width * margin, width * (1.0 - margin), grid_size,
                     dtype=np.float32)
    ys = np.linspace(height * margin, height * (1.0 - margin), grid_size,
                     dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    t = np.zeros(xx.size, dtype=np.float32)
    return np.stack((t, xx.reshape(-1), yy.reshape(-1)), axis=1)


def summarize_tracks(tracks: np.ndarray, visibility: np.ndarray,
                     *, min_visible_ratio: float = 0.55) -> TrackWindowQuality:
    """Summarize one window.

    tracks must be [T,N,2], visibility [T,N]. CoTracker visibility may be
    boolean or floating point; values > 0.5 are treated as visible.
    """
    xy = np.asarray(tracks, dtype=np.float32)
    vis = np.asarray(visibility)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError("tracks must have shape [T,N,2]")
    if vis.shape != xy.shape[:2]:
        raise ValueError("visibility must have shape [T,N]")
    if xy.shape[0] < 2 or xy.shape[1] < 1:
        raise ValueError("at least two frames and one point are required")
    if not np.isfinite(xy).all():
        raise ValueError("tracks contain non-finite coordinates")
    if not 0 <= min_visible_ratio <= 1:
        raise ValueError("min_visible_ratio must be in [0,1]")

    visible = vis > 0.5
    visible_ratio = float(visible.mean())
    # A point survives if visible in at least half of the sampled frames.
    surviving = visible.mean(axis=0) >= 0.5
    surviving_ratio = float(surviving.mean())

    step_lengths = np.linalg.norm(xy[1:] - xy[:-1], axis=-1)
    valid_steps = visible[1:] & visible[:-1]
    observed_steps = step_lengths[valid_steps]
    path_lengths = np.zeros(xy.shape[1], dtype=np.float32)
    for point_idx in range(xy.shape[1]):
        pair_mask = valid_steps[:, point_idx]
        path_lengths[point_idx] = float(step_lengths[pair_mask, point_idx].sum())

    median_path = float(np.median(path_lengths[surviving])) if surviving.any() else 0.0
    median_step = float(np.median(observed_steps)) if observed_steps.size else 0.0
    p90_step = float(np.percentile(observed_steps, 90)) if observed_steps.size else 0.0
    valid = visible_ratio >= min_visible_ratio and surviving_ratio >= 0.35

    return TrackWindowQuality(
        frame_count=int(xy.shape[0]),
        point_count=int(xy.shape[1]),
        visible_ratio=visible_ratio,
        surviving_points_ratio=surviving_ratio,
        median_path_length_px=median_path,
        p90_step_px=p90_step,
        median_step_px=median_step,
        valid=bool(valid),
    )
