"""Coarse camera-vs-local motion cues using optional OpenCV dense optical flow.

These are geometric proxies, not semantic action labels. Global median flow is
used as a rough camera-motion estimate; residual flow estimates local motion.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class MotionAnalysis:
    sample_rate: float
    sample_times: tuple[float, ...]
    camera_dx: tuple[float, ...]
    camera_dy: tuple[float, ...]
    camera_speed: tuple[float, ...]
    local_motion_p50: tuple[float, ...]
    local_motion_p90: tuple[float, ...]
    local_motion_mean: tuple[float, ...]
    dominant_direction_deg: tuple[float, ...]
    motion_ratio: tuple[float, ...]

    def to_dict(self):
        return asdict(self)


def analyze_optical_flow(frames: np.ndarray, sample_rate: float) -> MotionAnalysis:
    """Analyze T×H×W×3 RGB uint8-like frames with Farneback optical flow."""
    data = np.asarray(frames)
    if data.ndim != 4 or data.shape[-1] != 3 or data.shape[0] < 2:
        raise ValueError("frames must have shape (T,H,W,3) with T >= 2")
    if data.shape[1] < 16 or data.shape[2] < 16:
        raise ValueError("frames must be at least 16x16 for optical flow")
    if not np.all(np.isfinite(data)):
        raise ValueError("frames contain non-finite values")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for optical-flow analysis. Install opencv-python-headless."
        ) from exc

    gray = []
    for frame in data:
        rgb = np.clip(frame, 0, 255).astype(np.uint8)
        gray.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))

    camera_dx, camera_dy, camera_speed = [], [], []
    local_p50, local_p90, local_mean, directions, ratios = [], [], [], [], []
    for previous, current in zip(gray[:-1], gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        dx = flow[..., 0]
        dy = flow[..., 1]
        # Robust global translation proxy. It is not a full camera homography.
        gx = float(np.median(dx))
        gy = float(np.median(dy))
        residual_x = dx - gx
        residual_y = dy - gy
        residual_mag = np.hypot(residual_x, residual_y)
        global_mag = float(np.hypot(gx, gy))
        global_speed = global_mag * sample_rate
        local_speed = residual_mag * sample_rate

        camera_dx.append(gx * sample_rate)
        camera_dy.append(gy * sample_rate)
        camera_speed.append(global_speed)
        local_p50.append(float(np.percentile(local_speed, 50)))
        local_p90.append(float(np.percentile(local_speed, 90)))
        local_mean.append(float(np.mean(local_speed)))

        angles = np.degrees(np.arctan2(-residual_y, residual_x))
        weights = residual_mag
        hist, edges = np.histogram(angles, bins=36, range=(-180, 180), weights=weights)
        directions.append(float((edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1]) / 2))
        # Bounded share of the estimated flow decomposition. The previous
        # residual/original-flow ratio could exceed 1 due vector cancellation.
        residual_mean = float(np.mean(residual_mag))
        ratios.append(float(residual_mean / (residual_mean + global_mag + 1e-6)))

    times = np.arange(len(data), dtype=np.float64) / sample_rate
    return MotionAnalysis(
        sample_rate=float(sample_rate),
        sample_times=tuple(float(x) for x in times[1:]),
        camera_dx=tuple(camera_dx),
        camera_dy=tuple(camera_dy),
        camera_speed=tuple(camera_speed),
        local_motion_p50=tuple(local_p50),
        local_motion_p90=tuple(local_p90),
        local_motion_mean=tuple(local_mean),
        dominant_direction_deg=tuple(directions),
        motion_ratio=tuple(ratios),
    )
