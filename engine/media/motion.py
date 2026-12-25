"""Camera-compensated motion cues from dense optical flow.

A robust affine model estimates dominant frame-wide motion. Residual flow is a
local-motion proxy. These signals are geometric cues, not semantic action labels.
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
    camera_inlier_ratio: tuple[float, ...]
    local_motion_p50: tuple[float, ...]
    local_motion_p90: tuple[float, ...]
    local_motion_mean: tuple[float, ...]
    dominant_direction_deg: tuple[float, ...]
    motion_ratio: tuple[float, ...]

    def to_dict(self):
        return asdict(self)


def _global_affine_flow(dx, dy, cv2):
    """Fit dominant affine image motion; fall back to median translation."""
    height, width = dx.shape
    step = max(4, min(height, width) // 24)
    yy, xx = np.mgrid[step // 2:height:step, step // 2:width:step]
    src = np.stack((xx.ravel(), yy.ravel()), axis=1).astype(np.float32)
    sampled = np.stack((dx[yy, xx], dy[yy, xx]), axis=-1).reshape(-1, 2)
    dst = src + sampled.astype(np.float32)

    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=300, confidence=0.99, refineIters=10,
    )
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    if matrix is None:
        gx, gy = float(np.median(dx)), float(np.median(dy))
        predicted_x = np.full_like(dx, gx, dtype=np.float32)
        predicted_y = np.full_like(dy, gy, dtype=np.float32)
        inlier_ratio = 0.0
    else:
        predicted_x = matrix[0, 0] * grid_x + matrix[0, 1] * grid_y + matrix[0, 2] - grid_x
        predicted_y = matrix[1, 0] * grid_x + matrix[1, 1] * grid_y + matrix[1, 2] - grid_y
        inlier_ratio = float(np.mean(inliers)) if inliers is not None else 0.0
    return predicted_x, predicted_y, inlier_ratio


def analyze_optical_flow(frames: np.ndarray, sample_rate: float) -> MotionAnalysis:
    """Analyze T×H×W×3 RGB frames with Farneback flow and affine compensation."""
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
        raise RuntimeError("OpenCV is required. Install opencv-python-headless.") from exc

    gray = [
        cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for frame in data
    ]
    camera_dx, camera_dy, camera_speed, inlier_ratios = [], [], [], []
    local_p50, local_p90, local_mean, directions, ratios = [], [], [], [], []

    for previous, current in zip(gray[:-1], gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, pyr_scale=0.5, levels=3,
            winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        dx, dy = flow[..., 0], flow[..., 1]
        global_x, global_y, inlier_ratio = _global_affine_flow(dx, dy, cv2)
        residual_x, residual_y = dx - global_x, dy - global_y
        residual_mag = np.hypot(residual_x, residual_y)
        global_mag = np.hypot(global_x, global_y)
        local_speed = residual_mag * sample_rate

        camera_dx.append(float(np.median(global_x)) * sample_rate)
        camera_dy.append(float(np.median(global_y)) * sample_rate)
        camera_speed.append(float(np.median(global_mag)) * sample_rate)
        inlier_ratios.append(inlier_ratio)
        local_p50.append(float(np.percentile(local_speed, 50)))
        local_p90.append(float(np.percentile(local_speed, 90)))
        local_mean.append(float(np.mean(local_speed)))

        angles = np.degrees(np.arctan2(-residual_y, residual_x))
        hist, edges = np.histogram(
            angles, bins=36, range=(-180, 180), weights=residual_mag
        )
        peak = int(np.argmax(hist))
        directions.append(float((edges[peak] + edges[peak + 1]) / 2))
        residual_mean = float(np.mean(residual_mag))
        global_mean = float(np.mean(global_mag))
        ratios.append(float(residual_mean / (residual_mean + global_mean + 1e-6)))

    times = np.arange(len(data), dtype=np.float64) / sample_rate
    return MotionAnalysis(
        sample_rate=float(sample_rate),
        sample_times=tuple(float(x) for x in times[1:]),
        camera_dx=tuple(camera_dx), camera_dy=tuple(camera_dy),
        camera_speed=tuple(camera_speed),
        camera_inlier_ratio=tuple(inlier_ratios),
        local_motion_p50=tuple(local_p50), local_motion_p90=tuple(local_p90),
        local_motion_mean=tuple(local_mean),
        dominant_direction_deg=tuple(directions), motion_ratio=tuple(ratios),
    )
