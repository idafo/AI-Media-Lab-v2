"""Independent validation helpers for universal point tracking."""
from __future__ import annotations

import cv2
import numpy as np


def transition_metrics(previous_rgb: np.ndarray, current_rgb: np.ndarray) -> dict:
    """Compare adjacent frames using color, luminance structure and pixel change."""
    a = cv2.resize(np.asarray(previous_rgb), (96, 54), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.asarray(current_rgb), (96, 54), interpolation=cv2.INTER_AREA)
    ah = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    bh = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)
    ha = cv2.calcHist([ah], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hb = cv2.calcHist([bh], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    hist = float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32).ravel()
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32).ravel()
    if float(ga.std()) < 1e-5 or float(gb.std()) < 1e-5:
        corr = 1.0 if float(np.mean(np.abs(ga - gb))) < 2.0 else 0.0
    else:
        corr = float(np.corrcoef(ga, gb)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    mean_abs = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
    score = 0.70 * hist + 0.30 * min(mean_abs / 96.0, 1.0)
    return {
        "score": score,
        "hist_distance": hist,
        "gray_correlation": corr,
        "mean_abs_diff": mean_abs,
    }


def is_hard_cut(metrics: dict, *, threshold: float = 0.45) -> bool:
    """Conservative cut decision: a color shift alone is never enough."""
    return bool(
        float(metrics["score"]) >= threshold
        and float(metrics["hist_distance"]) >= 0.58
        and float(metrics["mean_abs_diff"]) >= 22.0
        and float(metrics["gray_correlation"]) <= 0.35
    )


def forward_backward_consistency(
    forward_tracks: np.ndarray,
    forward_visibility: np.ndarray,
    backward_tracks_original_order: np.ndarray,
    backward_visibility_original_order: np.ndarray,
    *,
    threshold_px: float = 12.0,
    min_joint_frames: int = 3,
) -> dict:
    """Measure per-point forward/backward disagreement; inputs share [T,N] order."""
    f = np.asarray(forward_tracks, dtype=np.float32)
    b = np.asarray(backward_tracks_original_order, dtype=np.float32)
    fv = np.asarray(forward_visibility) > 0.5
    bv = np.asarray(backward_visibility_original_order) > 0.5
    if f.shape != b.shape or f.ndim != 3 or f.shape[-1] != 2:
        raise ValueError("forward and backward tracks must share shape [T,N,2]")
    if fv.shape != f.shape[:2] or bv.shape != fv.shape:
        raise ValueError("visibility arrays must have shape [T,N]")
    errors = np.linalg.norm(f - b, axis=-1)
    per_point = []
    passed = []
    for i in range(f.shape[1]):
        valid = fv[:, i] & bv[:, i] & np.isfinite(errors[:, i])
        if int(valid.sum()) < min_joint_frames:
            per_point.append(None)
            passed.append(False)
            continue
        median = float(np.median(errors[valid, i]))
        per_point.append(median)
        passed.append(median <= threshold_px)
    valid_errors = [x for x in per_point if x is not None]
    passed_count = int(sum(passed))
    return {
        "checked_points": int(f.shape[1]),
        "points_with_enough_joint_frames": int(len(valid_errors)),
        "passed_points": passed_count,
        "pass_ratio": float(passed_count / max(1, len(valid_errors))),
        "median_error_px": float(np.median(valid_errors)) if valid_errors else None,
        "p90_error_px": float(np.percentile(valid_errors, 90)) if valid_errors else None,
        "threshold_px": float(threshold_px),
        "per_point_median_error_px": per_point,
    }
