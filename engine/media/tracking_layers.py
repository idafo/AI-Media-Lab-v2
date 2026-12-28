"""Separate globally coherent image motion from independent point motion.

This is a geometry diagnostic, not semantic foreground/background segmentation.
A track is called independently moving only when it repeatedly disagrees with
the dominant robust affine motion estimated from the other visible points.
"""
from __future__ import annotations

import cv2
import numpy as np


def analyze_motion_layers(tracks: np.ndarray, visibility: np.ndarray,
                          track_ids: np.ndarray | None = None,
                          *, ransac_threshold_px: float = 5.0,
                          min_correspondences: int = 8) -> dict:
    xy = np.asarray(tracks, dtype=np.float32)
    vis = np.asarray(visibility) > 0.5
    if xy.ndim != 3 or xy.shape[-1] != 2 or vis.shape != xy.shape[:2]:
        raise ValueError("expected tracks [T,N,2] and visibility [T,N]")
    if xy.shape[0] < 2:
        raise ValueError("at least two frames are required")
    n = xy.shape[1]
    ids = np.arange(n, dtype=np.int64) if track_ids is None else np.asarray(track_ids, dtype=np.int64)
    if ids.shape != (n,):
        raise ValueError("track_ids must have shape [N]")

    valid_steps = np.zeros(n, dtype=np.int32)
    outlier_steps = np.zeros(n, dtype=np.int32)
    residuals = [[] for _ in range(n)]
    frame_inlier_ratios = []
    frame_residual_p90 = []

    for t in range(xy.shape[0] - 1):
        common = vis[t] & vis[t + 1]
        idx = np.flatnonzero(common)
        if len(idx) < min_correspondences:
            continue
        p0, p1 = xy[t, idx], xy[t + 1, idx]
        affine, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_threshold_px),
            maxIters=2000, confidence=0.99, refineIters=10,
        )
        if affine is None:
            continue
        predicted = cv2.transform(p0.reshape(1, -1, 2), affine).reshape(-1, 2)
        errors = np.linalg.norm(predicted - p1, axis=1)
        inlier_mask = (inliers.reshape(-1) > 0) if inliers is not None else (
            errors <= ransac_threshold_px
        )
        frame_inlier_ratios.append(float(inlier_mask.mean()))
        frame_residual_p90.append(float(np.percentile(errors, 90)))
        for local_i, point_i in enumerate(idx):
            valid_steps[point_i] += 1
            residuals[point_i].append(float(errors[local_i]))
            if not inlier_mask[local_i]:
                outlier_steps[point_i] += 1

    per_track = []
    for i in range(n):
        count = int(valid_steps[i])
        outlier_ratio = float(outlier_steps[i] / count) if count else 0.0
        med_error = float(np.median(residuals[i])) if residuals[i] else 0.0
        independent = count >= 2 and outlier_ratio >= 0.5 and med_error > ransac_threshold_px
        per_track.append({
            "track_id": int(ids[i]),
            "valid_steps": count,
            "global_motion_consistency": round(1.0 - outlier_ratio, 4) if count else 0.0,
            "median_affine_residual_px": round(med_error, 3),
            "motion_class": "independent_local_motion" if independent else "global_motion_or_uncertain",
        })

    return {
        "method": "RANSAC_partial_affine_between_adjacent_frames",
        "ransac_threshold_px": float(ransac_threshold_px),
        "usable_frame_pairs": len(frame_inlier_ratios),
        "mean_global_inlier_ratio": float(np.mean(frame_inlier_ratios)) if frame_inlier_ratios else 0.0,
        "median_global_inlier_ratio": float(np.median(frame_inlier_ratios)) if frame_inlier_ratios else 0.0,
        "p90_affine_residual_px": float(np.median(frame_residual_p90)) if frame_residual_p90 else 0.0,
        "independent_motion_candidates": int(sum(
            item["motion_class"] == "independent_local_motion" for item in per_track
        )),
        "tracks": per_track,
    }
