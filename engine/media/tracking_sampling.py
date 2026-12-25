"""Content-aware, resolution-agnostic query sampling for point tracking.

No semantic labels or domain-specific assumptions: use image structure for
trackable points, then enforce spatial coverage and preserve temporary occlusions.
"""
from __future__ import annotations

import cv2
import numpy as np


def adaptive_feature_queries(
    frame_rgb: np.ndarray,
    target_count: int,
    existing_xy: np.ndarray | None = None,
    *,
    grid_size: int = 20,
    min_distance: float | None = None,
    feature_fraction: float = 0.72,
) -> np.ndarray:
    """Return CoTracker queries [N,3] (t,x,y), seeded on image structure.

    Shi-Tomasi corners provide trackable texture; a spatial grid fills low-texture
    areas. Greedy distance suppression avoids clusters. Existing points are
    excluded during replenishment. Coordinates remain in working-frame pixels.
    """
    image = np.asarray(frame_rgb)
    if image.ndim == 2:
        gray = image.astype(np.uint8, copy=False)
    elif image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[..., :3].astype(np.uint8, copy=False),
                            cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("frame must be grayscale or RGB")
    height, width = gray.shape
    if width < 16 or height < 16 or target_count < 0 or grid_size < 2:
        raise ValueError("invalid frame dimensions, target_count, or grid_size")
    if target_count == 0:
        return np.empty((0, 3), dtype=np.float32)
    if not 0.0 <= feature_fraction <= 1.0:
        raise ValueError("feature_fraction must be in [0,1]")

    existing = (np.empty((0, 2), np.float32) if existing_xy is None
                else np.asarray(existing_xy, dtype=np.float32).reshape(-1, 2))
    min_distance = float(min_distance or max(6.0, min(width, height) /
                                              (grid_size * 3.0)))
    if min_distance <= 0:
        raise ValueError("min_distance must be positive")

    # GFTT returns strong corners first. A mild blur suppresses compression noise
    # without erasing fine anime linework or film texture.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.6)
    max_corners = max(target_count * 8, 256)
    corners = cv2.goodFeaturesToTrack(
        blurred, maxCorners=max_corners, qualityLevel=0.008,
        minDistance=max(3.0, min_distance * 0.35), blockSize=7,
        useHarrisDetector=False,
    )
    feature_points = (corners.reshape(-1, 2).astype(np.float32)
                      if corners is not None else np.empty((0, 2), np.float32))

    # Add grid anchors as a coverage fallback. The grid is a fallback, not the
    # primary source of points, and therefore does not overpopulate flat regions.
    xs = np.linspace(width * 0.035, width * 0.965, grid_size, dtype=np.float32)
    ys = np.linspace(height * 0.035, height * 0.965, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    grid_points = np.column_stack((gx.ravel(), gy.ravel())).astype(np.float32)

    feature_target = min(target_count, int(round(target_count * feature_fraction)))
    selected: list[np.ndarray] = []

    def accept_candidates(candidates: np.ndarray, limit: int) -> None:
        if limit <= 0 or len(candidates) == 0:
            return
        # Farthest-point selection spreads corners over the image instead of
        # taking all strongest corners from one textured patch.
        remaining = candidates.copy()
        while len(selected) < target_count and limit > 0 and len(remaining):
            references = [p for p in (existing, np.asarray(selected, np.float32)
                                      if selected else np.empty((0, 2), np.float32))
                          if len(p)]
            if references:
                ref = np.concatenate(references, axis=0)
                distances = np.linalg.norm(remaining[:, None, :] - ref[None, :, :], axis=2)
                nearest = distances.min(axis=1)
            else:
                center = np.array([width / 2.0, height / 2.0], np.float32)
                nearest = np.linalg.norm(remaining - center, axis=1)
            idx = int(np.argmax(nearest))
            point = remaining[idx]
            if nearest[idx] >= min_distance:
                selected.append(point)
                limit -= 1
            remaining = np.delete(remaining, idx, axis=0)
            if len(selected) >= target_count:
                break

    if len(feature_points):
        accept_candidates(feature_points, feature_target)
    if len(selected) < target_count:
        accept_candidates(grid_points, target_count - len(selected))
    # If spatial suppression was too strict, relax once rather than returning
    # a severely undersized point set.
    if len(selected) < target_count:
        pool = np.concatenate((feature_points, grid_points), axis=0)
        if len(pool):
            for point in pool:
                if len(selected) >= target_count:
                    break
                if existing.size and np.min(np.linalg.norm(existing - point, axis=1)) < min_distance * 0.5:
                    continue
                if selected and np.min(np.linalg.norm(np.asarray(selected) - point, axis=1)) < min_distance * 0.5:
                    continue
                selected.append(point)

    if not selected:
        return np.empty((0, 3), dtype=np.float32)
    xy = np.asarray(selected[:target_count], dtype=np.float32)
    return np.column_stack((np.zeros(len(xy), dtype=np.float32), xy))


def recover_queries_at_window_start(
    tracks: np.ndarray,
    visibility: np.ndarray,
    start_local_index: int,
    width: int,
    height: int,
    *,
    max_occlusion_gap: int = 2,
    max_velocity_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover track positions at a new window's first frame.

    Returns (xy, point_indices). A point may be carried through a short occlusion
    if it was visible recently. Its position is extrapolated from its last two
    visible observations; long-lost or out-of-frame tracks are discarded.
    """
    xy = np.asarray(tracks, dtype=np.float32)
    vis = np.asarray(visibility) > 0.5
    if xy.ndim != 3 or xy.shape[-1] != 2 or vis.shape != xy.shape[:2]:
        raise ValueError("expected tracks [T,N,2] and visibility [T,N]")
    if not 0 <= start_local_index < len(xy) or max_occlusion_gap < 0:
        raise ValueError("invalid start_local_index or max_occlusion_gap")
    if width < 1 or height < 1:
        raise ValueError("invalid frame dimensions")

    recovered, indices = [], []
    velocity_limit = float(max_velocity_px or 0.12 * np.hypot(width, height))
    for point_idx in range(xy.shape[1]):
        visible_indices = np.flatnonzero(vis[:start_local_index + 1, point_idx])
        if not len(visible_indices):
            continue
        last = int(visible_indices[-1])
        gap = start_local_index - last
        if gap > max_occlusion_gap:
            continue
        position = xy[last, point_idx].copy()
        if gap:
            if len(visible_indices) >= 2:
                prev = int(visible_indices[-2])
                dt = max(1, last - prev)
                velocity = (xy[last, point_idx] - xy[prev, point_idx]) / dt
                speed = float(np.linalg.norm(velocity))
                if speed > velocity_limit:
                    velocity *= velocity_limit / speed
                position += velocity * gap
            # A single observation is retained without extrapolation for only
            # the short gap; the tracker can decide visibility in the new clip.
        if (0 <= position[0] < width and 0 <= position[1] < height
                and np.isfinite(position).all()):
            recovered.append(position)
            indices.append(point_idx)
    if not recovered:
        return np.empty((0, 2), np.float32), np.empty((0,), np.int64)
    return np.asarray(recovered, np.float32), np.asarray(indices, np.int64)


def select_stable_carry_points(
    tracks: np.ndarray,
    visibility: np.ndarray,
    start_local_index: int,
    candidate_indices: np.ndarray,
    candidate_xy: np.ndarray,
    *,
    max_points: int,
    recent_window: int = 4,
    min_distance: float = 24.0,
) -> np.ndarray:
    """Rank recovered tracks by recent visibility and spatially spread survivors.

    Returns indices into candidate_indices. This deliberately caps carry-over so
    every new window can replenish a portion of the point field.
    """
    xy = np.asarray(tracks, dtype=np.float32)
    vis = np.asarray(visibility) > 0.5
    indices = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
    points = np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2)
    if len(indices) != len(points):
        raise ValueError("candidate_indices and candidate_xy must have equal length")
    if max_points <= 0 or not len(indices):
        return np.empty((0,), dtype=np.int64)
    begin = max(0, int(start_local_index) - max(1, recent_window) + 1)
    ranked = []
    for pos, track_idx in enumerate(indices):
        recent = vis[begin:start_local_index + 1, track_idx]
        recent_count = int(recent.sum())
        last_seen = np.flatnonzero(vis[:start_local_index + 1, track_idx])
        if not len(last_seen):
            continue
        gap = int(start_local_index - last_seen[-1])
        # Favor tracks observed repeatedly and very recently.
        score = 4.0 * recent_count - 2.5 * gap
        ranked.append((score, pos))
    ranked.sort(reverse=True)
    chosen_positions = []
    chosen_xy = []
    for _, pos in ranked:
        point = points[pos]
        if chosen_xy and min(np.linalg.norm(np.asarray(chosen_xy) - point, axis=1)) < min_distance:
            continue
        chosen_positions.append(pos)
        chosen_xy.append(point)
        if len(chosen_positions) >= max_points:
            break
    return np.asarray(chosen_positions, dtype=np.int64)
