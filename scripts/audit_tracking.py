"""Universal CoTracker3 point-tracking audit for arbitrary video files.

This is a tracking-only diagnostic stage. It does NOT create segmentation masks.
It samples videos at a configurable rate, tracks a generic image-wide point grid,
and exports JSON metrics plus visual previews for human inspection.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from engine.media.tracking import (
    make_grid_queries, summarize_track_lifetimes, summarize_tracks,
)
from engine.media.tracking_sampling import (
    adaptive_feature_queries, recover_queries_at_window_start,
    select_stable_carry_points,
)
from engine.media.tracking_layers import analyze_motion_layers
from engine.media.tracking_validation import (
    transition_metrics, is_hard_cut, forward_backward_consistency,
)


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg"}


def safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem)[:80] or "video"


def discover_videos(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"Unsupported video extension: {root.suffix}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def decode_samples(path: Path, target_fps: float, max_side: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if source_fps <= 0 or source_w <= 0 or source_h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video metadata: {path}")

    scale = min(1.0, max_side / float(max(source_w, source_h)))
    work_w = max(16, int(round(source_w * scale)))
    work_h = max(16, int(round(source_h * scale)))
    stride = max(1, int(round(source_fps / target_fps)))
    frames, times = [], []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            if (work_w, work_h) != (source_w, source_h):
                frame = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append(frame_idx / source_fps)
        frame_idx += 1
    cap.release()
    if len(frames) < 2:
        raise RuntimeError("Video produced fewer than two sampled frames")
    actual_fps = source_fps / stride
    return (np.stack(frames), np.asarray(times, dtype=np.float32), {
        "source_width": source_w, "source_height": source_h,
        "source_fps": source_fps, "source_frame_count": frame_count,
        "working_width": work_w, "working_height": work_h,
        "scale_x": work_w / source_w, "scale_y": work_h / source_h,
        "sample_fps": actual_fps, "sampled_frames": len(frames),
        "duration_seconds": (frame_count / source_fps if frame_count else float(times[-1])),
    })


def make_preview(frames, windows, output_path: Path, tile_w: int = 480):
    """Create a contact sheet with point trails over several time positions."""
    height, width = frames.shape[1:3]
    tile_h = max(1, int(round(tile_w * height / width)))
    chosen = sorted(set([0, len(frames)//4, len(frames)//2,
                         (3*len(frames))//4, len(frames)-1]))
    canvas = np.zeros((len(chosen) * (tile_h + 28), tile_w, 3), dtype=np.uint8)
    for row, frame_idx in enumerate(chosen):
        image = cv2.resize(frames[frame_idx], (tile_w, tile_h),
                           interpolation=cv2.INTER_AREA).copy()
        # Find the window covering this sampled frame.
        selected = next((w for w in windows
                         if w["start_frame"] <= frame_idx < w["end_frame"]), None)
        if selected and selected.get("tracks") is not None:
            local_idx = frame_idx - selected["start_frame"]
            tracks = selected["tracks"]
            visible = selected["visibility"]
            pts = tracks[local_idx]
            flags = visible[local_idx]
            for point_idx, (x, y) in enumerate(pts):
                if not flags[point_idx]:
                    continue
                px = int(round(x * tile_w / width))
                py = int(round(y * tile_h / height))
                # Short trails make drift and track swaps easier to inspect.
                start = max(0, local_idx - 5)
                trail = tracks[start:local_idx + 1, point_idx]
                trail_flags = visible[start:local_idx + 1, point_idx]
                previous = None
                for pos, is_visible in zip(trail, trail_flags):
                    if not is_visible:
                        previous = None
                        continue
                    q = (int(round(pos[0] * tile_w / width)),
                         int(round(pos[1] * tile_h / height)))
                    if previous is not None:
                        cv2.line(image, previous, q, (255, 220, 40), 1, cv2.LINE_AA)
                    previous = q
                cv2.circle(image, (px, py), 2, (30, 240, 80), -1, cv2.LINE_AA)
        y0 = row * (tile_h + 28)
        canvas[y0:y0 + tile_h] = image
        cv2.putText(canvas, f"t={frame_idx}", (8, y0 + tile_h + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def detect_scene_cuts(frames: np.ndarray, threshold: float = 0.45,
                      min_gap: int = 2) -> list[dict]:
    """Conservative hard-cut detection; motion/color change alone is insufficient."""
    cuts = []
    previous_cut = -min_gap
    for idx in range(1, len(frames)):
        metrics = transition_metrics(frames[idx - 1], frames[idx])
        if is_hard_cut(metrics, threshold=threshold) and idx - previous_cut >= min_gap:
            cuts.append({
                "frame": int(idx), "time": float(idx),
                **metrics, "decision": "hard_cut",
            })
            previous_cut = idx
    return cuts


def track_video_by_shots(model, frames, times, *, grid_size: int,
                         window_frames: int, overlap: int, device: str,
                         cut_threshold: float, scale_x: float = 1.0,
                         scale_y: float = 1.0, max_occlusion_gap: int = 2,
                         carry_fraction: float = 0.65,
                         fb_check_points: int = 64,
                         fb_threshold_px: float = 12.0):
    """Split at hard cuts, then track independently inside each shot."""
    cuts = detect_scene_cuts(frames, threshold=cut_threshold)
    for item in cuts:
        item["time"] = float(times[item["frame"]])
    boundaries = [0] + [item["frame"] for item in cuts] + [len(frames)]
    all_windows = []
    shots = []
    next_track_id = 0
    for shot_id, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
        if end - start < 2:
            continue
        shot_windows = track_video(
            model, frames[start:end], times[start:end],
            grid_size=grid_size, window_frames=window_frames,
            overlap=overlap, device=device, track_id_start=next_track_id,
            scale_x=scale_x, scale_y=scale_y,
            max_occlusion_gap=max_occlusion_gap,
            carry_fraction=carry_fraction,
            fb_check_points=fb_check_points,
            fb_threshold_px=fb_threshold_px,
        )
        if shot_windows:
            next_track_id = max(
                next_track_id,
                max(int(np.max(w["track_ids"])) for w in shot_windows) + 1
            )
        for window in shot_windows:
            window["start_frame"] += start
            window["end_frame"] += start
            window["shot_id"] = shot_id
        all_windows.extend(shot_windows)
        shots.append({
            "shot_id": shot_id,
            "start_frame": int(start),
            "end_frame": int(end),
            "start_time": float(times[start]),
            "end_time": float(times[end - 1]),
            "sampled_frames": int(end - start),
            "window_count": len(shot_windows),
        })
    return all_windows, shots, cuts


def load_model(device: str):
    # Official CoTracker3 offline pretrained model. torch.hub caches weights.
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
    model = model.to(device).eval()
    return model


def track_video(model, frames, times, *, grid_size: int, window_frames: int,
                overlap: int, device: str, track_id_start: int = 0,
                scale_x: float = 1.0, scale_y: float = 1.0,
                max_occlusion_gap: int = 2, carry_fraction: float = 0.65,
                fb_check_points: int = 64, fb_threshold_px: float = 12.0):
    total = len(frames)
    height, width = frames.shape[1:3]
    windows = []
    start = 0
    next_track_id = int(track_id_start)
    previous = None
    target_points = grid_size * grid_size
    while start < total - 1:
        end = min(total, start + window_frames)
        if end - start < 2:
            break
        clip = torch.from_numpy(frames[start:end]).to(device=device)
        video = clip.permute(0, 3, 1, 2).unsqueeze(0).float()
        carried_count = 0
        new_count = 0
        if previous is None:
            # First window: seed on trackable image structure, with grid anchors
            # as a fallback for low-texture areas.
            queries = adaptive_feature_queries(
                frames[start], target_points, grid_size=grid_size
            )
            if len(queries) == 0:
                queries = make_grid_queries(width, height, grid_size=grid_size)
            query_tensor = torch.from_numpy(queries).to(device=device).unsqueeze(0)
            with torch.inference_mode():
                pred_tracks, pred_visibility = model(video, queries=query_tensor)
            track_ids = np.arange(next_track_id, next_track_id + len(queries),
                                  dtype=np.int64)
            next_track_id += len(track_ids)
            new_count = len(track_ids)
        else:
            # Keep only recent, plausible identities. The occlusion horizon is
            # intentionally much shorter than the window overlap; stale points
            # must not be extrapolated across long disappearances.
            previous_local = start - int(previous["start_frame"])
            carry_xy, carry_idx = recover_queries_at_window_start(
                previous["tracks"], previous["visibility"], previous_local,
                width, height, max_occlusion_gap=max_occlusion_gap,
            )
            selected = select_stable_carry_points(
                previous["tracks"], previous["visibility"], previous_local,
                carry_idx, carry_xy,
                max_points=max(0, int(round(target_points * carry_fraction))),
                recent_window=4,
                min_distance=max(12.0, min(width, height) / (grid_size * 2.5)),
            )
            carry_xy = carry_xy[selected]
            carry_idx = carry_idx[selected]
            carry_ids = previous["track_ids"][carry_idx]
            carried_count = len(carry_ids)
            replenish = adaptive_feature_queries(
                frames[start], max(0, target_points - len(carry_idx)),
                existing_xy=carry_xy, grid_size=grid_size,
            )
            queries = np.concatenate([
                np.column_stack([np.zeros(len(carry_xy), dtype=np.float32), carry_xy]),
                replenish,
            ], axis=0)
            if len(queries) == 0:
                queries = make_grid_queries(width, height, grid_size=grid_size)
                carry_ids = np.empty((0,), dtype=np.int64)
            query_tensor = torch.from_numpy(queries).to(device=device).unsqueeze(0)
            with torch.inference_mode():
                pred_tracks, pred_visibility = model(video, queries=query_tensor)
            new_count = len(queries) - len(carry_ids)
            new_ids = np.arange(next_track_id, next_track_id + new_count, dtype=np.int64)
            next_track_id += new_count
            track_ids = np.concatenate([carry_ids, new_ids])
        tracks = pred_tracks[0].detach().float().cpu().numpy()
        visibility = pred_visibility[0].detach().float().cpu().numpy()
        if visibility.ndim == 3 and visibility.shape[-1] == 1:
            visibility = visibility[..., 0]
        visibility = visibility > 0.5
        # Release forward GPU outputs before the reverse-time validation pass.
        del pred_tracks, pred_visibility
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fb_report = None
        if fb_check_points > 0:
            candidates = np.flatnonzero(visibility[-1])
            if len(candidates):
                take = min(int(fb_check_points), len(candidates))
                chosen = candidates[np.linspace(0, len(candidates) - 1, take, dtype=int)]
                reverse_queries = np.column_stack([
                    np.zeros(take, dtype=np.float32),
                    tracks[-1, chosen, 0],
                    tracks[-1, chosen, 1],
                ])
                reverse_query_tensor = torch.from_numpy(reverse_queries).to(
                    device=device
                ).unsqueeze(0)
                with torch.inference_mode():
                    reverse_tracks, reverse_visibility = model(
                        torch.flip(video, dims=[1]), queries=reverse_query_tensor
                    )
                backward_tracks = torch.flip(
                    reverse_tracks[0].detach().float().cpu(), dims=[0]
                ).numpy()
                backward_visibility = torch.flip(
                    reverse_visibility[0].detach().float().cpu(), dims=[0]
                ).numpy()
                del reverse_tracks, reverse_visibility
                if backward_visibility.ndim == 3 and backward_visibility.shape[-1] == 1:
                    backward_visibility = backward_visibility[..., 0]
                fb_report = forward_backward_consistency(
                    tracks[:, chosen], visibility[:, chosen],
                    backward_tracks, backward_visibility > 0.5,
                    threshold_px=fb_threshold_px,
                    min_joint_frames=min(3, len(tracks)),
                )
        if len(track_ids) != tracks.shape[1]:
            raise RuntimeError(
                f"Track identity mismatch: {len(track_ids)} IDs for {tracks.shape[1]} tracks"
            )
        quality = summarize_tracks(tracks, visibility)
        tracks_fhd = tracks.copy()
        tracks_fhd[..., 0] *= scale_x
        tracks_fhd[..., 1] *= scale_y
        motion_layers = analyze_motion_layers(
            tracks_fhd, visibility, track_ids, ransac_threshold_px=5.0
        )
        current = {
            "start_frame": start, "end_frame": end,
            "start_time": float(times[start]), "end_time": float(times[end - 1]),
            "quality": quality.to_dict(),
            "motion_layers": motion_layers,
            "tracks": tracks, "visibility": visibility,
            "track_ids": track_ids,
            "carried_track_count": int(carried_count),
            "new_track_count": int(new_count),
            "carry_ratio": float(carried_count / max(1, len(track_ids))),
            "is_shot_start_window": bool(previous is None),
            "forward_backward": fb_report,
        }
        windows.append(current)
        previous = current
        if end >= total:
            break
        start = end - overlap
    return windows


def save_tracks_fhd(windows, times, scale_x: float, scale_y: float, output_path: Path):
    """Save de-duplicated persistent tracks in original-source pixel coordinates."""
    frame_parts, id_parts, xy_parts = [], [], []
    for window in windows:
        tracks = np.asarray(window["tracks"], dtype=np.float32)
        visibility = np.asarray(window["visibility"], dtype=bool)
        ids = np.asarray(window["track_ids"], dtype=np.int64)
        start = int(window["start_frame"])
        t_count, n_points = visibility.shape
        frame_grid = np.broadcast_to(
            np.arange(start, start + t_count, dtype=np.int32)[:, None],
            (t_count, n_points)
        )
        id_grid = np.broadcast_to(ids[None, :], (t_count, n_points))
        keep = visibility
        frame_parts.append(frame_grid[keep])
        id_parts.append(id_grid[keep])
        xy = tracks.copy()
        xy[..., 0] *= scale_x
        xy[..., 1] *= scale_y
        xy_parts.append(xy[keep])
    if not frame_parts or sum(len(x) for x in frame_parts) == 0:
        np.savez_compressed(output_path,
            frame_indices=np.empty(0, np.int32),
            times_sec=np.empty(0, np.float32),
            track_ids=np.empty(0, np.int64),
            xy_fhd=np.empty((0, 2), np.float32))
        return
    frame_idx = np.concatenate(frame_parts)
    track_ids = np.concatenate(id_parts)
    xy_fhd = np.concatenate(xy_parts)
    # The overlap between windows intentionally repeats observations.
    keys = np.rec.fromarrays([frame_idx, track_ids], names="frame,track")
    _, unique_idx = np.unique(keys, return_index=True)
    unique_idx.sort()
    frame_idx, track_ids, xy_fhd = (
        frame_idx[unique_idx], track_ids[unique_idx], xy_fhd[unique_idx]
    )
    np.savez_compressed(
        output_path,
        frame_indices=frame_idx.astype(np.int32),
        times_sec=np.asarray(times, dtype=np.float32)[frame_idx],
        track_ids=track_ids.astype(np.int64),
        xy_fhd=xy_fhd.astype(np.float32),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="A video file or a directory searched recursively")
    parser.add_argument("--output", default="work/tracking_audit")
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--max-side", type=int, default=1920,
                        help="Requested inference size; defaults to native FHD, with automatic OOM fallback")
    parser.add_argument("--grid-size", type=int, default=20,
                        help="Automatic image-wide query grid: N x N points")
    parser.add_argument("--window-frames", type=int, default=16,
                        help="Shorter windows reduce long-horizon drift; default is 4 seconds at 4 FPS")
    parser.add_argument("--overlap", type=int, default=8,
                        help="Shared frames between windows; default is 2 seconds at 4 FPS")
    parser.add_argument("--max-occlusion-gap", type=int, default=2,
                        help="Maximum stale observations allowed when carrying a point; independent of overlap")
    parser.add_argument("--carry-fraction", type=float, default=0.65,
                        help="Maximum fraction of target points retained from the previous window")
    parser.add_argument("--fb-check-points", type=int, default=64,
                        help="Number of points checked with reverse-time tracking per window; 0 disables")
    parser.add_argument("--fb-threshold-px", type=float, default=12.0,
                        help="Forward/backward median disagreement threshold in working pixels")
    parser.add_argument("--cut-threshold", type=float, default=0.45,
                        help="Hard-cut detection threshold; lower values split more aggressively")
    parser.add_argument("--max-videos", type=int, default=0,
                        help="Optional limit for a smoke test; 0 means all videos")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.sample_fps <= 0 or args.max_side < 64 or args.grid_size < 2:
        parser.error("sample-fps must be positive, max-side >= 64, grid-size >= 2")
    if args.window_frames < 2 or not 0 <= args.overlap < args.window_frames - 1:
        parser.error("overlap must be >= 0 and smaller than window-frames - 1")
    if args.max_occlusion_gap < 0 or not 0.1 <= args.carry_fraction <= 1.0:
        parser.error("max-occlusion-gap must be >= 0 and carry-fraction in [0.1,1]")
    if args.fb_check_points < 0 or args.fb_threshold_px <= 0:
        parser.error("fb-check-points must be >= 0 and fb-threshold-px positive")

    root = Path(args.input).expanduser().resolve()
    videos = discover_videos(root)
    if args.max_videos:
        videos = videos[:args.max_videos]
    if not videos:
        parser.error(f"No supported videos found under: {root}")

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device: {device}; videos: {len(videos)}")
    model = load_model(str(device))

    manifest = {
        "engine": "AI Media Lab Universal Tracking Audit",
        "engine_version": "0.6.0",
        "tracker": "facebookresearch/co-tracker:cotracker3_offline",
        "device": str(device),
        "settings": {
            "sample_fps": args.sample_fps, "max_side": args.max_side,
            "grid_size": args.grid_size, "window_frames": args.window_frames,
            "overlap": args.overlap,
            "persistent_track_ids": True,
            "replenish_lost_points": True,
            "query_strategy": "Shi-Tomasi feature points + spatial grid fallback",
            "occlusion_recovery": "last-visible velocity extrapolation; capped by max_occlusion_gap, independently of window overlap",
            "identity_policy": "preserve IDs within a shot; reset only at detected hard cuts",
            "window_strategy": "16-frame windows with 8-frame overlap by default",
            "max_occlusion_gap": args.max_occlusion_gap,
            "carry_fraction": args.carry_fraction,
            "forward_backward_check_points": args.fb_check_points,
            "forward_backward_threshold_px": args.fb_threshold_px,
            "cut_policy": "combined color histogram, grayscale correlation and pixel-change gate",
        },
        "videos": [],
    }

    for index, path in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {path.name}")
        record = {"source_file": str(path), "status": "ok"}
        try:
            # Start at the requested resolution (native FHD by default).
            # If CUDA runs out of memory, retry this video at progressively
            # smaller working sizes while keeping all exported coordinates in FHD.
            last_error = None
            windows = shots = cuts = None
            metadata = None
            for working_side in [args.max_side] + [
                side for side in (1600, 1280, 960)
                if side < args.max_side
            ]:
                try:
                    frames, times, metadata = decode_samples(
                        path, args.sample_fps, working_side
                    )
                    windows, shots, cuts = track_video_by_shots(
                        model, frames, times, grid_size=args.grid_size,
                        window_frames=args.window_frames, overlap=args.overlap,
                        device=str(device), cut_threshold=args.cut_threshold,
                        scale_x=metadata["scale_x"], scale_y=metadata["scale_y"],
                        max_occlusion_gap=args.max_occlusion_gap,
                        carry_fraction=args.carry_fraction,
                        fb_check_points=args.fb_check_points,
                        fb_threshold_px=args.fb_threshold_px,
                    )
                    metadata["requested_max_side"] = args.max_side
                    metadata["effective_max_side"] = working_side
                    break
                except RuntimeError as exc:
                    last_error = exc
                    if "out of memory" not in str(exc).lower() or working_side == 960:
                        raise
                    print(f"  CUDA OOM at max-side={working_side}; retrying smaller.")
                    del frames
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if windows is None:
                raise RuntimeError(f"Tracking failed after resolution fallback: {last_error}")
            record.update(metadata)
            record["scene_cuts"] = cuts
            record["shots"] = shots
            record["windows"] = [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                 for k, v in w.items() if k not in ("tracks", "visibility")}
                for w in windows
            ]
            record["track_lifetimes"] = summarize_track_lifetimes(windows, times)
            seams = [w for w in windows if not w.get("is_shot_start_window", False)]
            carried_total = int(sum(w.get("carried_track_count", 0) for w in seams))
            new_total = int(sum(w.get("new_track_count", 0) for w in seams))
            record["track_identity"] = {
                "window_seams": len(seams),
                "carried_ids_across_seams": carried_total,
                "new_ids_at_seams": new_total,
                "mean_seam_carry_ratio": float(np.mean(
                    [w.get("carry_ratio", 0.0) for w in seams]
                )) if seams else 1.0,
                "identity_resets_at_hard_cuts": True,
                "max_occlusion_gap_frames": args.max_occlusion_gap,
                "carry_fraction_cap": args.carry_fraction,
            }
            fb_reports = [w.get("forward_backward") for w in windows
                          if w.get("forward_backward") is not None]
            record["forward_backward_summary"] = {
                "checked_windows": len(fb_reports),
                "mean_pass_ratio": float(np.mean(
                    [x["pass_ratio"] for x in fb_reports]
                )) if fb_reports else None,
                "median_error_px": float(np.median([
                    x["median_error_px"] for x in fb_reports
                    if x["median_error_px"] is not None
                ])) if any(x["median_error_px"] is not None for x in fb_reports) else None,
            }
            q = [w["quality"] for w in windows]
            record["summary"] = {
                "window_count": len(q),
                "mean_visible_ratio": float(np.mean([x["visible_ratio"] for x in q])),
                "min_visible_ratio": float(np.min([x["visible_ratio"] for x in q])),
                "mean_surviving_points_ratio": float(np.mean(
                    [x["surviving_points_ratio"] for x in q])),
                "all_windows_valid": bool(all(x["valid"] for x in q)),
                "persistent_track_ids": record["track_lifetimes"]["unique_track_ids"],
                "median_track_lifetime_sec": record["track_lifetimes"]["median_lifetime_sec"],
                "p90_track_lifetime_sec": record["track_lifetimes"]["p90_lifetime_sec"],
                "independent_motion_candidates": int(sum(
                    w["motion_layers"]["independent_motion_candidates"] for w in windows
                )),
            }
            preview = output / f"{safe_name(path)}_tracking_preview.jpg"
            make_preview(frames, windows, preview)
            record["preview_file"] = str(preview)
            tracks_file = output / f"{safe_name(path)}_tracks_fhd.npz"
            save_tracks_fhd(
                windows, times, metadata["scale_x"], metadata["scale_y"], tracks_file
            )
            record["tracks_file"] = str(tracks_file)
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  ERROR: {record['error']}", file=sys.stderr)
        manifest["videos"].append(record)

    manifest_path = output / "tracking_audit.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    ok = sum(v["status"] == "ok" for v in manifest["videos"])
    print(f"Tracking audit complete: {ok}/{len(videos)} videos")
    print(f"Manifest: {manifest_path}")
    print(f"Previews: {output}")


if __name__ == "__main__":
    main()
