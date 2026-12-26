"""V8 fusion primitives. Coordinates and thresholds are in source pixels."""
import numpy as np

def fuse_step(primary_xy, primary_visible, flow_xy, flow_valid, *, tolerance_px=3.0):
    """Compare independently predicted positions for the same track IDs.

    Disagreement or missing evidence remains unverified; never invent visibility.
    Returns positions, primary visibility, agreement, residual in pixels.
    """
    p = np.asarray(primary_xy, dtype=np.float64)
    f = np.asarray(flow_xy, dtype=np.float64)
    v = np.asarray(primary_visible, dtype=bool)
    w = np.asarray(flow_valid, dtype=bool)
    if p.ndim != 2 or p.shape[1] != 2 or f.shape != p.shape:
        raise ValueError("positions must have matching [N,2] shape")
    if v.shape != (len(p),) or w.shape != v.shape:
        raise ValueError("visibility must have shape [N]")
    if not np.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("invalid tolerance")
    v = v & np.isfinite(p).all(axis=1)
    w = w & np.isfinite(f).all(axis=1)
    residual = np.full(len(p), np.nan)
    joint = v & w
    residual[joint] = np.linalg.norm(p[joint] - f[joint], axis=1)
    verified = joint & (residual <= tolerance_px)
    xy = p.copy()
    xy[~v] = np.nan
    return xy, v, verified, residual

def source_coordinates(xy, working_hw, source_hw):
    """Convert XY coordinates from resized image to source image."""
    h, w = working_hw
    sh, sw = source_hw
    if min(h, w, sh, sw) <= 0:
        raise ValueError("invalid image dimensions")
    return (np.asarray(xy, dtype=np.float64) + 0.5) * np.array([sw / w, sh / h]) - 0.5
