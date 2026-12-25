"""Validated alpha-mask helpers for character parts and effect isolation."""
import numpy as np


def validate_mask(mask, *, shape=None):
    arr=np.asarray(mask,dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if shape is not None and tuple(arr.shape) != tuple(shape):
        raise ValueError("mask shape does not match requested shape")
    if not np.isfinite(arr).all():
        raise ValueError("mask values must be finite")
    if arr.size and (float(arr.min()) < 0.0 or float(arr.max()) > 1.0):
        raise ValueError("mask values must be in [0, 1]")
    return np.ascontiguousarray(arr)


def combine_masks(*masks, mode="union"):
    if not masks:
        raise ValueError("at least one mask is required")
    arrays=[validate_mask(m) for m in masks]
    if any(a.shape != arrays[0].shape for a in arrays[1:]):
        raise ValueError("all masks must have identical shapes")
    if mode == "union":
        out=np.maximum.reduce(arrays)
    elif mode == "intersection":
        out=np.minimum.reduce(arrays)
    elif mode == "subtract":
        out=np.clip(arrays[0] - np.maximum.reduce(arrays[1:]),0.0,1.0)
    else:
        raise ValueError("mode must be union, intersection or subtract")
    return np.ascontiguousarray(out,dtype=np.float32)


def apply_mask(layer, mask):
    image=np.asarray(layer)
    alpha=validate_mask(mask,shape=image.shape[:2])
    if image.ndim != 3 or image.shape[2] not in (3,4):
        raise ValueError("layer must be HxWx3 or HxWx4")
    out=image.astype(np.float32,copy=True)
    if out.shape[2] == 3:
        out *= alpha[...,None]
    else:
        out[...,3] *= alpha
    return out
