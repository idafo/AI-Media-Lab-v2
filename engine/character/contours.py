"""Lightweight mask-boundary extraction for character part mattes."""
import numpy as np
from .masks import validate_mask


def mask_contour(mask, threshold=0.5):
    """Return a binary 4-neighbour boundary map without altering the source mask."""
    if not np.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    src=validate_mask(mask) >= float(threshold)
    edge=np.zeros(src.shape,dtype=np.uint8)
    if src.shape[0] < 3 or src.shape[1] < 3:
        return edge
    inner=src[1:-1,1:-1]
    eroded=(inner & src[:-2,1:-1] & src[2:,1:-1] &
            src[1:-1,:-2] & src[1:-1,2:])
    edge[1:-1,1:-1]=(inner & ~eroded).astype(np.uint8)
    edge[0,:]=src[0,:].astype(np.uint8)
    edge[-1,:]=src[-1,:].astype(np.uint8)
    edge[:,0]=np.maximum(edge[:,0],src[:,0].astype(np.uint8))
    edge[:,-1]=np.maximum(edge[:,-1],src[:,-1].astype(np.uint8))
    return edge
