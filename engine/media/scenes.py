"""Low-resolution CPU scene-boundary and motion candidate analysis."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class SceneAnalysis:
    sample_rate: float
    sample_times: tuple[float, ...]
    cut_scores: tuple[float, ...]
    cut_times: tuple[float, ...]
    motion_scores: tuple[float, ...]
    def to_dict(self):
        return asdict(self)


def analyze_sampled_frames(frames: np.ndarray, sample_rate: float, *,
                           cut_threshold: float = 0.34,
                           min_scene_seconds: float = 0.8) -> SceneAnalysis:
    """Analyze T×H×W×3 RGB samples; motion_scores are raw frame-change proxies (0..1)."""
    data = np.asarray(frames)
    if data.ndim != 4 or data.shape[-1] != 3 or data.shape[0] < 2:
        raise ValueError("frames must have shape (T,H,W,3) with T >= 2")
    if data.shape[1] < 8 or data.shape[2] < 8:
        raise ValueError("sampled frames must be at least 8x8")
    if not np.all(np.isfinite(data)):
        raise ValueError("frames contain non-finite values")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not 0 < cut_threshold <= 2 or min_scene_seconds <= 0:
        raise ValueError("invalid cut threshold or minimum scene duration")
    rgb = data.astype(np.float32) / (255.0 if data.max() > 1.0 else 1.0)
    # Normalize color histograms per channel; compare adjacent samples by mean
    # chi-square distance, robust to modest camera movement within a scene.
    histograms = []
    for frame in rgb:
        channels = []
        for channel in range(3):
            hist, _ = np.histogram(frame[..., channel], bins=16, range=(0.0, 1.0))
            hist = hist.astype(np.float32)
            hist /= max(float(hist.sum()), 1.0)
            channels.append(hist)
        histograms.append(np.stack(channels))
    histograms = np.stack(histograms)
    left, right = histograms[:-1], histograms[1:]
    chi = 0.5 * np.sum((left-right)**2 / (left+right+1e-6), axis=(1,2)) / 3.0
    pixel_delta = np.mean(np.abs(rgb[1:] - rgb[:-1]), axis=(1,2,3))
    # Blend distribution change and raw visual change; keep motion as a separate cue.
    scores = np.clip(0.75 * chi + 0.25 * pixel_delta, 0.0, 1.0)
    # Keep raw mean frame change (0..1). The old /0.20 + clip saturated
    # most anime cuts and made different clips look equally "max dynamic".
    # This is a visual-change proxy, not semantic character motion.
    motion = np.clip(pixel_delta, 0.0, 1.0)
    min_gap = max(1, int(round(min_scene_seconds * sample_rate)))
    candidates = []
    for idx in range(1, len(scores)-1):
        if scores[idx] >= cut_threshold and scores[idx] >= scores[idx-1] and scores[idx] > scores[idx+1]:
            if not candidates or idx - candidates[-1] >= min_gap:
                candidates.append(idx)
            elif scores[idx] > scores[candidates[-1]]:
                candidates[-1] = idx
    times = np.arange(len(data), dtype=np.float64) / sample_rate
    return SceneAnalysis(
        sample_rate=float(sample_rate),
        sample_times=tuple(float(x) for x in times),
        cut_scores=tuple(float(x) for x in scores),
        cut_times=tuple(float(times[i+1]) for i in candidates),
        motion_scores=tuple(float(x) for x in motion),
    )
