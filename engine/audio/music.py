"""CPU-only music analysis: spectral-flux onset candidates and tempo hypotheses.

Input is a mono floating-point waveform. Decoding/container I/O lives in the CLI;
this module has no subprocess, file-system, GPU, or rendering side effects.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MusicAnalysis:
    sample_rate: int
    duration_seconds: float
    hop_samples: int
    frame_times: tuple[float, ...]
    onset_strength: tuple[float, ...]
    onset_times: tuple[float, ...]
    tempo_candidates_bpm: tuple[float, ...]
    bpm: float | None
    beat_times: tuple[float, ...]
    section_times: tuple[float, ...]
    energy_curve: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("audio must be a non-empty mono waveform")
    if not isinstance(sample_rate, int) or sample_rate < 1000:
        raise ValueError("sample_rate must be an integer >= 1000")
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio contains non-finite samples")
    return audio


def _frame_rms(audio: np.ndarray, frame: int, hop: int) -> np.ndarray:
    count = max(1, 1 + max(0, len(audio) - frame) // hop)
    padded = np.pad(audio, (0, max(0, (count - 1) * hop + frame - len(audio))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop][:count]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)


def analyze_music(samples: np.ndarray, sample_rate: int, *,
                  frame_size: int = 2048, hop_size: int = 512,
                  min_bpm: float = 65.0, max_bpm: float = 190.0) -> MusicAnalysis:
    """Estimate onsets, plausible tempos, beat phase and coarse energy sections.

    Tempo is a ranked hypothesis, not a guaranteed musical meter. Half/double-time
    alternatives are retained in candidates to avoid pretending BPM is unambiguous.
    """
    audio = _validate_audio(samples, sample_rate)
    if frame_size < 256 or hop_size < 1 or hop_size > frame_size:
        raise ValueError("invalid frame_size/hop_size")
    if not (20 <= min_bpm < max_bpm <= 300):
        raise ValueError("invalid BPM range")
    if len(audio) < frame_size:
        audio = np.pad(audio, (0, frame_size - len(audio)))

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_size)[::hop_size]
    window = np.hanning(frame_size).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
    # Positive spectral differences suppress stationary tones and emphasize attacks.
    flux = np.maximum(0.0, np.diff(spectrum, axis=0, prepend=spectrum[:1])).sum(axis=1)
    if flux.size:
        scale = float(np.percentile(flux, 95))
        if scale > 1e-12:
            flux = flux / scale
    # Light smoothing avoids treating one broadband transient as several onsets.
    if flux.size >= 3:
        flux = np.convolve(flux, np.array([0.2, 0.6, 0.2]), mode="same")
    times = np.arange(len(flux), dtype=np.float64) * hop_size / sample_rate
    duration = len(audio) / sample_rate

    # Local-maximum onset picker with adaptive threshold and refractory interval.
    threshold = max(float(np.mean(flux) + 0.8 * np.std(flux)), 0.12)
    min_gap = max(1, round(0.09 * sample_rate / hop_size))
    peaks = []
    last = -min_gap
    for i in range(1, len(flux) - 1):
        if i - last >= min_gap and flux[i] >= threshold and flux[i] >= flux[i-1] and flux[i] > flux[i+1]:
            peaks.append(i)
            last = i
    onset_times = tuple(float(times[i]) for i in peaks)

    # Autocorrelation of onset envelope; rank tempo hypotheses in requested range.
    centered = flux - (float(np.mean(flux)) if flux.size else 0.0)
    # FFT autocorrelation avoids quadratic-time np.correlate on long soundtracks.
    if len(centered) and float(np.max(flux)) > 1e-8:
        fft_size = 1 << (2 * len(centered) - 1).bit_length()
        spectrum_flux = np.fft.rfft(centered, n=fft_size)
        ac = np.fft.irfft(spectrum_flux * np.conjugate(spectrum_flux), n=fft_size)[:len(centered)]
    else:
        ac = np.zeros(0, dtype=np.float64)
    frame_rate = sample_rate / hop_size
    lag_lo = max(1, int(math.floor(60.0 * frame_rate / max_bpm)))
    lag_hi = min(len(ac) - 1, int(math.ceil(60.0 * frame_rate / min_bpm)))
    scored = []
    if lag_hi >= lag_lo and len(ac) > 2 and float(np.max(ac[lag_lo:lag_hi+1])) > 1e-8:
        for lag in range(lag_lo, lag_hi + 1):
            bpm_value = 60.0 * frame_rate / lag
            scored.append((float(ac[lag]), bpm_value, lag))
    scored.sort(reverse=True)
    candidates = []
    for _, value, lag in scored:
        if all(abs(value - old) > 2.5 for old in candidates):
            candidates.append(value)
        if len(candidates) == 5:
            break

    bpm = candidates[0] if candidates and candidates[0] > 0 else None
    beat_times: tuple[float, ...] = ()
    if bpm is not None and len(flux):
        period = 60.0 / bpm
        # Choose phase maximizing accumulated onset strength; evaluate one hop grid.
        offsets = np.arange(0.0, period, hop_size / sample_rate)
        best_score, best_phase = -1.0, 0.0
        for phase in offsets:
            beat_idx = np.rint((np.arange(0.0, duration, period) + phase) * frame_rate).astype(int)
            beat_idx = beat_idx[(beat_idx >= 0) & (beat_idx < len(flux))]
            score = float(flux[beat_idx].sum()) if len(beat_idx) else 0.0
            if score > best_score:
                best_score, best_phase = score, float(phase)
        beat_times = tuple(float(x) for x in np.arange(best_phase, duration, period))

    # Coarse 8-second energy summaries; section boundaries are large relative changes.
    rms = _frame_rms(audio, frame_size, hop_size)
    energy = []
    block = max(1, round(8.0 * sample_rate / hop_size))
    for start in range(0, len(rms), block):
        energy.append(float(np.sqrt(np.mean(rms[start:start+block] ** 2))))
    sections = [0.0]
    for i in range(1, len(energy)):
        prev = max(energy[i-1], 1e-6)
        if abs(energy[i] - energy[i-1]) / prev >= 0.45:
            sections.append(float(i * 8.0))
    return MusicAnalysis(
        sample_rate=sample_rate, duration_seconds=float(duration),
        hop_samples=hop_size, frame_times=tuple(float(x) for x in times),
        onset_strength=tuple(float(x) for x in flux),
        onset_times=onset_times, tempo_candidates_bpm=tuple(float(x) for x in candidates),
        bpm=float(bpm) if bpm is not None else None, beat_times=beat_times,
        section_times=tuple(sections), energy_curve=tuple(energy),
    )
