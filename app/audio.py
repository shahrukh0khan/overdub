"""Music analysis and loop conforming: key/tempo detection, tempo-locking and
trimming generated audio so every layer loops in time with the others."""
from __future__ import annotations

import numpy as np

from .backends import SR, tile_to

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_key(audio: np.ndarray) -> str | None:
    import librosa

    mono = audio.mean(0)
    if np.sqrt(np.mean(mono ** 2)) < 1e-3:
        return None
    chroma = librosa.feature.chroma_cqt(y=mono, sr=SR).mean(axis=1)
    best, best_r = None, -2.0
    for i in range(12):
        for profile, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            r = np.corrcoef(chroma, np.roll(profile, i))[0, 1]
            if r > best_r:
                best, best_r = f"{_NOTES[i]} {mode}", r
    return best


def estimate_bpm(audio: np.ndarray) -> float | None:
    import librosa

    mono = audio.mean(0)
    if mono.shape[0] < SR * 2:
        return None
    tempo, _ = librosa.beat.beat_track(y=mono, sr=SR)
    tempo = float(np.atleast_1d(tempo)[0])
    return tempo if tempo > 0 else None


def conform(audio: np.ndarray, target_n: int, bpm: float, align_start: bool,
            stretch: bool = True) -> np.ndarray:
    """Optionally tempo-lock to bpm and start on the first onset; cut to exactly one loop."""
    import librosa

    est = estimate_bpm(audio) if stretch else None
    if est:
        cand = min((est, est * 2, est / 2), key=lambda c: abs(c - bpm))
        rate = bpm / cand
        if 0.85 < rate < 1.18 and abs(rate - 1) > 0.01:
            audio = np.stack([librosa.effects.time_stretch(ch, rate=rate) for ch in audio])

    if align_start:
        onsets = librosa.onset.onset_detect(y=audio.mean(0), sr=SR, units="samples")
        beat = int(SR * 60 / bpm)
        if len(onsets) and 0 < onsets[0] < beat:
            audio = audio[:, onsets[0]:]

    audio = tile_to(audio, target_n).copy()
    # tiny fades so the loop seam doesn't click
    f_in, f_out = int(0.003 * SR), int(0.015 * SR)
    audio[:, :f_in] *= np.linspace(0, 1, f_in)
    audio[:, -f_out:] *= np.linspace(1, 0, f_out)
    peak = np.abs(audio).max()
    if peak > 0:
        audio *= 0.9 / peak
    return audio.astype(np.float32)


def mix(layers: list[tuple[np.ndarray, float]], n: int) -> np.ndarray:
    out = np.zeros((2, n), dtype=np.float32)
    for audio, gain in layers:
        out += tile_to(audio, n) * gain
    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def splice(original: np.ndarray, replacement: np.ndarray, start: int, end: int,
           fade: int = int(0.02 * SR)) -> np.ndarray:
    """Replace original[start:end] with replacement[start:end], with short crossfades
    so the punched-in bars join seamlessly. Level-matched to the original."""
    out = original.copy()
    seg = replacement[:, start:end].copy()
    o_rms = np.sqrt(np.mean(original[:, start:end] ** 2)) + 1e-9
    r_rms = np.sqrt(np.mean(seg ** 2)) + 1e-9
    seg *= min(4.0, o_rms / r_rms)
    out[:, start:end] = seg
    f = min(fade, (end - start) // 4)
    if f > 0:
        ramp = np.linspace(0, 1, f)
        if start - f >= 0:
            out[:, start - f:start] = original[:, start - f:start] * (1 - ramp) + replacement[:, start - f:start] * ramp * min(4.0, o_rms / r_rms)
        if end + f <= original.shape[1]:
            out[:, end:end + f] = replacement[:, end:end + f] * (1 - ramp) * min(4.0, o_rms / r_rms) + original[:, end:end + f] * ramp
    return out.astype(np.float32)
