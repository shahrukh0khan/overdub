"""Musical analysis of the player's loop, and simple "guide parts" written from it.

Stable Audio only takes text and audio, so the analysis goes back in two ways:
  - as words in the prompt (chords, rhythm feel), and
  - as a plain synth guide track (bass roots, chord pad, kick pattern) that
    Stable Audio re-voices with audio-to-audio.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backends import SR

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _triad_templates():
    out = []
    for root in range(12):
        for quality, third in (("", 4), ("m", 3)):
            t = np.zeros(12)
            t[[root, (root + third) % 12, (root + 7) % 12]] = [1.0, 0.8, 0.8]
            out.append((f"{NOTES[root]}{quality}", root, quality, t / np.linalg.norm(t)))
    return out


TRIADS = _triad_templates()


@dataclass
class Chord:
    name: str
    root: int          # pitch class 0-11
    minor: bool


@dataclass
class Analysis:
    bpm: float
    bars: int
    beats_per_bar: int
    chords: list[Chord] = field(default_factory=list)
    accents: list[int] = field(default_factory=list)   # 16th-note steps with strong onsets
    density: str = "moderate"                          # sparse / moderate / busy
    register: str = "mid"                              # low / mid / high

    @property
    def progression(self) -> str:
        return " | ".join(c.name for c in self.chords)

    def as_text(self) -> str:
        names = []
        for c in self.chords:  # "Am F C G" with repeats collapsed
            if not names or names[-1] != c.name:
                names.append(c.name)
        return f"chord progression {' '.join(names)}, {self.density} rhythm"


def analyse(audio: np.ndarray, bpm: float, bars: int, beats_per_bar: int = 4,
            key_hint: str | None = None) -> Analysis:
    """Chords per bar (chroma vs triad templates), onset accents on a 16th grid,
    rhythmic density and pitch register. Assumes the loop starts on beat 1
    (the count-in guarantees that for real recordings)."""
    import librosa

    mono = audio.mean(0)
    bar_n = int(round(beats_per_bar * 60 / bpm * SR))
    chroma = librosa.feature.chroma_cqt(y=mono, sr=SR, hop_length=512)
    frames_per_bar = bar_n / 512

    # key hint gently favours in-key chords (the melody alone is ambiguous)
    in_key = None
    if key_hint:
        tonic = NOTES.index(key_hint.split()[0])
        scale = [0, 2, 3, 5, 7, 8, 10] if "minor" in key_hint else [0, 2, 4, 5, 7, 9, 11]
        in_key = {(tonic + s) % 12 for s in scale}

    chords = []
    for b in range(bars):
        seg = chroma[:, int(b * frames_per_bar):int((b + 1) * frames_per_bar)]
        if seg.shape[1] == 0:
            chords.append(chords[-1] if chords else Chord("C", 0, False))
            continue
        v = seg.mean(axis=1)
        v = v / (np.linalg.norm(v) + 1e-9)
        best, best_s = None, -1.0
        for name, root, quality, t in TRIADS:
            s = float(v @ t)
            if in_key is not None:
                tones = {root, (root + (3 if quality else 4)) % 12, (root + 7) % 12}
                s += 0.05 * len(tones & in_key)
            if s > best_s:
                best, best_s = Chord(name, root, quality == "m"), s
        chords.append(best)

    # rhythm: onset strength sampled on a 16th-note grid
    steps = bars * beats_per_bar * 4
    env = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=512)
    step_frames = (np.arange(steps) * (bar_n / (beats_per_bar * 4)) / 512).astype(int)
    step_frames = np.clip(step_frames, 0, len(env) - 1)
    grid = np.array([env[max(0, f - 1):f + 2].max() for f in step_frames])
    thr = grid.mean() + grid.std()
    accents = [i for i, g in enumerate(grid) if g > thr]
    per_bar = len(librosa.onset.onset_detect(y=mono, sr=SR)) / bars
    density = "sparse" if per_bar < 3 else "busy" if per_bar > 7 else "moderate"

    # register from the spectral centroid
    cen = float(librosa.feature.spectral_centroid(y=mono, sr=SR).mean())
    register = "low" if cen < 500 else "high" if cen > 1800 else "mid"

    return Analysis(bpm, bars, beats_per_bar, chords, accents, density, register)


# ---------- guide parts: deliberately plain synths for Stable Audio to re-voice ----------

def _midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _tone(freq: float, n: int, harmonics=(1.0, 0.5, 0.25), attack=0.005, decay=None) -> np.ndarray:
    t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(harmonics))
    env = np.minimum(1.0, t / attack)
    if decay:
        env *= np.exp(-t / decay)
    return (y * env).astype(np.float32)


def guide_bass(a: Analysis) -> np.ndarray:
    """Chord root in the bass register (MIDI 33-44), one note per beat."""
    beat_n = int(round(60 / a.bpm * SR))
    out = np.zeros(beat_n * a.beats_per_bar * a.bars, dtype=np.float32)
    for b, chord in enumerate(a.chords):
        midi = 33 + ((chord.root - 9) % 12)  # A1=33 .. G#2=44
        for beat in range(a.beats_per_bar):
            start = (b * a.beats_per_bar + beat) * beat_n
            note = _tone(_midi_hz(midi), int(beat_n * 0.9), decay=0.35)
            out[start:start + len(note)] += note
    return _stereo(out)


def guide_chords(a: Analysis) -> np.ndarray:
    """Sustained triad per bar around middle C."""
    bar_n = int(round(a.beats_per_bar * 60 / a.bpm * SR))
    out = np.zeros(bar_n * a.bars, dtype=np.float32)
    for b, chord in enumerate(a.chords):
        third = 3 if chord.minor else 4
        for interval in (0, third, 7):
            midi = 57 + ((chord.root - 9) % 12) + interval   # voiced from A3 upwards
            out[b * bar_n:(b + 1) * bar_n] += _tone(_midi_hz(midi), bar_n, harmonics=(1.0, 0.3), attack=0.04) * 0.4
    return _stereo(out)


def guide_drums(a: Analysis) -> np.ndarray:
    """Kick on beats 1 and 3 plus the player's strongest accents, hats on 8ths."""
    step_n = int(round(60 / a.bpm / 4 * SR))
    steps = a.bars * a.beats_per_bar * 4
    out = np.zeros(step_n * steps, dtype=np.float32)
    kick_t = np.arange(int(0.15 * SR)) / SR
    kick = (np.sin(2 * np.pi * (50 + 80 * np.exp(-kick_t * 30)) * kick_t) * np.exp(-kick_t * 18)).astype(np.float32)
    rng = np.random.default_rng(0)
    hat = (rng.standard_normal(int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / (0.006 * SR)) * 0.25).astype(np.float32)
    kicks = {i for i in range(steps) if i % 16 in (0, 8)} | set(a.accents)
    for i in range(steps):
        s = i * step_n
        if i in kicks:
            out[s:s + len(kick)] += kick[: len(out) - s]
        if i % 2 == 0:
            out[s:s + len(hat)] += hat[: len(out) - s]
    return _stereo(out)


def _stereo(mono: np.ndarray) -> np.ndarray:
    peak = np.abs(mono).max()
    if peak > 0:
        mono = mono * (0.8 / peak)
    return np.stack([mono, mono]).astype(np.float32)


def mix_profile(audio: np.ndarray, bpm: float, beats_per_bar: int = 4) -> dict:
    """What the current mix has and lacks, as numbers plus plain-language gaps, so an
    arranger that can't hear (Claude, or the fallback rules) can pick the next part."""
    import librosa

    mono = audio.mean(0) if audio.ndim > 1 else audio
    if not np.any(mono):
        return {"low_pct": 0, "mid_pct": 0, "high_pct": 0, "beat_strength": 0.0,
                "onsets_per_beat": 0.0, "sustain": 0.0, "gaps": ["the mix is silent"]}
    S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    tot = S.sum() + 1e-12
    low = 100 * S[f < 200].sum() / tot
    mid = 100 * S[(f >= 200) & (f < 2000)].sum() / tot
    high = 100 * S[f >= 2000].sum() / tot

    hop = 512
    env = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=hop)
    beat_frames = SR * 60.0 / bpm / hop
    n_beats = max(1, int(len(env) / beat_frames))
    on = [env[int(round(k * beat_frames))] for k in range(n_beats) if int(round(k * beat_frames)) < len(env)]
    off = [env[int(round((k + 0.5) * beat_frames))] for k in range(n_beats)
           if int(round((k + 0.5) * beat_frames)) < len(env)]
    beat_strength = float(np.mean(on) / (np.mean(env) + 1e-9)) if on else 0.0
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=hop)
    onsets_per_beat = len(onsets) / n_beats

    rms = librosa.feature.rms(y=mono, hop_length=hop)[0]
    sustain = float(np.mean(rms > 0.3 * rms.max()))

    gaps = []
    if low < 12:
        gaps.append("little low end (nothing holding the bottom)")
    if beat_strength < 1.4:
        gaps.append("no clear beat on the pulse")
    if mid < 35:
        gaps.append("thin in the middle (no chords or harmony)")
    if sustain < 0.5:
        gaps.append("lots of gaps, no sustained part")
    if onsets_per_beat > 2.5:
        gaps.append("already rhythmically busy")
    if high < 4:
        gaps.append("little top end or shimmer")
    return {"low_pct": round(low), "mid_pct": round(mid), "high_pct": round(high),
            "beat_strength": round(beat_strength, 2), "onsets_per_beat": round(onsets_per_beat, 2),
            "sustain": round(sustain, 2), "gaps": gaps}
