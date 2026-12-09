"""The band: one loop, a stack of layers, and the rules for adding to it."""
from __future__ import annotations

import functools
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from . import audio as A
from .backends import SR, GenRequest, Tiers, read_wav, tile_to

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

TIERS = ("small", "large")


@functools.cache
def claude_available() -> bool:
    """True when a bandleader LLM credential is configured (Anthropic or Ollama),
    so front ends can show the prompt box / chat only when it can answer.
    Checked once: keys come from .env at start-up."""
    try:
        from .llm import client, settings
        cfg = settings()
        if cfg.provider == "ollama":
            return bool(cfg.api_key)
        c = client(cfg)
        return bool(c.api_key or getattr(c, "auth_token", None) or getattr(c, "credentials", None))
    except Exception:
        return False
GENRES = ("folk", "classical", "lo-fi", "funk", "house", "jazz", "rock", "ambient")

# Default sound per common instrument (Stable Audio prompt-guide style), and what it
# should listen to. Tuned at the 15:00 listening tests.
PRESETS = {
    "drums": ("a tight, punchy acoustic drum kit track, steady groove", "none"),
    "bass": ("a warm electric bass track, round tone, locked to the groove", "input"),
    "keys": ("a mellow electric piano track, soft chords", "input"),
    "pad": ("a lush ambient synth pad track, slow attack, wide", "none"),
    "lead": ("an expressive lead synth track, melodic phrases", "input"),
    "guitar": ("a clean electric guitar track, rhythmic chords", "input"),
    "strings": ("a warm string section track, legato", "input"),
    "percussion": ("a shaker and conga percussion track, light groove", "none"),
}


# Genre versions of the presets: same instrument role and follow mode, a sound that fits
# the genre (classical "bass" is a double bass, not an electric bass). Missing entries
# fall back to PRESETS.
GENRE_PRESETS = {
    "classical": {
        "drums": "an orchestral percussion track, timpani and bass drum, soft rolls and accents",
        "bass": "a double bass track, bowed arco, warm and woody, chamber orchestra",
        "keys": "a grand piano track, classical, flowing arpeggios, concert hall",
        "pad": "a string orchestra track, soft sustained chords, slow swells",
        "lead": "a solo flute track, lyrical classical melody",
        "guitar": "a classical nylon-string guitar track, fingerpicked arpeggios",
        "strings": "a chamber string quartet track, legato, expressive",
        "percussion": "an orchestral percussion track, triangle and soft cymbal swells",
    },
    "folk": {
        "drums": "a brushed drum kit and cajon track, gentle folk groove",
        "bass": "an upright double bass track, plucked, warm, folk",
        "keys": "an upright piano track, simple warm chords, folk",
        "pad": "a harmonium track, warm sustained drone",
        "lead": "a tin whistle track, lilting folk melody",
        "guitar": "an acoustic steel-string guitar track, strummed, folk",
        "strings": "a fiddle and cello track, warm folk ensemble",
        "percussion": "a bodhran and tambourine track, light folk groove",
    },
    "jazz": {
        "drums": "a jazz drum kit track, brushes on snare, swinging ride cymbal",
        "bass": "an upright double bass track, walking bass line, jazzy",
        "keys": "a jazz piano track, swinging comping chords",
        "pad": "a vibraphone track, soft sustained jazz chords",
        "lead": "a tenor saxophone track, smooth melodic jazz phrases",
        "guitar": "a hollow-body jazz guitar track, mellow chord comping",
    },
    "lo-fi": {
        "drums": "a dusty lo-fi hip hop drum track, laid-back boom bap, vinyl crackle",
        "bass": "a mellow round bass track, lo-fi, soft and warm",
        "keys": "a lo-fi electric piano track, warm, slightly detuned, tape saturation",
        "guitar": "a lo-fi clean electric guitar track, jazzy chords, tape warmth",
    },
    "funk": {
        "drums": "a tight funk drum kit track, syncopated, ghost notes on snare",
        "bass": "a funky slap bass track, tight and dry",
        "keys": "a clavinet track, funky rhythmic stabs",
        "lead": "a brass section track, punchy funk stabs",
        "guitar": "a funk electric guitar track, choppy muted sixteenth-note strumming",
    },
    "house": {
        "drums": "a four-on-the-floor house drum track, punchy kick, crisp hi-hats, claps",
        "bass": "a deep house synth bass track, groovy, sub-heavy",
        "keys": "a house piano track, uplifting stab chords",
        "pad": "a warm analog synth pad track, wide, filtered",
        "lead": "a plucky synth lead track, catchy, house",
        "percussion": "a house percussion track, shakers and bongos, driving",
    },
    "rock": {
        "drums": "a hard-hitting rock drum kit track, big snare, crash cymbals",
        "bass": "a driving electric bass track, picked, gritty",
        "keys": "a rock organ track, overdriven, gritty chords",
        "lead": "a lead electric guitar track, overdriven, melodic",
        "guitar": "a distorted electric guitar track, power chords, overdriven",
    },
    "ambient": {
        "drums": "a soft ambient percussion track, sparse, distant, reverb-soaked",
        "bass": "a deep sub bass drone track, slow, warm",
        "keys": "a soft felt piano track, sparse notes, lots of reverb",
        "lead": "an ethereal synth lead track, slow glides, airy",
        "guitar": "an ambient electric guitar track, swelling notes, long delay and reverb",
    },
}


# Common names for each role, so "timpani" counts as percussion (and plays text-only like it).
ROLE_ALIASES = {
    "drums": ("drum", "kit", "breakbeat"),
    "bass": ("contrabass",),
    "keys": ("piano", "organ", "rhodes", "clavinet", "harpsichord", "vibraphone", "celesta", "synth chords"),
    "pad": ("drone", "atmosphere", "texture"),
    "lead": ("flute", "sax", "clarinet", "oboe", "bassoon", "trumpet", "horn", "whistle", "melody"),
    "guitar": ("ukulele", "banjo", "mandolin", "harp"),
    "strings": ("violin", "viola", "cello", "fiddle", "quartet"),
    "percussion": ("timpani", "cajon", "bodhran", "shaker", "conga", "bongo", "tabla", "tambourine",
                   "triangle", "glockenspiel", "marimba", "xylophone"),
}


def role_of(instrument: str) -> str | None:
    """The role an instrument name fills ("double bass" -> "bass", "timpani" -> "percussion")."""
    key = (instrument or "").strip().lower().rstrip("0123456789").rstrip(" -")
    if not key:
        return None
    if key.endswith(("drum", "drums")):  # "bass drum", "snare drum"
        return "drums"
    for name in PRESETS:  # role words first: "double bass" is bass
        if name in key or key in name:
            return name
    for name, words in ROLE_ALIASES.items():
        if any(w in key for w in words):
            return name
    return None


def preset_for(instrument: str, style: str = "") -> tuple[str, str] | None:
    """(description, follow) for a known instrument, in the session genre's version if
    there is one. style can be free text: "dark classical" uses the classical presets."""
    key = instrument.strip().lower()
    style = (style or "").lower()
    for name, (desc, follow) in PRESETS.items():
        if name in key or key in name:
            for genre, sounds in GENRE_PRESETS.items():
                if genre in style and name in sounds:
                    return sounds[name], follow
            return desc, follow
    return None
FOLLOW = ("mix", "input", "none")


@dataclass
class Layer:
    id: str
    name: str
    source: str  # "you" or "ai"
    audio: np.ndarray
    prompt: str = ""
    description: str = ""
    tier: str = ""
    follow: str = "none"
    strength: float = 1.0
    seed: int = -1
    gain_db: float = 0.0
    muted: bool = False
    version: int = 1
    gen_seconds: float = 0.0
    base: Optional[np.ndarray] = None  # imported from a front-end slot: its original audio

    @property
    def gain(self) -> float:
        return 0.0 if self.muted else float(10 ** (self.gain_db / 20))

    def to_json(self) -> dict:
        return {
            "id": self.id, "name": self.name, "source": self.source,
            "prompt": self.prompt, "description": self.description,
            "tier": self.tier, "follow": self.follow, "strength": self.strength,
            "gain_db": self.gain_db, "muted": self.muted, "version": self.version,
            "gen_seconds": round(self.gen_seconds, 2),
            "imported": self.base is not None,
            "url": f"/files/{self.id}.wav?v={self.version}",
        }


@dataclass
class Session:
    bpm: float = 100.0
    bars: int = 4
    beats_per_bar: int = 4
    key: Optional[str] = None
    key_source: str = "auto"  # auto = detected from each take, user = typed, off = cleared by you
    style: str = ""
    chords: list[str] = field(default_factory=list)   # detected per bar from your playing
    feel: str = ""                                      # e.g. "busy rhythm, high register"
    layers: list[Layer] = field(default_factory=list)

    @property
    def loop_seconds(self) -> float:
        return self.bars * self.beats_per_bar * 60.0 / self.bpm

    @property
    def loop_n(self) -> int:
        return int(round(self.loop_seconds * SR))


class Band:
    def __init__(self):
        self.s = Session()
        self.tiers = Tiers()
        self._lock = threading.RLock()
        self.log: list[str] = []

    # ---------- state ----------

    def state(self) -> dict:
        s = self.s
        return {
            "bpm": s.bpm, "bars": s.bars, "beats_per_bar": s.beats_per_bar,
            "loop_seconds": round(s.loop_seconds, 3), "key": s.key, "key_source": s.key_source, "style": s.style,
            "chords": s.chords, "feel": s.feel,
            "layers": [l.to_json() for l in s.layers],
            "tiers": self.tiers.status(),
            "chat": {"ok": claude_available()},
            "genres": list(GENRES), "presets": sorted(PRESETS),
        }

    def configure(self, bpm: float | None = None, bars: int | None = None,
                  key: str | None = None, style: str | None = None) -> None:
        with self._lock:
            recorded = any(l.source == "you" for l in self.s.layers)
            if recorded and ((bpm and float(bpm) != self.s.bpm) or (bars and int(bars) != self.s.bars)):
                raise ValueError("BPM and bars are locked once a loop is recorded — reset to change them")
            if bpm:
                self.s.bpm = float(max(40, min(220, bpm)))
            if bars:
                self.s.bars = int(max(1, min(16, bars)))
            if key is not None:
                key = key.strip()[:40]
                if key.lower() == "auto":  # back to detecting it from your take
                    self.s.key_source = "auto"
                    you = next((l for l in self.s.layers if l.source == "you"), None)
                    self.s.key = A.estimate_key(you.audio) if you is not None else None
                else:  # a key you chose, or "" for no key
                    self.s.key = key or None
                    self.s.key_source = "user" if key else "off"
            if style is not None:
                style = style.strip()[:60]
                self.s.style = "" if style.lower() in ("no genre", "none", "off") else style

    def _check_loop(self, loop_n: int) -> None:
        """Called on commit: the loop may have changed (new tempo/length) while generating."""
        if self.s.loop_n != loop_n:
            raise ValueError("the loop changed while that layer was generating — try again")

    def find(self, layer_id: str) -> Layer:
        for l in self.s.layers:
            if l.id == layer_id or l.name.lower() == layer_id.lower():
                return l
        raise KeyError(f"no layer {layer_id!r}")

    def _save(self, layer: Layer) -> None:
        sf.write(DATA / f"{layer.id}.wav", layer.audio.T, SR, subtype="PCM_16")

    # ---------- your playing ----------

    def set_input(self, wav: bytes, bpm: float | None = None, bars: int | None = None,
                  beats_per_bar: int | None = None) -> Layer:
        """Set the player's loop. External front ends (e.g. Grooves) pass their own tempo
        and metre; bars are inferred from the audio length when not given. A tempo or
        length change clears the AI layers, which no longer fit."""
        try:
            audio = read_wav(wav)
        except Exception as e:
            raise ValueError(f"couldn't read that audio file ({e.__class__.__name__}) — send a WAV") from None
        if audio.shape[1] < SR // 4:
            raise ValueError("that recording is too short")
        with self._lock:
            if bpm or beats_per_bar or bars:
                bpm = float(np.clip(bpm or self.s.bpm, 40, 220))
                bpb = int(np.clip(beats_per_bar or self.s.beats_per_bar, 1, 12))
                bar_s = bpb * 60.0 / bpm
                bars = int(np.clip(bars or round(audio.shape[1] / SR / bar_s), 1, 16))
                if (bpm, bars, bpb) != (self.s.bpm, self.s.bars, self.s.beats_per_bar):
                    self.s.layers = [l for l in self.s.layers if l.source == "you"]
                    self.s.bpm, self.s.bars, self.s.beats_per_bar = bpm, bars, bpb
            audio = A.tile_to(audio, self.s.loop_n)
            peak = np.abs(audio).max()
            if peak > 0:
                audio = audio * (0.9 / peak)
            if self.s.key_source == "auto":  # re-detect on every take; a typed or cleared key stays
                self.s.key = A.estimate_key(audio)
            try:  # chords per bar + feel, for the display and the bandleader
                from .analysis import analyse
                an = analyse(audio, self.s.bpm, self.s.bars, self.s.beats_per_bar, key_hint=self.s.key)
                self.s.chords = [c.name for c in an.chords]
                self.s.feel = f"{an.density} rhythm, {an.register} register"
            except Exception:
                self.s.chords, self.s.feel = [], ""
            existing = [l for l in self.s.layers if l.source == "you"]
            if existing:
                layer = existing[0]
                layer.audio, layer.version = audio, layer.version + 1
            else:
                layer = Layer(id=_id(), name="you", source="you", audio=audio,
                              description="your playing")
                self.s.layers.insert(0, layer)
            self._save(layer)
            return layer

    # ---------- any front-end slot, made editable ----------

    def import_layer(self, wav: bytes, name: str = "", bpm: float | None = None,
                     beats_per_bar: int | None = None) -> Layer:
        """A loop from the front end (your recording, a library loop) becomes an editable
        layer: tweak, vary, redo a bar, polish, or a new take that re-voices it. Its original
        audio is kept, so restore() can always bring it back."""
        try:
            audio = read_wav(wav)
        except Exception as e:
            raise ValueError(f"couldn't read that audio ({e.__class__.__name__})") from None
        if audio.shape[1] < SR // 4:
            raise ValueError("that loop is too short to edit")
        with self._lock:
            if not self.s.layers and bpm:  # first thing in the session: its tempo and length
                bpb = int(np.clip(beats_per_bar or self.s.beats_per_bar, 1, 12))
                self.s.bpm = float(np.clip(bpm, 40, 220))
                self.s.beats_per_bar = bpb
                bar_s = bpb * 60.0 / self.s.bpm
                self.s.bars = int(np.clip(round(audio.shape[1] / SR / bar_s), 1, 16))
            elif bpm and abs(float(bpm) - self.s.bpm) > 1:
                raise ValueError(f"that loop is at {bpm:.0f} BPM and the band at {self.s.bpm:.0f} BPM: "
                                 "set the same tempo first, or reset the band")
            audio = A.tile_to(audio, self.s.loop_n)
            if self.s.key_source == "auto" and not self.s.key:
                self.s.key = A.estimate_key(audio)
            label = re.sub(r"\.(wav|mp3|ogg|flac|aif+)$", "", (name or "").strip(), flags=re.I)[:40]
            layer = Layer(id=_id(), name=self._unique_name(label or "loop"), source="ai",
                          audio=audio, base=audio.copy(), tier="original", follow="none",
                          description="the same instrument playing the same part", strength=0.7)
            self.s.layers.append(layer)
            self._save(layer)
            self._note(f"imported {layer.name} for editing")
            return layer

    def restore(self, layer_id: str) -> Layer:
        """An imported layer back to the audio it came in with."""
        with self._lock:
            layer = self.find(layer_id)
            if layer.base is None:
                raise ValueError(f"{layer.name} was generated here, so it has no original")
            layer.audio, layer.tier = layer.base.copy(), "original"
            layer.version += 1
            self._save(layer)
            self._note(f"restored {layer.name}")
            return layer

    # ---------- AI layers ----------

    def build_prompt(self, instrument: str, description: str) -> str:
        """Stable Audio 3's documented stem format: a leading "TrackType: Instrument" tag
        signals an isolated instrument; BPM goes at the end as free text. Key isn't a
        documented field, so it rides along as plain words."""
        s = self.s
        desc = description.strip() or f"a solo {instrument} track"
        parts = ["TrackType: Instrument"]
        if s.style:
            parts.append(f"Genre: {s.style}")
        parts.append(desc)
        if s.key:
            parts.append(f"in {s.key}")
        return ", ".join(parts) + f" {round(s.bpm)} BPM"

    def _conditioning(self, follow: str, exclude: Layer | None = None) -> np.ndarray | None:
        s = self.s
        if follow == "none":
            return None
        if follow == "input":
            pool = [l for l in s.layers if l.source == "you"]
            if not pool:  # nothing recorded yet: follow the AI layers already playing
                pool = [l for l in s.layers if l is not exclude]
        else:
            pool = [l for l in s.layers if l is not exclude]
        pool = [(l.audio, max(l.gain, 0.0)) for l in pool if l.gain > 0]
        if not pool:
            return None
        return A.mix(pool, s.loop_n)

    def _generate(self, tier: str, prompt: str, init: np.ndarray | None,
                  strength: float, seed: int, loop_n: int, bpm: float,
                  duration: float) -> tuple[np.ndarray, str, float]:
        """Runs WITHOUT the session lock so level/mute/chat stay responsive."""
        backend, used = self.tiers.get(tier)
        # Short generations fade out early (the model writes an "ending"): generate at least
        # two loops / 10 s, with the input repeated to match, and keep the first loop.
        gen = max(duration, min(120.0, max(10.0, 2 * duration)))
        if init is not None:
            init = tile_to(init, int(round(gen * SR)))
        req = GenRequest(prompt=prompt, duration=gen,
                         init_audio=init, strength=strength if init is not None else 1.0,
                         seed=seed)
        t0 = time.time()
        raw = backend.generate(req)
        dt = time.time() - t0
        # audio that followed an input already has its timing: don't stretch it
        text_only = init is None
        audio = A.conform(raw, loop_n, bpm, align_start=text_only, stretch=text_only)
        return audio, used, dt

    def add_layer(self, instrument: str, description: str = "", tier: str = "small",
                  follow: str | None = None, strength: float = 0.82, gain_db: float = -4.0) -> Layer:
        tier = tier if tier in TIERS else "small"
        instrument = (instrument or "").strip()[:40] or "layer"
        description = (description or "")[:300]
        strength = float(np.clip(strength, 0.05, 0.95))
        gain_db = float(np.clip(gain_db, -40, 6))
        preset = preset_for(instrument, self.s.style)
        if not description.strip() and preset:
            description = preset[0]
        if follow not in FOLLOW:  # an unlisted name follows like its role (timpani: text only)
            role = role_of(instrument)
            follow = preset[1] if preset else (PRESETS[role][1] if role else "input")
        with self._lock:  # snapshot what we need, then release
            prompt = self.build_prompt(instrument, description)
            init = self._conditioning(follow)
            loop_n, bpm, dur = self.s.loop_n, self.s.bpm, self.s.loop_seconds
        seed = int(np.random.randint(1, 2**31 - 1))
        audio, used, dt = self._generate(tier, prompt, init, strength, seed, loop_n, bpm, dur)
        with self._lock:
            self._check_loop(loop_n)
            layer = Layer(id=_id(), name=self._unique_name(instrument), source="ai",
                          audio=audio, prompt=prompt, description=description,
                          tier=used, follow=follow if init is not None else "none",
                          strength=strength, seed=seed, gain_db=gain_db, gen_seconds=dt)
            self.s.layers.append(layer)
            self._save(layer)
            # nothing recorded and key on auto: take the key from the first pitched layer
            if (self.s.key_source == "auto" and not self.s.key
                    and not any(l.source == "you" for l in self.s.layers) and follow != "none"):
                self.s.key = A.estimate_key(layer.audio)
            self._note(f"added {layer.name} ({used}, {dt:.1f}s)")
            return layer

    def regenerate(self, layer_id: str, description: str | None = None,
                   tier: str | None = None, variation: float | None = None,
                   follow: str | None = None, strength: float | None = None,
                   tweak: bool = False) -> Layer:
        """variation (0.05-0.95): keep this layer and nudge it. Otherwise a fresh take.
        tweak: the description steers this take only; the layer keeps its own, so a later
        fresh take still knows what it is (tweak words alone carry no instrument)."""
        with self._lock:
            layer = self.find(layer_id)
            if layer.source != "ai":
                raise ValueError("can't regenerate your own playing — re-record it instead")
            tier = tier if tier in TIERS else "small"  # paid tier only when asked for
            desc = layer.description if description is None else description[:300]
            instrument = layer.name.rstrip("0123456789").rstrip(" -")
            prompt = self.build_prompt(instrument, desc)
            if variation is not None:
                # a variation starts from this layer's own audio, but the layer keeps its follow
                # mode, so a later fresh take still listens to the same thing (drums: nothing)
                init, s, new_follow = layer.audio.copy(), float(np.clip(variation, 0.05, 0.95)), layer.follow
            elif layer.base is not None:
                # imported: a new take re-voices the original (same notes and rhythm, new sound)
                init, s, new_follow = layer.base.copy(), strength if strength is not None else layer.strength, layer.follow
            else:
                new_follow = follow if follow in FOLLOW else (layer.follow if layer.follow in FOLLOW else "input")
                s = strength if strength is not None else layer.strength
                init = self._conditioning(new_follow, exclude=layer)
            loop_n, bpm, dur = self.s.loop_n, self.s.bpm, self.s.loop_seconds
        seed = int(np.random.randint(1, 2**31 - 1))
        audio, used, dt = self._generate(tier, prompt, init, s, seed, loop_n, bpm, dur)
        with self._lock:
            self._check_loop(loop_n)
            layer = self.find(layer_id)  # may have been deleted meanwhile -> KeyError
            layer.audio, layer.prompt, layer.tier, layer.seed = audio, prompt, used, seed
            layer.description = layer.description if tweak else desc
            layer.follow = new_follow
            if variation is None:
                layer.strength = s
            layer.version += 1
            layer.gen_seconds = dt
            self._save(layer)
            self._note(f"regenerated {layer.name} ({used}, {dt:.1f}s)")
            return layer

    def punch_in(self, layer_id: str, bar_from: int, bar_to: int | None = None,
                 description: str | None = None, tier: str | None = None) -> Layer:
        """Redo bars bar_from..bar_to (1-based, inclusive) of a layer with inpainting;
        everything outside those bars stays exactly as it was."""
        bar_to = bar_to or bar_from
        with self._lock:
            layer = self.find(layer_id)
            if layer.source != "ai":
                raise ValueError("punch-in works on AI layers — re-record your own part instead")
            s = self.s
            if not (1 <= bar_from <= bar_to <= s.bars):
                raise ValueError(f"bars must be within 1..{s.bars}")
            tier = tier if tier in TIERS else "small"
            instrument = layer.name.rstrip("0123456789").rstrip(" -")
            desc = layer.description if description is None else description
            prompt = self.build_prompt(instrument, desc)
            bar_s = s.beats_per_bar * 60.0 / s.bpm
            m0, m1 = (bar_from - 1) * bar_s, bar_to * bar_s
            source, loop_n, dur = layer.audio.copy(), s.loop_n, s.loop_seconds
        backend, used = self.tiers.get(tier)
        t0 = time.time()
        raw = backend.generate(GenRequest(prompt=prompt, duration=max(2.0, dur),
                                          inpaint_audio=source, mask_start=m0, mask_end=m1,
                                          seed=int(np.random.randint(1, 2**31 - 1))))
        dt = time.time() - t0
        new = A.splice(source, A.tile_to(raw, loop_n), int(m0 * SR), int(m1 * SR))
        with self._lock:
            self._check_loop(loop_n)
            layer = self.find(layer_id)
            layer.audio, layer.tier = new, used
            layer.version += 1
            layer.gen_seconds = dt
            self._save(layer)
            self._note(f"punched in {layer.name} bars {bar_from}-{bar_to} ({used}, {dt:.1f}s)")
            return layer

    def set_layer(self, layer_id: str, gain_db: float | None = None,
                  muted: bool | None = None) -> Layer:
        with self._lock:
            layer = self.find(layer_id)
            if gain_db is not None:
                layer.gain_db = float(np.clip(gain_db, -40, 6))
            if muted is not None:
                layer.muted = bool(muted)
            return layer

    def remove(self, layer_id: str) -> None:
        with self._lock:
            layer = self.find(layer_id)
            self.s.layers.remove(layer)
            self._note(f"removed {layer.name}")

    def clear(self) -> None:
        with self._lock:
            self.s.layers.clear()
            self.s.key, self.s.key_source = None, "auto"
            self.s.chords, self.s.feel = [], ""

    def mix_now(self) -> np.ndarray:
        """Everything audible right now (unmuted layers at their levels), one loop long."""
        with self._lock:
            pool = [(l.audio, l.gain) for l in self.s.layers if l.gain > 0]
            return A.mix(pool, self.s.loop_n) if pool else np.zeros((2, self.s.loop_n), np.float32)

    def export_mix(self) -> Path:
        with self._lock:
            out = A.mix([(l.audio, l.gain) for l in self.s.layers], self.s.loop_n)
            path = DATA / "mix.wav"
            sf.write(path, np.tile(out, (1, 4)).T, SR, subtype="PCM_16")  # 4 loops
            return path

    # ---------- misc ----------

    def _unique_name(self, instrument: str) -> str:
        base = instrument.strip().lower() or "layer"
        names = {l.name for l in self.s.layers}
        if base not in names:
            return base
        i = 2
        while f"{base} {i}" in names:
            i += 1
        return f"{base} {i}"

    def _note(self, msg: str) -> None:
        self.log.append(msg)
        self.log[:] = self.log[-50:]


def _id() -> str:
    return uuid.uuid4().hex[:10]
