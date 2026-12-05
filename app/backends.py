"""Two generation tiers behind one interface. Use the least compute that does the job.

small -> Stable Audio 3 small-music, local (Apple Silicon MPS/CPU). Free, ~1s. Default for everything.
large -> Stable Audio 3.0 Large via the Stability REST API, ~$0.08/gen. Only for polishing a layer.

Every backend takes a GenRequest and returns float32 audio shaped (2, n) at SR.
"""
from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import httpx
import numpy as np
import soundfile as sf

SR = 44100


@dataclass
class GenRequest:
    prompt: str
    duration: float
    init_audio: Optional[np.ndarray] = None  # (2, n) float32 at SR
    # 1.0 = ignore init audio entirely, 0.1 = stay very close to it
    strength: float = 1.0
    seed: int = -1
    # punch-in: regenerate only [mask_start, mask_end) seconds of inpaint_audio
    inpaint_audio: Optional[np.ndarray] = None
    mask_start: float = 0.0
    mask_end: float = 0.0


class BackendError(RuntimeError):
    pass


# ---------- helpers ----------

def to_stereo(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    while a.ndim > 2:  # drop batch dims
        a = a[0]
    if a.ndim == 1:
        a = np.stack([a, a])
    if a.shape[0] > a.shape[1]:  # (n, ch) -> (ch, n)
        a = a.T
    if a.shape[0] == 1:
        a = np.concatenate([a, a])
    return np.ascontiguousarray(a[:2])


def wav_bytes(audio: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio.T, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def read_wav(data: bytes) -> np.ndarray:
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.T
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return to_stereo(y)


def tile_to(audio: np.ndarray, n: int) -> np.ndarray:
    if audio.shape[1] >= n:
        return audio[:, :n]
    reps = int(np.ceil(n / audio.shape[1]))
    return np.tile(audio, (1, reps))[:, :n]


# ---------- small: local Stable Audio 3 ----------

class LocalBackend:
    """Runs a Stable Audio 3 open-weights model in this process."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from stable_audio_3 import StableAudioModel  # installed from the cloned repo
            self._model = StableAudioModel.from_pretrained(self.model_name)
        return self._model

    def warm(self):
        with self._lock:
            self._load()

    def generate(self, req: GenRequest) -> np.ndarray:
        import torch

        with self._lock:  # one generation at a time on the GPU
            model = self._load()
            kwargs = dict(prompt=req.prompt, duration=float(req.duration), seed=req.seed)
            if req.init_audio is not None and req.strength < 1.0:
                t = torch.from_numpy(np.ascontiguousarray(req.init_audio))
                kwargs["init_audio"] = init_audio_arg(t, SR)
                kwargs["init_noise_level"] = float(req.strength)
            if req.inpaint_audio is not None:
                t = torch.from_numpy(np.ascontiguousarray(req.inpaint_audio))
                kwargs["inpaint_audio"] = init_audio_arg(t, SR)
                kwargs["inpaint_mask_start_seconds"] = float(req.mask_start)
                kwargs["inpaint_mask_end_seconds"] = float(req.mask_end)
            out = model.generate(**kwargs)
        return to_stereo(_tensor_to_np(out))


def init_audio_arg(tensor, sr):
    """stable_audio_3 takes audio inputs as (sample_rate, tensor) — verified in model.py."""
    return (sr, tensor)


def _tensor_to_np(out):
    if isinstance(out, dict):
        out = out.get("audio", next(iter(out.values())))
    if isinstance(out, (tuple, list)):
        tensors = [o for o in out if hasattr(o, "shape")]
        out = tensors[0] if tensors else out[0]
    if hasattr(out, "detach"):
        out = out.detach().float().cpu().numpy()
    return np.asarray(out, dtype=np.float32)


# ---------- large: Stability REST API ----------

class StabilityBackend:
    BASE = "https://api.stability.ai/v2beta"

    def __init__(self, api_key: str):
        self.key = api_key

    def generate(self, req: GenRequest) -> np.ndarray:
        """One automatic retry: the API occasionally answers 500 "Generation Failed"."""
        try:
            return self._generate_once(req)
        except BackendError as e:
            if "500" not in str(e) and "timed out" not in str(e):
                raise
            return self._generate_once(req)

    def _generate_once(self, req: GenRequest) -> np.ndarray:
        headers = {"authorization": f"Bearer {self.key}", "accept": "audio/*"}
        # the API rounds duration down to whole seconds: ask for a bit extra, we trim later
        duration = max(1.0, min(380.0, float(np.ceil(req.duration)) + 1.0))
        data = {"prompt": req.prompt, "duration": f"{duration:.0f}",
                "output_format": "wav", "model": "stable-audio-3"}
        if req.seed >= 0:
            data["seed"] = str(req.seed)
        files = None
        if req.inpaint_audio is not None:
            n = max(req.inpaint_audio.shape[1], int(6.2 * SR))  # API needs >= 6 s
            src = tile_to(req.inpaint_audio, n)
            files = {"audio": ("src.wav", wav_bytes(src), "audio/wav")}
            data["mask_start"] = f"{req.mask_start:.2f}"
            data["mask_end"] = f"{req.mask_end:.2f}"
            data["duration"] = f"{np.ceil(n / SR):.0f}"
            endpoint = "inpaint"
        elif req.init_audio is not None and req.strength < 1.0:
            # API needs 6..380s of input audio: tile short loops up to >= 6s
            n = max(req.init_audio.shape[1], int(6.2 * SR))
            init = tile_to(req.init_audio, n)
            files = {"audio": ("init.wav", wav_bytes(init), "audio/wav")}
            data["strength"] = f"{req.strength:.2f}"
            data["duration"] = f"{max(duration, np.ceil(n / SR)):.0f}"
            endpoint = "audio-to-audio"
        else:
            endpoint = "text-to-audio"

        with httpx.Client(timeout=60) as c:
            r = c.post(f"{self.BASE}/audio/stable-audio/{endpoint}", headers=headers,
                       data=data, files=files)
            if r.status_code == 200:  # some deployments answer synchronously
                return read_wav(r.content)
            if r.status_code != 202:
                raise BackendError(f"Stability {r.status_code}: {r.text[:300]}")
            gen_id = r.json()["id"]
            deadline = time.time() + 120
            while time.time() < deadline:
                time.sleep(1.0)
                p = c.get(f"{self.BASE}/audio/results/{gen_id}", headers=headers)
                if p.status_code == 200:
                    return read_wav(p.content)
                if p.status_code != 202:
                    raise BackendError(f"Stability poll {p.status_code}: {p.text[:300]}")
        raise BackendError("Stability generation timed out")


# ---------- tier registry ----------

class Tiers:
    def __init__(self):
        self.small = LocalBackend("small-music")
        key = os.getenv("STABILITY_API_KEY", "").strip()
        self.large = StabilityBackend(key) if key else None
        # spend guard: paid generations per server run (~$0.08 each); then small only
        self.large_budget = int(os.getenv("MAX_LARGE_GENERATIONS", "25"))
        self.large_used = 0
        self._count_lock = threading.Lock()

    def status(self) -> dict:
        return {
            "small": {"ok": True, "via": "this Mac, free"},
            "large": {"ok": self.large is not None and self.large_used < self.large_budget,
                      "via": ("set STABILITY_API_KEY" if not self.large else
                              f"Stability API, polish only ({self.large_budget - self.large_used} left)"
                              if self.large_used < self.large_budget else "budget used — small only"),
                      "used": self.large_used, "budget": self.large_budget},
        }

    def get(self, tier: str):
        """Returns (backend, tier_actually_used). Falls back to small if large isn't configured."""
        if tier == "large" and self.large is not None:
            with self._count_lock:
                if self.large_used < self.large_budget:
                    self.large_used += 1
                    return self.large, "large"
        return self.small, "small"
