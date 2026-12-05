# Overdub

**Play a loop. An AI band joins in, one instrument at a time, and you can talk to it.**

Music Hackspace London, 5–6 Dec 2026 · Stability AI challenge (Stable Audio 3).

You record one loop (any instrument, voice, beatbox) against a click. Overdub keeps it
looping and stacks generated instruments on top. Each new part is conditioned on what's
already playing (Stable Audio 3 audio-to-audio), so the bass follows your rhythm and
harmony instead of being a random clip in the same key. The loop never stops: new and
regenerated layers drop in on the beat.

A Claude "bandleader" agent decides what to add next, writes the sound descriptions,
tweaks layers on request ("make the bass punchier", "drums half as busy") and uses the least compute that does the job:

| Tier | Model | Where | Speed | Used for |
|---|---|---|---|---|
| small | Stable Audio 3 small-music (open weights) | on the laptop | about 1 s, free | almost everything |
| large | Stable Audio 3.0 Large | Stability API | slower, $0.08 | polishing a chosen layer only |

## Run it

```bash
cd ~/projects/overdub
git clone https://github.com/Stability-AI/stable-audio-3
uv venv --python 3.12
uv sync
uv pip install -e ./stable-audio-3

# Hugging Face: accept the licence on the model page, then log in
#   https://huggingface.co/stabilityai/stable-audio-3-small-music
uvx --from huggingface_hub hf auth login

cp .env.example .env            # add STABILITY_API_KEY
ant auth login                  # or set ANTHROPIC_API_KEY in .env

uv run uvicorn app.server:app --port 8000
# open http://localhost:8000
```

## How it works

- `static/app.js`: a sample-accurate Web Audio looper. It records the mic for exactly one
  loop after a count-in, and starts each layer at the current loop position so changes
  happen live.
- `app/engine.py`: the session (BPM, bars, key, style, layers). It builds prompts and picks
  the conditioning audio (the band, you, or none).
- `app/audio.py`: key detection (Krumhansl-Schmuckler), tempo-locking generated audio to
  the session BPM, and cutting it to a seamless loop.
- `app/backends.py`: small and large behind one interface; large falls back to small if no key is set.
- `app/agent.py`: the Claude tool-use agent (`add_layer`, `regenerate_layer`, `set_layer`,
  `remove_layer`, `set_style`).
