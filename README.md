# Overdub

**Play a loop. An AI band joins in one instrument at a time, and you can talk to it.**

Built at Music Hackspace London (5–6 Dec 2026) for the Stability AI challenge.

- Record a loop on any instrument. Overdub adds drums, bass, keys and more on top with **Stable Audio 3**, all in time with your loop.
- Melodic parts follow your own playing. Drums and pads follow your key, tempo and genre.
- Ask the **Claude bandleader** for things like "make the bass funkier" or "redo bar 3 of the drums with a fill".
- Click any bar of a layer to redo just that bar (punch-in).

| Model | Where it runs | Speed / cost | Used for |
|---|---|---|---|
| **small**: Stable Audio 3 small-music | Your computer | ~1 s, free | Almost everything |
| **large**: Stable Audio 3.0 Large | Stability API | ~5 s, ~$0.08 per generation | Polishing a chosen layer |

## Requirements

- Apple Silicon Mac (M1 or later) or an NVIDIA GPU. CPU works but is slow.
- Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- A Hugging Face account and about 4 GB of disk, for the small model's weights (~3 GB, downloaded once)

The **small model is required** for normal use: adding, retaking, varying and punching in all run on it. Without it, the server and UI still start, but only the paid large model can generate.

## API keys

| Key | Needed for | Where to get it |
|---|---|---|
| `STABILITY_API_KEY` | The **large** model (optional: without it, everything uses small) | [platform.stability.ai](https://platform.stability.ai/account/keys) |
| `ANTHROPIC_API_KEY` | The **bandleader** chat (optional: buttons and manual layers work without it) | Run `ant auth login`, or create a key at [console.anthropic.com](https://console.anthropic.com/settings/keys) |

Put them in a `.env` file in the project folder (see setup step 5). `.env` is git-ignored, so **never commit it or paste keys into code**.

## Setup

### Model licence (one time, about 2 minutes)

The small model is gated on Hugging Face. Do this first:

1. Create a free account at [huggingface.co](https://huggingface.co/join).
2. Open [stabilityai/stable-audio-3-small-music](https://huggingface.co/stabilityai/stable-audio-3-small-music), fill in the short form (name, email, country, organisation, intended use; the marketing checkbox is optional) and click **Agree**. Access is granted straight away.
   - You're agreeing to the **Stability AI Community Licence** and the **Gemma Terms of Use** (the bundled text encoder). Read them on that page, especially if you plan commercial use.
3. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens): type **Read** is enough. Paste it when `hf auth login` asks.
   - The token is saved in `~/.cache/huggingface/token`, outside this project, so it never ends up in git.

If setup step 4 fails with a 401 or 403 error, the licence wasn't accepted on the same account as the token.

### Install

```bash
# 1. Get the code
git clone https://github.com/shahrukh0khan/overdub && cd overdub

# 2. Install dependencies and Stable Audio 3
git clone https://github.com/Stability-AI/stable-audio-3
uv venv --python 3.12
uv sync
uv pip install -e ./stable-audio-3

# 3. Hugging Face login (after accepting the licence above)
uvx --from huggingface_hub hf auth login     # paste a Read token when asked

# 4. Download the small model now (~3 GB, once) rather than on your first click
uv run python -c "from stable_audio_3 import StableAudioModel; StableAudioModel.from_pretrained('small-music'); print('model ready')"

# 5. Keys
cp .env.example .env     # then open .env and paste your keys after the = signs
```

`.env` looks like this:

```
STABILITY_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
# optional: max paid large generations per server run (default 25, about $2)
MAX_LARGE_GENERATIONS=25
```

## Run

```bash
uv run uvicorn app.server:app --port 8000
```

Open **http://localhost:8000**. On each start the server loads the model into memory in the background (about 5 s); the first layer after that takes about 1 s. The weights are already on disk from setup step 4, so nothing downloads.

## Use

1. Set **BPM**, **bars** and optionally a **genre**. Put headphones on, so the band doesn't leak into your mic.
2. Press **●**, play through the one-bar count-in, then play your loop. The loop's detected key and chords appear.
3. Add instruments with the quick buttons, or type one ("cello", "slap bass").
4. On each layer: **~** for a variation, **↻** for a new take (pick **S** small or **L** large), mute, volume, and click a bar on the waveform to redo just that bar.
5. Or talk to the **bandleader**: "build a band", "drums half as busy", "polish the bass".
6. **Export mix** downloads 4 loops as a WAV.

### With Grooves

The [Grooves](https://github.com/alex-milanov/grooves) sequencer can be the front end instead. Its `overdub-integration` branch adds a **Band** panel to the Loops workspace. Generated layers land in loop slots, so you can mix them there and export them to a DAW.

```bash
# with the Overdub server running on :8000
cd grooves && pnpm install && pnpm start:local    # http://localhost:37852
```

## Examples

### Building a band in five clicks

Violin loop in A minor, 100 BPM, 4 bars, genre **folk**:

| You do | Overdub sends Stable Audio | Hears your playing? |
|---|---|---|
| **+ drums** | `TrackType: Instrument, Genre: folk, a brushed drum kit and cajon track, gentle folk groove, in A minor 100 BPM` | No (text only) |
| **+ bass** | `TrackType: Instrument, Genre: folk, an upright double bass track, plucked, warm, folk, in A minor 100 BPM` | Yes, re-voices your violin |
| Type **cello**, sound *"bowed, legato, warm"* | `TrackType: Instrument, Genre: folk, bowed, legato, warm, in A minor 100 BPM` | Yes |
| **~** on the bass | Same prompt, starting from the bass itself | A close variation |
| Click **bar 4** of the drums | Inpaints bar 4 only, the rest stays | — |

The quick buttons pick a sound that suits the genre: in **classical**, + bass is a bowed double bass and + drums is timpani; with no genre you get the pop versions (electric bass, drum kit). Typing your own sound always wins.

### Talking to the bandleader

| You say | What Claude does |
|---|---|
| "build a band" | `add_layer` drums, then bass, then keys, each on small |
| "make the bass funkier" | `regenerate_layer(bass, "a funky slap bass track, tight and dry")` |
| "the keys are a bit busy" | `regenerate_layer(keys, variation=0.3)`, a nudge, not a new part |
| "drum fill in the last bar" | `punch_in(drums, bar_from=4, description="a drum fill with toms")` |
| "drums down a bit, mute the pad" | `set_layer(drums, gain_db=-8)` and `set_layer(pad, muted=true)`, no regeneration |
| "make it lo-fi" | `set_style("lo-fi")`, then new layers use `Genre: lo-fi` |
| "polish the bass" | `regenerate_layer(bass, tier="large")`, the only time it spends money |

Each reply is one or two sentences, plus the list of actions taken.

### Using the API directly

Layers can be addressed by id or by name (`bass`, `drums`).

```bash
# send your loop (WAV) with its tempo and length
curl -F file=@my-loop.wav -F bpm=100 -F bars=4 -F beats_per_bar=4 localhost:8000/api/input

# add a layer, then redo bar 3 of it
curl -H 'Content-Type: application/json' -d '{"instrument":"bass"}' localhost:8000/api/layers
curl -H 'Content-Type: application/json' -d '{"bar_from":3}' localhost:8000/api/layers/bass/punch

# a close variation, or a polished take on the large model
curl -H 'Content-Type: application/json' -d '{"variation":0.3}' localhost:8000/api/layers/bass/regenerate
curl -H 'Content-Type: application/json' -d '{"tier":"large"}' localhost:8000/api/layers/bass/regenerate

# ask the bandleader
curl -H 'Content-Type: application/json' -d '{"message":"make the drums half as busy"}' localhost:8000/api/chat

# download the mix (4 loops)
curl -o mix.wav localhost:8000/api/export
```

## How it works

| File | Role |
|---|---|
| `app/server.py` | FastAPI: REST API plus the web UI |
| `app/engine.py` | The session: loop, layers and prompts (`TrackType: Instrument, Genre: …, in A minor 100 BPM`) |
| `app/backends.py` | small (local) and large (Stability API) behind one interface, with the large-tier spend cap |
| `app/audio.py` / `app/analysis.py` | Key and chord detection, tempo-locking and loop-cutting, punch-in splicing |
| `app/agent.py` | The Claude bandleader, a tool-use agent that adds, regenerates, punches in and mixes layers |
| `static/` | Browser looper: sample-accurate Web Audio playback and mic recording |

Main endpoints: `POST /api/input` (your loop, as WAV), `POST /api/layers`, `POST /api/layers/{id}/regenerate`, `POST /api/layers/{id}/punch`, `PATCH`/`DELETE /api/layers/{id}`, `POST /api/chat`, `GET /api/session`.

## Security notes

- The server listens on **localhost only**. Don't start it with `--host 0.0.0.0` on shared Wi-Fi: anyone on the network could spend your API credits.
- Large-model use is capped per server run (`MAX_LARGE_GENERATIONS`). After that it falls back to the free small model.
- There's one shared session and no login, so it's built for one musician on their own machine. A public deployment needs per-user sessions and rate limits first.
