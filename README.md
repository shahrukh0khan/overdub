# Overdub

**Play a loop, or type one. An AI band joins in one instrument at a time, and you tell it what to change in plain words.**

Built at Music Hackspace London (5–6 Dec 2026) for the Stability AI challenge.

- Record a loop on any instrument, or start from nothing by typing a first layer. Overdub adds drums, bass, keys and more with **Stable Audio 3**, all in time with the loop.
- Melodic parts follow your own playing (or, with nothing recorded, the layers already playing). Drums and pads follow your key, tempo and genre.
- **One prompt box**: "funky drums and a slap bass in D minor", or with a layer selected, "more plucked", "redo bar 2", "-3 dB". A language model (Claude Haiku) turns the words into a plan, code checks the plan against your words, and code runs it. Without a model, code reads the prompt on its own.
- Redo any single bar of a layer (punch-in), polish a layer on the large model, or let **auto mode** build the band one layer at a time.
- Front end: the [Grooves](https://github.com/shahrukh0khan/grooves) sequencer, where Overdub is an add-on (see [With Grooves](#with-grooves)). A simpler built-in browser looper is included too.

| Model | Where it runs | Speed / cost | Used for |
|---|---|---|---|
| **small**: Stable Audio 3 small-music | Your computer | ~1.5 s per layer, free | Almost everything |
| **large**: Stable Audio 3.0 Large | Stability API | network round trip, ~$0.08 per generation | Polishing a chosen layer |

## Requirements

- Apple Silicon Mac (M1 or later) or an NVIDIA GPU. CPU works but is slow.
- Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- A Hugging Face account and about 4 GB of disk, for the small model's weights (~3 GB, downloaded once)

The **small model is required** for normal use: adding, retaking, varying and punching in all run on it. Without it, the server and UI still start, but only the paid large model can generate.

## API keys

| Key / var | Needed for | Where to get it |
|---|---|---|
| `STABILITY_API_KEY` | The **large** model (optional: without it, everything uses small) | [platform.stability.ai](https://platform.stability.ai/account/keys) |
| `LLM_PROVIDER` | Prompt box / bandleader / auto: `anthropic` (default) or `ollama` | — |
| `ANTHROPIC_API_KEY` | When `LLM_PROVIDER=anthropic` (optional: without it, code reads the prompts and auto mode follows rules) | Create a key at [console.anthropic.com](https://console.anthropic.com/settings/keys) |
| `OLLAMA_API_KEY` | When `LLM_PROVIDER=ollama` (Ollama Cloud) | [ollama.com/settings/keys](https://ollama.com/settings/keys) |

Put them in a `.env` file in the project folder (see setup step 5). `.env` is git-ignored, so **never commit it or paste keys into code**.

**LLM providers.** The prompt box, auto-arrange and built-in bandleader share one backend. Switch with `LLM_PROVIDER`:

```
# Claude (default)
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Ollama Cloud (no Claude account needed)
LLM_PROVIDER=ollama
OLLAMA_API_KEY=...
# optional: OLLAMA_MODEL=gpt-oss:120b
```

If `LLM_PROVIDER` is unset and only `OLLAMA_API_KEY` is set, Ollama is used automatically. Local Ollama: `OLLAMA_BASE_URL=http://localhost:11434` and `OLLAMA_API_KEY=ollama`.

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
LLM_PROVIDER=ollama
OLLAMA_API_KEY=...
# or: LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY=sk-ant-...
# optional: max paid large generations per server run (default 25, about $2)
MAX_LARGE_GENERATIONS=25
```

## Run

```bash
uv run uvicorn app.server:app --port 8000
```

Open **http://localhost:8000**. On each start the server loads the model into memory in the background; after that a layer takes about 1.5 s (1.25–1.6 s in our runs on an Apple Silicon Mac). The weights are already on disk from setup step 4, so nothing downloads.

## Use

These steps are for the built-in looper at :8000. With Grooves, see [With Grooves](#with-grooves).

1. Set **BPM**, **bars** and optionally a **genre**. Put headphones on, so the band doesn't leak into your mic.
2. Press **●**, play through the one-bar count-in, then play your loop. The loop's detected key and chords appear.
3. Add instruments with the quick buttons, or type one ("cello", "slap bass").
4. On each layer: **~** for a variation, **↻** for a new take (pick **S** small or **L** large), mute, volume, and click a bar on the waveform to redo just that bar.
5. Or talk to the **bandleader**: "build a band", "drums half as busy", "polish the bass".
6. **Export mix** downloads 4 loops as a WAV.

### With Grooves

[shahrukh0khan/grooves](https://github.com/shahrukh0khan/grooves) (`main`) is Alex Milanov's [Grooves](https://github.com/alex-milanov/grooves) sequencer with Overdub as an add-on. Generated layers land in Grooves' loop slots, so they play, mix and export to a DAW like any loop.

```bash
# with the Overdub server running on :8000
git clone https://github.com/shahrukh0khan/grooves && cd grooves
pnpm install && pnpm start:local    # http://localhost:37852 (proxies /api and /files to :8000)
```

On the **Loops** screen:

1. Click **Overdub** in the header. The Overdub window opens in the side pane's **Chat** tab.
2. Type into the prompt box at the bottom. With nothing recorded, the first layer is generated from your words at Grooves' tempo.
3. Select any slot to change it: type to it ("more plucked", "redo bar 2", "-3 dB", "polish"), or use its buttons: **take** (new take), **vary**, **polish** (large model), **redo bar**, remove. The keep↔change slider sets how far a tweak may move.
   - Your own slots (a recording, a library loop) work too: the first edit sends the loop to the backend (`POST /api/layers/import`) and the result replaces it in place. A new take re-voices it ("make it a cello" keeps your notes). Your loop is never deleted from Overdub: **↺ original** (or "back to the original", or "remove it") restores it. A prompt that doesn't change the selected loop ("add drums") leaves it as it was. A loop at a different tempo from the band is refused with a message: match the tempo or reset first.
   - "undo" or "back to the original" on an AI layer does nothing: it was generated here, so there's no original to go back to.
4. **▶ auto mode** adds an instrument, lets the loop play twice, then adds the next (up to 5). Turn it on before you have a loop and it starts as soon as any slot has one, including an AI one.
5. The window's title bar has maximise, pop out (an always-on-top window) and a power button that switches Overdub off. On a phone in portrait, Overdub opens maximised.
6. If the backend stops, the window says so and reconnects by itself every 3 s.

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

### The prompt box (`POST /api/prompt`)

```
your words ──► language model (Claude or Ollama): a typed plan ──┐
     │  (no key, or the model fails)                              ├──► code checks ──► engine calls
     └──────► code reader: a typed plan ──────────────────────────┘
```

The plan is one of: add, tweak, new part, redo bars, level, remove, polish, settings. Code reads the facts your words state outright (key, genre, named instruments, bar numbers, dB, mute) and those always win; a key or genre the model adds that your words don't state is dropped, and "undo" never deletes a generated layer. Tweak words reach Stable Audio exactly as typed, with no instrument word, since that held takes back in listening tests.

| You type | Selected slot | What runs |
|---|---|---|
| "funky drums and a slap bass in D minor" | none | genre funk, key D minor, then `add_layer` drums and slap bass |
| "more plucked, short notes" | bass | `regenerate(bass, description="more plucked, short notes", variation=0.55, tweak=True)` |
| "redo bar 2" | bass | `punch_in(bass, bar_from=2)` |
| "turn it down 3 dB" | bass | `set_layer(bass, gain_db=current − 3)` |
| "replace this with a harp" | keys | a fresh take of keys with a harp description |
| "polish it" | bass | `regenerate(bass, tier="large", variation=0.4)`, the only paid step |

**Test set** (`uv run python -m tests.eval_planner`, or `--rules` without a key): 35 requests, 97 fields scored on intent, target, instruments, genre, key, bars, dB and mute. On 7 Dec (two runs, same scores): model alone 94/97, model + code checks 96/97, code only 96/97; the model (Claude Haiku) planned in a median of 0.8 s. The checks fix the model's two genre slips ("lo-fi pad", "make it orchestral"). The remaining misses: the model reads "play it a lower octave" as a new part rather than a tweak, and code reads "darker and softer" as turn it down.

The built-in looper still has the older **bandleader** chat (`POST /api/chat`), a Claude Opus tool-use agent: "build a band", "drums down a bit, mute the pad", "make it lo-fi".

### Using the API directly

Layers can be addressed by id or by name (`bass`, `drums`).

```bash
# send your loop (WAV) with its tempo and length
curl -F file=@my-loop.wav -F bpm=100 -F bars=4 -F beats_per_bar=4 localhost:8000/api/input

# add a layer, then redo bar 3 of it
curl -H 'Content-Type: application/json' -d '{"instrument":"bass"}' localhost:8000/api/layers
curl -H 'Content-Type: application/json' -d '{"bar_from":3}' localhost:8000/api/layers/bass/punch

# a close variation, or polish (the large model re-renders the take, same notes)
curl -H 'Content-Type: application/json' -d '{"variation":0.3}' localhost:8000/api/layers/bass/regenerate
curl -H 'Content-Type: application/json' -d '{"tier":"large","variation":0.4}' localhost:8000/api/layers/bass/regenerate

# the prompt box: plan only (no generation), then for real on a selected layer
curl -H 'Content-Type: application/json' -d '{"text":"jazzy piano and upright bass","plan_only":true}' localhost:8000/api/prompt
curl -H 'Content-Type: application/json' -d '{"text":"more plucked","selected":"bass"}' localhost:8000/api/prompt

# start over
curl -X POST localhost:8000/api/reset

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
| `app/llm.py` | LLM provider switch (`anthropic` / `ollama`) and shared tool / structured-parse helpers |
| `app/planner.py` | The prompt box: the language model's typed plan, the code reader, the checks against your words, and running the plan |
| `app/auto.py` | Auto mode: measures the mix, asks the language model for the next instrument, rules as fallback |
| `app/agent.py` | The bandleader for the built-in looper, a tool-use agent that adds, regenerates, punches in and mixes layers |
| `static/` | Built-in browser looper: sample-accurate Web Audio playback and mic recording |
| `tests/eval_planner.py` | The planner test set |

Main endpoints: `POST /api/input` (your loop, as WAV), `POST /api/prompt`, `POST /api/layers/import` and `/api/layers/{id}/restore` (edit any front-end slot), `POST /api/layers`, `POST /api/layers/{id}/regenerate`, `POST /api/layers/{id}/punch`, `PATCH`/`DELETE /api/layers/{id}`, `POST /api/auto/next`, `POST /api/chat`, `POST /api/reset`, `GET /api/session`.

## Security notes

- The server listens on **localhost only**. Don't start it with `--host 0.0.0.0` on shared Wi-Fi: anyone on the network could spend your API credits.
- Large-model use is capped per server run (`MAX_LARGE_GENERATIONS`). After that it falls back to the free small model.
- There's one shared session and no login, so it's built for one musician on their own machine. A public deployment needs per-user sessions and rate limits first.
