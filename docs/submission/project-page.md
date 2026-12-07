# Music Hackspace project page: Grooves & Vibes

Form: https://musichackspace.org/events/hackathon-london-december-2026/submission

## Step 1: About

**Title**

Grooves & Vibes

**Tagline**

Play a loop. Get a band. Direct it in plain words.

**Challenge tracks**

Stability AI

**Description (markdown)**

```markdown
## 🎛️ An AI band that joins your loop

**Grooves** is Alex Milanov's browser and Android groovebox. We added **Overdub**: a band built on **Stable Audio 3** that plays along with your loop, one instrument at a time, and that you direct in plain words.

Play a phrase on any instrument, or record nothing at all and type *"funky drums and a slap bass in D minor"*. Each layer lands in a Grooves loop slot, on the beat, ready to mix and export.

## Why

When you practise or write alone, you loop a phrase and there's nobody to play with. Getting a backing band usually means putting the instrument down to work in a DAW, sample packs or a prompt box. Overdub brings the band to the loop, so your hands stay on the instrument.

## What it does

- **One prompt box.** "add a jazzy rhodes", or with a slot selected: "more plucked", "redo bar 2", "-3 dB", "polish".
- **Edit any slot.** AI layers, your own recordings and library loops. "make it a cello" keeps your notes and changes the sound. **↺ original** always brings your loop back.
- **Auto mode.** The band builds itself: a new instrument every two loops, up to five, picked to fill what the mix is missing.
- **Redo one bar.** Inpainting replaces just that bar and leaves the rest exactly as it was.
- **Polish.** Stable Audio 3 Large re-renders a layer with the same notes and a better sound.
- **Web and mobile.** On a phone, Overdub opens full screen.

## How it works

| Step | What happens |
|---|---|
| You | Play or load a loop in Grooves, or just type |
| An LLM plans | A language model turns your words into a typed plan: add, tweak, redo bars, level, polish (median 0.8 s) |
| Code checks | The key, genre, instruments, bars and dB that your words state always override the plan |
| Stable Audio 3 | The small model runs on the laptop (about 1.5 s a layer). The large model, through the API, is used only to polish. Melodic layers follow your playing, audio to audio |
| Grooves | Layers land in loop slots, tempo-locked |

No language model available? Code reads the prompt on its own.

## What we measured

- **Planner test set:** 35 requests, each scored on intent, target, instruments, genre, key, bars, dB and mute. LLM + code checks: 96 of 97 fields right. Code alone: also 96/97.
- **Speed:** about 1.5 s per layer on the local small model.
- **Cost:** $0.08 per polish on the large model, capped per server run.

## Built with

Stable Audio 3 (small, local + Large, API) · an LLM with structured output · Python, FastAPI · Grooves (Snabbdom, RxJS, Web Audio, Parcel; Capacitor for Android)
```

**Links**

- Repository: https://github.com/shahrukh0khan/overdub (backend; README has setup)
- Repository: https://github.com/shahrukh0khan/grooves (Grooves with the Overdub add-on)

## Step 2: Show your work

| Field | File |
|---|---|
| Cover image | `cover.png` (1600×900) |
| Screenshots / extras | `desktop.jpg` (Loops screen with five AI layers), `mobile.jpg` (Overdub full screen on a phone) |
| Video / audio | `~/Downloads/overdub-demo-live.webm` (3:29, 7 Dec: the band builds itself in auto mode, then a chat edit to the bass; voiceover by Shahrukh). Convert to mp4 and upload (YouTube unlisted or Vimeo) for the link |
