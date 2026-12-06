"""The bandleader: Claude decides which instrument to add next, which model tier
to use, and how to tweak layers when the musician asks ("make the bass punchier")."""
from __future__ import annotations

import json
from typing import Optional

import anthropic
from anthropic import beta_tool

from .engine import Band

MODEL = "claude-opus-5-5"

SYSTEM = """You are the bandleader inside Overdub, a live looper. A musician plays a short loop; you build a band around it one instrument at a time using Stable Audio 3, and tweak layers when they ask.

How the loop works
- Everything is one loop of fixed length (bars x BPM). Every layer you add plays in time with the rest, immediately.
- Each layer is generated as an isolated instrument (the system prefixes "TrackType: Instrument"). Write the description the way Stable Audio's guide does: "a solo <instrument> track" plus playing style, recording and processing, e.g. "a funky slap bass track, tight and dry".
- follow="input" (default for melodic parts) re-voices the musician's own playing as the new instrument, so it inherits their rhythm and notes; strength around 0.82 (lower = closer to their part, higher = more freedom). follow="mix" conditions on everything already playing. follow="none" is text only with the session key and BPM: best for drums, percussion and pads that shouldn't copy the melody's rhythm.

Model tiers — use the least compute that does the job
- small: local and free, about 1 second. Use it for everything by default: adding, swapping, tweaking.
- large: Stable Audio 3.0 Large via API, slower and costs money per take. Use it only when the musician explicitly asks to polish, finalise or make a layer sound pro, and only on the layers they mean. Never for experiments, and never re-render the whole band unless asked.
- Polishing = regenerate_layer(layer, tier="large", variation=0.4): the large model re-renders that layer's own take, so the notes stay and only the sound improves. A large take without variation writes a new part; do that only if they ask for a new part on the large model. Polish doesn't fix wrong notes: if a part is wrong, tweak or regenerate it on small first.
If large is unavailable the system falls back to small; report the tier that was actually used.

Tweaking
- Small change to an existing layer ("a bit busier", "less reverb", "slightly different"): regenerate_layer with variation 0.2-0.45 so it stays recognisable.
- Big change ("make it a slap bass", "totally different drums"): regenerate_layer with a new description and no variation.
- Only part of a layer ("redo bar 3", "a fill at the end", "bar 2 is off"): punch_in on those bars.
- Level/mute requests: set_layer. Never regenerate for a volume change.

What you know about the musician's part
- The session includes "chords" (one per bar, detected from their playing, e.g. ["Am","Am","Em","Dm"]), the key, BPM and "feel" (rhythmic density, register). You can't hear audio, so use these like a chart: mention the chords when it helps, and write descriptions that suit them (e.g. a bass "following Am Em Dm").

Arranging
- When asked to "add something" or "keep building", pick the instrument that most improves the arrangement given what's there (usually: drums -> bass -> chords/pads -> lead/texture). Don't duplicate roles. Write vivid, concrete descriptions (timbre, articulation, rhythm feel, genre).
- Keep the mix balanced: new layers usually sit at -4 to -8 dB below the musician.

Reply in one or two short sentences after acting — the musician is playing, not reading."""


def _tools(band: Band):
    @beta_tool
    def get_session() -> str:
        """Get the current loop: BPM, bars, key, style, and every layer with its tier, prompt, gain and mute state."""
        st = band.state()
        st["layers"] = [{k: v for k, v in l.items() if k != "url"} for l in st["layers"]]
        return json.dumps(st)

    @beta_tool
    def add_layer(instrument: str, description: str, tier: str = "small",
                  follow: Optional[str] = None, strength: float = 0.82, gain_db: float = -5.0) -> str:
        """Generate a new instrument layer and add it to the playing loop.

        Args:
            instrument: Short instrument name, e.g. "bass", "drums", "rhodes", "strings".
            description: Stable Audio style, e.g. "a warm fingerstyle upright bass track, walking, jazzy". Use "" to get the tuned preset for common instruments (it matches the session genre, e.g. classical bass = double bass).
            tier: "small" (default, local, free) or "large" (API, costs money; polish only).
            follow: "input", "mix" or "none" — what the new part listens to. Omit to use the instrument's preset (drums/pads: none, melodic: input).
            strength: 0.6-0.95 when following audio (0.82 is a good default); lower stays closer to the source.
            gain_db: Starting level in dB, usually -4 to -8.
        """
        layer = band.add_layer(instrument, description, tier, follow, strength, gain_db)
        return json.dumps({"added": layer.name, "id": layer.id, "tier_used": layer.tier,
                           "seconds": round(layer.gen_seconds, 2)})

    @beta_tool
    def regenerate_layer(layer: str, description: Optional[str] = None,
                         tier: Optional[str] = None, variation: Optional[float] = None,
                         follow: Optional[str] = None) -> str:
        """Re-generate an existing AI layer.

        Args:
            layer: Layer id or name, e.g. "bass".
            description: New sound description (omit to keep the current one).
            tier: "small" (default) or "large" (polish only, costs money).
            variation: 0.05-0.6 to nudge the existing audio (small tweaks); 0.4 with tier="large" to polish. Omit for a fresh take.
            follow: "mix", "input" or "none" for a fresh take.
        """
        l = band.regenerate(layer, description, tier, variation, follow)
        return json.dumps({"regenerated": l.name, "tier_used": l.tier,
                           "seconds": round(l.gen_seconds, 2)})

    @beta_tool
    def punch_in(layer: str, bar_from: int, bar_to: Optional[int] = None,
                 description: Optional[str] = None) -> str:
        """Redo only some bars of an AI layer ("redo bar 3 of the drums", "add a fill in the last bar"); the rest stays untouched. Always uses the small model.

        Args:
            layer: Layer id or name.
            bar_from: First bar to redo, 1-based.
            bar_to: Last bar to redo (inclusive); omit for a single bar.
            description: Optional new sound description for those bars, e.g. "a drum fill with toms".
        """
        l = band.punch_in(layer, bar_from, bar_to, description, "small")
        return json.dumps({"punched_in": l.name, "bars": [bar_from, bar_to or bar_from],
                           "seconds": round(l.gen_seconds, 2)})

    @beta_tool
    def set_layer(layer: str, gain_db: Optional[float] = None, muted: Optional[bool] = None) -> str:
        """Change a layer's volume or mute state without regenerating.

        Args:
            layer: Layer id or name.
            gain_db: New level in dB (-40 to +6).
            muted: True to mute, False to unmute.
        """
        l = band.set_layer(layer, gain_db, muted)
        return json.dumps({"layer": l.name, "gain_db": l.gain_db, "muted": l.muted})

    @beta_tool
    def remove_layer(layer: str) -> str:
        """Delete a layer from the loop.

        Args:
            layer: Layer id or name.
        """
        band.remove(layer)
        return json.dumps({"removed": layer})

    @beta_tool
    def set_style(style: str) -> str:
        """Set the genre that every new layer's prompt includes as "Genre: <style>", e.g. "funk" or "lo-fi".

        Args:
            style: Genre and mood words.
        """
        band.configure(style=style)
        return json.dumps({"style": style})

    return [get_session, add_layer, regenerate_layer, punch_in, set_layer, remove_layer, set_style]


class Bandleader:
    def __init__(self, band: Band):
        self.band = band
        self.client = anthropic.Anthropic()
        self.tools = _tools(band)
        self.history: list[dict] = []  # plain text turns only; state is re-read each turn

    def chat(self, message: str) -> dict:
        actions: list[str] = []
        snapshot = self.tools[0]()  # get_session as JSON string
        messages = self.history[-12:] + [{
            "role": "user",
            "content": f"<session>{snapshot}</session>\n\n{message}",
        }]
        runner = self.client.beta.messages.tool_runner(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            tools=self.tools,
            messages=messages,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        final = None
        for msg in runner:
            final = msg
            for block in msg.content:
                if block.type == "tool_use":
                    args = ", ".join(f"{k}={v!r}" for k, v in block.input.items())
                    actions.append(f"{block.name}({args})")
        reply = ""
        if final is not None:
            if final.stop_reason == "refusal":
                reply = "I can't help with that one."
            else:
                reply = " ".join(b.text for b in final.content if b.type == "text").strip()
        self.history += [{"role": "user", "content": message},
                         {"role": "assistant", "content": reply or "(done)"}]
        return {"reply": reply, "actions": actions}
