"""The bandleader: an LLM decides which instrument to add next, which model tier
to use, and how to tweak layers when the musician asks ("make the bass punchier").

Provider is chosen via LLM_PROVIDER (anthropic | ollama); see app/llm.py."""
from __future__ import annotations

import json
from typing import Optional

from .engine import Band
from .llm import Tool, run_tool_loop, settings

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


def _tools(band: Band) -> list[Tool]:
    def get_session() -> str:
        """Get the current loop: BPM, bars, key, style, and every layer with its tier, prompt, gain and mute state."""
        st = band.state()
        st["layers"] = [{k: v for k, v in l.items() if k != "url"} for l in st["layers"]]
        return json.dumps(st)

    def add_layer(instrument: str, description: str = "", tier: str = "small",
                  follow: Optional[str] = None, strength: float = 0.82, gain_db: float = -5.0) -> str:
        layer = band.add_layer(instrument, description, tier, follow, strength, gain_db)
        return json.dumps({"added": layer.name, "id": layer.id, "tier_used": layer.tier,
                           "seconds": round(layer.gen_seconds, 2)})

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

    def punch_in(layer: str, bar_from: int, bar_to: Optional[int] = None,
                 description: Optional[str] = None) -> str:
        l = band.punch_in(layer, bar_from, bar_to, description, "small")
        return json.dumps({"punched_in": l.name, "bars": [bar_from, bar_to or bar_from],
                           "seconds": round(l.gen_seconds, 2)})

    def set_layer(layer: str, gain_db: Optional[float] = None, muted: Optional[bool] = None) -> str:
        l = band.set_layer(layer, gain_db, muted)
        return json.dumps({"layer": l.name, "gain_db": l.gain_db, "muted": l.muted})

    def remove_layer(layer: str) -> str:
        band.remove(layer)
        return json.dumps({"removed": layer})

    def set_style(style: str) -> str:
        band.configure(style=style)
        return json.dumps({"style": style})

    return [
        Tool(
            name="get_session",
            description="Get the current loop: BPM, bars, key, style, and every layer with its tier, prompt, gain and mute state.",
            input_schema={"type": "object", "properties": {}, "required": []},
            fn=get_session,
        ),
        Tool(
            name="add_layer",
            description="Generate a new instrument layer and add it to the playing loop.",
            input_schema={
                "type": "object",
                "properties": {
                    "instrument": {
                        "type": "string",
                        "description": 'Short instrument name, e.g. "bass", "drums", "rhodes", "strings".',
                    },
                    "description": {
                        "type": "string",
                        "description": 'Stable Audio style, e.g. "a warm fingerstyle upright bass track, walking, jazzy". Use "" to get the tuned preset for common instruments.',
                    },
                    "tier": {
                        "type": "string",
                        "enum": ["small", "large"],
                        "description": '"small" (default, local, free) or "large" (API, costs money; polish only).',
                    },
                    "follow": {
                        "type": "string",
                        "enum": ["input", "mix", "none"],
                        "description": 'What the new part listens to. Omit to use the instrument\'s preset.',
                    },
                    "strength": {
                        "type": "number",
                        "description": "0.6-0.95 when following audio (0.82 is a good default).",
                    },
                    "gain_db": {
                        "type": "number",
                        "description": "Starting level in dB, usually -4 to -8.",
                    },
                },
                "required": ["instrument", "description"],
            },
            fn=add_layer,
        ),
        Tool(
            name="regenerate_layer",
            description="Re-generate an existing AI layer.",
            input_schema={
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "description": 'Layer id or name, e.g. "bass".'},
                    "description": {"type": "string", "description": "New sound description (omit to keep the current one)."},
                    "tier": {"type": "string", "enum": ["small", "large"]},
                    "variation": {"type": "number", "description": "0.05-0.6 to nudge the existing audio; 0.4 with tier=large to polish. Omit for a fresh take."},
                    "follow": {"type": "string", "enum": ["mix", "input", "none"]},
                },
                "required": ["layer"],
            },
            fn=regenerate_layer,
        ),
        Tool(
            name="punch_in",
            description='Redo only some bars of an AI layer ("redo bar 3 of the drums", "add a fill in the last bar"); the rest stays untouched. Always uses the small model.',
            input_schema={
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "description": "Layer id or name."},
                    "bar_from": {"type": "integer", "description": "First bar to redo, 1-based."},
                    "bar_to": {"type": "integer", "description": "Last bar to redo (inclusive); omit for a single bar."},
                    "description": {"type": "string", "description": 'Optional new sound for those bars, e.g. "a drum fill with toms".'},
                },
                "required": ["layer", "bar_from"],
            },
            fn=punch_in,
        ),
        Tool(
            name="set_layer",
            description="Change a layer's volume or mute state without regenerating.",
            input_schema={
                "type": "object",
                "properties": {
                    "layer": {"type": "string"},
                    "gain_db": {"type": "number", "description": "New level in dB (-40 to +6)."},
                    "muted": {"type": "boolean"},
                },
                "required": ["layer"],
            },
            fn=set_layer,
        ),
        Tool(
            name="remove_layer",
            description="Delete a layer from the loop.",
            input_schema={
                "type": "object",
                "properties": {"layer": {"type": "string"}},
                "required": ["layer"],
            },
            fn=remove_layer,
        ),
        Tool(
            name="set_style",
            description='Set the genre that every new layer\'s prompt includes as "Genre: <style>", e.g. "funk" or "lo-fi".',
            input_schema={
                "type": "object",
                "properties": {"style": {"type": "string", "description": "Genre and mood words."}},
                "required": ["style"],
            },
            fn=set_style,
        ),
    ]


class Bandleader:
    def __init__(self, band: Band):
        self.band = band
        self.cfg = settings()
        self.tools = _tools(band)
        self.history: list[dict] = []  # plain text turns only; state is re-read each turn

    def chat(self, message: str) -> dict:
        snapshot = self.tools[0].fn()  # get_session as JSON string
        messages = self.history[-12:] + [{
            "role": "user",
            "content": f"<session>{snapshot}</session>\n\n{message}",
        }]
        reply, actions = run_tool_loop(
            system=SYSTEM,
            tools=self.tools,
            messages=messages,
            cfg=self.cfg,
        )
        self.history += [{"role": "user", "content": message},
                         {"role": "assistant", "content": reply or "(done)"}]
        return {"reply": reply, "actions": actions, "llm": self.cfg.public()}
