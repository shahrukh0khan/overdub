"""Auto band: pick the next instrument from what the mix is missing, then add it.

Claude can't hear, so it gets measurements of the current mix (low/mid/high energy, how
clear the beat is, how sustained it is) plus the session (genre, chords, layers). If
Claude isn't available or picks a role that's already there, simple rules decide."""
from __future__ import annotations

import json
import logging

from pydantic import BaseModel, Field

from .analysis import mix_profile
from .engine import GENRES, PRESETS, Band, role_of

log = logging.getLogger("overdub.auto")
MODEL = "claude-haiku-5-5"  # a one-instrument choice: the small, fast model is enough

# Fallback arranging order per genre (first role not already in the band).
ORDER = {
    "classical": ["bass", "strings", "keys", "lead", "drums"],
    "folk": ["guitar", "bass", "drums", "strings", "lead"],
    "jazz": ["bass", "drums", "keys", "lead"],
    "lo-fi": ["drums", "bass", "keys", "pad"],
    "funk": ["drums", "bass", "guitar", "keys", "lead"],
    "house": ["drums", "bass", "keys", "pad", "lead"],
    "rock": ["drums", "bass", "guitar", "keys", "lead"],
    "ambient": ["pad", "keys", "bass", "lead", "percussion"],
}
DEFAULT_ORDER = ["drums", "bass", "keys", "pad", "lead"]

SYSTEM = """You arrange a live looping band. A musician plays a loop; instruments are added one at a time. Choose the ONE next instrument that most improves the arrangement.

You can't hear audio. You get measurements of the current mix and its gaps:
- low_pct / mid_pct / high_pct: share of energy below 200 Hz, 200 Hz-2 kHz, above 2 kHz.
- beat_strength: how strongly hits land on the beat (under ~1.4 = no clear pulse).
- onsets_per_beat: rhythmic busyness. sustain: 0-1, how much of the loop has sustained sound.

Rules
- Fill the biggest gap first (no low end -> a bass part; no pulse -> drums or percussion, unless the genre is ambient; thin middle -> chords; gappy -> a sustained pad or strings).
- Never repeat a role already in the band (roles: drums, bass, keys, pad, lead, guitar, strings, percussion).
- Suit the genre (classical: double bass, string quartet, piano, flute, timpani; not synths or drum kits).
- instrument: a short name, e.g. "bass", "strings", "flute".
- description: Stable Audio style for ONE isolated instrument, "a solo <instrument> track, <playing style>, <tone>". Never use ensemble words (orchestra, band, ensemble, section) for single instruments. Use "" to get the tuned preset for that role and genre.
- reason: at most 10 words, naming the gap you filled."""


class Pick(BaseModel):
    instrument: str = Field(description="Short instrument name")
    description: str = Field(description='Stable Audio description, or "" for the preset')
    reason: str = Field(description="At most 10 words")


def _genre(style: str) -> str | None:
    style = (style or "").lower()
    return next((g for g in GENRES if g in style), None)


def _rules(profile: dict, roles: set[str], style: str) -> Pick | None:
    genre = _genre(style)
    order = ORDER.get(genre, DEFAULT_ORDER)
    gaps = " ".join(profile["gaps"])
    first = []
    if "low end" in gaps:
        first.append("bass")
    if "no clear beat" in gaps and genre != "ambient" and "busy" not in gaps:
        first.append("percussion" if genre == "classical" else "drums")
    if "thin in the middle" in gaps:
        first.append("keys")
    if "no sustained part" in gaps:
        first.append("strings" if genre in ("classical", "folk") else "pad")
    for role in first + order + list(PRESETS):
        if role not in roles:
            why = next((g.split(" (")[0] for g in profile["gaps"] if role in first), None)
            return Pick(instrument=role, description="",
                        reason=f"filled: {why}" if why else f"next in a {genre or 'typical'} arrangement")
    return None


def _claude(profile: dict, st: dict, roles: set[str]) -> Pick:
    import anthropic

    layers = [{"name": l["name"], "role": role_of(l["name"]) if l["source"] == "ai" else "musician",
               "description": l.get("description", ""), "muted": l.get("muted", False)}
              for l in st["layers"]]
    facts = {"genre": st.get("style") or "none", "key": st.get("key"), "bpm": st["bpm"],
             "chords_per_bar": st.get("chords", []), "musician_feel": st.get("feel", ""),
             "band": layers, "roles_taken": sorted(roles), "mix": profile}
    resp = anthropic.Anthropic().messages.parse(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(facts)}],
        output_format=Pick,
    )
    if resp.parsed_output is None:
        raise ValueError(f"no pick (stop_reason={resp.stop_reason})")
    return resp.parsed_output


def next_layer(band: Band, max_layers: int = 5) -> dict:
    """Pick and add the next instrument. Returns what happened, for the UI."""
    st = band.state()
    if not st["layers"]:  # a recorded loop or a first AI layer
        raise ValueError("record a loop or add a first layer")
    ai = [l for l in st["layers"] if l["source"] == "ai"]
    if len(ai) >= max_layers:
        return {"done": True, "reason": f"the band has {len(ai)} layers"}
    roles = {r for r in (role_of(l["name"]) for l in ai) if r}
    profile = mix_profile(band.mix_now(), st["bpm"], st["beats_per_bar"])

    pick, by = None, "claude"
    try:
        pick = _claude(profile, st, roles)
        r = role_of(pick.instrument)
        if r and r in roles:  # it repeated a role: let the rules choose instead
            log.info("claude repeated role %s; using rules", r)
            pick = None
    except Exception as e:  # no key, network, refusal...: the band keeps building anyway
        log.warning("auto pick via Claude failed (%s); using rules", e)
    if pick is None:
        pick, by = _rules(profile, roles, st.get("style", "")), "rules"
    if pick is None:
        return {"done": True, "reason": "every role is filled"}

    layer = band.add_layer(pick.instrument.strip()[:40], pick.description.strip()[:300], "small")
    return {"done": False, "added": layer.name, "reason": pick.reason.strip()[:120],
            "picked_by": by, "gaps": profile["gaps"], "seconds": round(layer.gen_seconds, 2)}
