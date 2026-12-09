"""One prompt box: an LLM turns the musician's words into a plan, code checks the plan
against the words, then code runs it with the usual engine calls.

    text ──► LLM structured output (Claude or Ollama) ──► Plan
                    │ no key / error                         │
                    ▼                                        ▼
              rules_plan(text) ──────────►  check(plan, facts)  ──►  run(plan)

Facts the words state outright (key, genre, named instruments, bar numbers, dB) are
read by code and always win over the LLM's reading; a key or genre the LLM adds that the
words don't state is dropped. Tweak words reach Stable Audio verbatim (no rewrite).
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .engine import GENRES, PRESETS, ROLE_ALIASES, Band, role_of

log = logging.getLogger("overdub.planner")
# parsing a sentence into a plan: the pick/small model is enough (see app/llm.py)

Intent = Literal["add", "tweak", "new_part", "redo_bars", "level", "remove", "polish", "settings"]
SLOT_INTENTS = {"tweak", "new_part", "redo_bars", "level", "remove", "polish"}
TWEAK_DEFAULT = 0.55
POLISH_STRENGTH = 0.4


class LayerSpec(BaseModel):
    instrument: str = Field(description='Short instrument name, e.g. "drums", "slap bass", "cello"')
    description: str = Field("", description='Stable Audio description of ONE isolated instrument, '
                             '"a <instrument> track, <playing style>, <tone>"; "" = the tuned preset')


class Plan(BaseModel):
    intent: Intent = Field(description="add = new layers; tweak = change how the target layer plays/sounds, "
                           "keeping its part; new_part = a different part or instrument for the target; "
                           "redo_bars = redo only some bars of the target; level = volume or mute; "
                           "remove = delete the target; polish = re-render the target on the large model; "
                           "settings = only genre/key change")
    layers: list[LayerSpec] = Field(default_factory=list, description="For add: one entry per instrument")
    target: Optional[str] = Field(None, description="Existing layer name for slot intents")
    genre: Optional[str] = Field(None, description="Only if the words name a genre")
    key: Optional[str] = Field(None, description='Only if the words name a key, e.g. "D minor"')
    bar_from: Optional[int] = None
    bar_to: Optional[int] = None
    gain_change_db: Optional[float] = Field(None, description="level: relative change in dB, e.g. -3")
    muted: Optional[bool] = None
    description: Optional[str] = Field(None, description="new_part: Stable Audio description of the new part")


SYSTEM = """You turn a musician's request into a plan for Overdub, a live looper that adds instrument layers with Stable Audio 3. You only plan; code runs the plan.

You get the request, the layers that exist (with the selected one, if any), the current genre, key and bar count.
- A request about the selected layer (or a layer it names) is a slot intent: tweak (how it plays or sounds: "more plucked", "busier", "darker"), new_part (a different part or instrument for it), redo_bars ("redo bar 2"), level ("quieter", "-3 dB", "mute"), remove (also "back to the original", "restore": an imported loop is restored, never deleted), polish ("polish", "make it sound pro").
- "add"/"with"/new instruments, or no layer selected, is add: one entry per instrument. "Build a band" = a small band that suits the genre (e.g. drums, bass, keys). Never repeat a role that already exists unless asked.
- Descriptions follow Stable Audio's style for ONE isolated instrument: "a <instrument> track, <playing style>, <tone>". Use "" when the request gives no detail (a tuned preset is used).
- genre and key: fill them ONLY when the words state them ("funky" counts as funk, "jazzy" as jazz). Never guess a key from a mood.
- target: the exact name of an existing layer."""

# ---------- facts the words state outright (code) ----------

_KEY = re.compile(r"\b([A-G])\s*(#|♯|b|♭|sharp|flat)?\s*(major|minor|maj|min)\b"
                  r"|\bin ([A-G])(#|b)?(m)\b")
# lowercase, as typed in a chat box: "d minor", "f# major", "in a minor" (but not "a minor change")
_KEY_LOW = re.compile(r"(?:\b(?:in|key of|key)\s+([a-g])|\b([b-g]))\s*(#|♯|b|♭|sharp|flat)?\s*(major|minor)\b")
_GENRE_WORDS = {g: [g] for g in GENRES}
_GENRE_WORDS["lo-fi"] = ["lo-fi", "lofi", "lo fi"]
_GENRE_WORDS["funk"] = ["funk", "funky"]
_GENRE_WORDS["jazz"] = ["jazz", "jazzy"]
_GENRE_WORDS["rock"] = ["rock", "rocky"]
_GENRE_WORDS["classical"] = ["classical", "orchestral"]
_GENRE_WORDS["ambient"] = ["ambient"]
_GENRE_WORDS["folk"] = ["folk", "folky"]
_GENRE_WORDS["house"] = ["house"]
# instrument words, longest first so "bass drum" isn't read as a bass
_INSTRUMENT_WORDS = sorted(
    {*PRESETS, *(w for ws in ROLE_ALIASES.values() for w in ws),
     "bass drum", "kick drum", "snare drum", "double bass", "upright bass", "slap bass", "synth bass",
     "cello", "violin", "viola", "guitar", "piano", "synth", "strings", "string", "horns", "kick", "snare",
     "hi-hat", "hihat", "beat", "groove", "percussion", "pads", "rhodes",
     "synth lead", "lead synth", "synth pad", "string pad", "strings pad", "warm pad", "electric piano", "acoustic guitar", "electric guitar",
     "string section", "string quartet", "drum kit", "drum machine"},
    key=len, reverse=True)
_ACCIDENTAL = {"#": "#", "♯": "#", "sharp": "#", "b": "b", "♭": "b", "flat": "b"}


class Facts(BaseModel):
    key: Optional[str] = None
    genre: Optional[str] = None
    instruments: list[str] = []      # words as written, e.g. ["slap bass", "drums"]
    bars: Optional[tuple[int, int]] = None
    gain_change_db: Optional[float] = None
    muted: Optional[bool] = None
    target: Optional[str] = None     # an existing layer the words name


def _word(text: str, w: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text) is not None


def read_facts(text: str, layer_names: list[str], bars: int) -> Facts:
    low = text.lower()
    f = Facts()
    m = _KEY.search(text)  # case-sensitive: "A minor" yes, "a minor change" no
    if m:
        if m.group(1):
            note, acc, mode = m.group(1), m.group(2), m.group(3)
            mode = "minor" if mode.startswith("min") else "major"
        else:
            note, acc, mode = m.group(4), m.group(5), "minor"
        f.key = f"{note}{_ACCIDENTAL.get(acc or '', '')} {mode}"
    elif m := _KEY_LOW.search(text):
        note = (m.group(1) or m.group(2)).upper()
        f.key = f"{note}{_ACCIDENTAL.get(m.group(3) or '', '')} {m.group(4)}"
    for g, words in _GENRE_WORDS.items():
        if any(_word(low, w) for w in words):
            f.genre = g
            break
    rest = low
    for name in sorted(layer_names, key=len, reverse=True):  # "keys 2" before "keys"
        if _word(rest, name.lower()):
            f.target = name
            break
    for w in _INSTRUMENT_WORDS:
        if _word(rest, w):
            f.instruments.append(w)
            rest = re.sub(rf"(?<![a-z]){re.escape(w)}(?![a-z])", " ", rest)
    m = re.search(r"\bbars? (\d+)\s*(?:-|to|and|–)\s*(\d+)", low) or re.search(r"\bbar (\d+)", low)
    if m:
        a = int(m.group(1)); b = int(m.group(2)) if m.lastindex and m.lastindex > 1 else a
        f.bars = (min(a, b), max(a, b))
    elif re.search(r"\blast bar\b", low):
        f.bars = (bars, bars)
    elif re.search(r"\bfirst bar\b", low):
        f.bars = (1, 1)
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*db\b", low)
    # volume words only: "lower octave", "build it up", "break it down" are not levels
    down = re.search(r"\b(quieter|softer|less loud|turn (?:\w+ ){0,2}down|(?:volume|level) down"
                     r"|down a bit|lower (?:the )?(?:volume|level))\b", low)
    up = re.search(r"\b(louder|boost|turn (?:\w+ ){0,2}up|(?:volume|level) up"
                   r"|up a bit|raise (?:the )?(?:volume|level))\b", low)
    if m:
        # with a dB number, any direction word counts ("reduce volume by 3db", "cut 2 dB")
        v = abs(float(m.group(1)))
        neg = down or m.group(1).startswith("-") or re.search(
            r"\b(reduce|decrease|lower|cut|drop|minus|down|less|softer|quieter|attenuate)\b", low)
        pos = m.group(1).startswith("+") or up or re.search(r"\b(increase|raise|boost|plus|up|more|louder)\b", low)
        if neg and not pos:
            f.gain_change_db = -v
        elif pos and not neg:
            f.gain_change_db = v
        # no direction stated ("3 dB"): leave it to the plan rather than guess a sign
    elif re.search(r"\b(reduce|decrease) (?:the )?(?:volume|level)\b|\blower (?:it|that|them)\b", low):
        f.gain_change_db = -3.0
    elif down:
        f.gain_change_db = -3.0
    elif up and not re.search(r"\b(build|pick|speed|tempo)\b", low):
        f.gain_change_db = 3.0
    if re.search(r"\bunmute\b", low):
        f.muted = False
    elif re.search(r"\bmute\b|\bsilence\b", low):
        f.muted = True
    return f


# ---------- plan without Claude (code only) ----------

_DELETE = re.compile(r"\b(remove|delete|drop|get rid of)\b", re.I)
_RESTORE = re.compile(r"\b(restore|original|undo)\b", re.I)


def rules_plan(text: str, session: dict, selected: Optional[str]) -> Plan:
    low = text.lower()
    names = [l["name"] for l in session.get("layers", []) if l.get("source") == "ai"]
    f = read_facts(text, names, session.get("bars", 4))
    target = f.target or selected
    taken = {role_of(n) for n in names}
    if target and (_DELETE.search(low) or _RESTORE.search(low)):
        return Plan(intent="remove", target=target)
    if target and re.search(r"\bpolish|sound pro|large model\b", low):
        return Plan(intent="polish", target=target)
    if target and (f.muted is not None or f.gain_change_db is not None):
        return Plan(intent="level", target=target, muted=f.muted, gain_change_db=f.gain_change_db)
    if target and f.bars:
        return Plan(intent="redo_bars", target=target, bar_from=f.bars[0], bar_to=f.bars[1])
    if target and re.search(r"\b(replace|swap|instead|turn (?:it|this) into|change (?:it|this) (?:in)?to)\b", low):
        return Plan(intent="new_part", target=target,
                    description=f"a {f.instruments[-1]} track" if f.instruments else None)
    adding = re.search(r"\b(add|with|plus|bring in|give me|build)\b", low) or not target
    if re.search(r"\bbuild (?:a|me a|the)? ?band\b", low):
        from .auto import DEFAULT_ORDER, ORDER
        order = ORDER.get(f.genre or session.get("style") or "", DEFAULT_ORDER)
        roles = [r for r in order if r not in taken][:3]
        return Plan(intent="add", layers=[LayerSpec(instrument=r) for r in roles], genre=f.genre, key=f.key)
    if f.instruments and adding:
        return Plan(intent="add", layers=[LayerSpec(instrument=w) for w in f.instruments],
                    genre=f.genre, key=f.key)
    if target:
        return Plan(intent="tweak", target=target, genre=f.genre, key=f.key)
    return Plan(intent="settings", genre=f.genre, key=f.key)


# ---------- LLM reading (Anthropic or Ollama via app/llm.py) ----------

def llm_plan(text: str, session: dict, selected: Optional[str]) -> Plan:
    from .llm import parse_structured

    layers = [{"name": l["name"], "role": role_of(l["name"]), "description": l.get("description", "")}
              for l in session.get("layers", []) if l.get("source") == "ai"]
    facts = {"request": text, "selected_layer": selected, "layers": layers,
             "genre": session.get("style") or None, "key": session.get("key"), "bars": session.get("bars")}
    return parse_structured(
        system=SYSTEM,
        user=json.dumps(facts),
        schema=Plan,
        max_tokens=1500,
    )


# ---------- code checks ----------

def check(plan: Plan, text: str, session: dict, selected: Optional[str]) -> tuple[Plan, list[str]]:
    """Make the plan agree with what the words state and what the session holds."""
    p = plan.model_copy(deep=True)
    notes: list[str] = []
    names = [l["name"] for l in session.get("layers", []) if l.get("source") == "ai"]
    bars = session.get("bars", 4)
    f = read_facts(text, names, bars)

    def fix(what: str, old, new):
        if old != new:
            notes.append(f"{what}: {old!r} → {new!r}")
        return new

    p.key = fix("key", p.key, f.key)            # only a key the words state
    if p.genre and p.genre.lower() not in GENRES and f.genre is None and p.genre.lower() in text.lower():
        pass                                      # a free-text genre written in the request stays
    else:
        p.genre = fix("genre", p.genre, f.genre)

    if p.intent in SLOT_INTENTS:
        want = p.target if p.target in names else None
        if f.target and f.target != want:
            want = f.target                      # the layer the words name
        want = want or (selected if selected in names else None)
        p.target = fix("target", p.target, want)
        if p.target is None:
            notes.append("no layer to change: select an AI slot or name one")
    if p.intent == "remove" and p.target and _RESTORE.search(text) and not _DELETE.search(text):
        layer = next((l for l in session.get("layers", []) if l.get("name") == p.target), {})
        if not layer.get("imported"):            # "undo" / "back to the original" never deletes a layer
            notes.append(f"nothing to restore: {p.target} was generated here, so it has no original")
            p.intent = fix("intent", "remove", "settings")
    if p.intent == "redo_bars":
        b = f.bars or (p.bar_from, p.bar_to or p.bar_from)
        if b[0] is None:
            notes.append("which bar? none named")
        else:
            lo, hi = max(1, min(b)), min(bars, max(b))
            p.bar_from, p.bar_to = fix("bar_from", p.bar_from, lo), fix("bar_to", p.bar_to, hi)
    if p.intent == "level":
        if f.gain_change_db is not None:
            p.gain_change_db = fix("gain", p.gain_change_db, f.gain_change_db)
        if f.muted is not None:
            p.muted = fix("muted", p.muted, f.muted)
    if p.intent == "add":
        have = {role_of(l.instrument) or l.instrument.lower() for l in p.layers}
        stem = lambda x: frozenset(re.sub(r"(?<=[a-z]{3})(?<!s)s$", "", t) for t in re.findall(r"[a-z]+", x.lower()))
        planned = [stem(l.instrument) for l in p.layers]
        covered = lambda w: any(q <= stem(w) or stem(w) <= q for q in planned)
        for w in f.instruments:                  # every instrument the words name gets a layer
            r = role_of(w) or w
            # "string pad" is covered by a planned "strings" layer: one instrument, not two
            if r not in have and w not in ("beat", "groove") and not covered(w):
                p.layers.append(LayerSpec(instrument=w))
                have.add(r)
                notes.append(f"added missing layer: {w}")
        if not p.layers:
            notes.append("nothing to add: name an instrument")
    return p, notes


def make_plan(text: str, session: dict, selected: Optional[str] = None,
              use_claude: bool = True) -> dict:
    from .llm import settings

    t0 = time.time()
    raw, by = None, "rules"
    if use_claude:
        cfg = settings()
        try:
            # keep "claude" label for Anthropic so Grooves' UI copy stays familiar
            label = "claude" if cfg.provider == "anthropic" else cfg.provider
            raw, by = llm_plan(text, session, selected), label
        except Exception as e:  # no key, network, refusal: code reads it instead
            log.warning("planner: %s failed (%s); using rules", cfg.provider, e)
    if raw is None:
        raw = rules_plan(text, session, selected)
    final, notes = check(raw, text, session, selected)
    return {"raw": raw, "plan": final, "by": by, "checks": notes, "plan_seconds": round(time.time() - t0, 2)}


# ---------- run it ----------

def run(band: Band, plan: Plan, text: str, tweak_amount: float = TWEAK_DEFAULT) -> list[str]:
    done: list[str] = []
    if plan.genre is not None or plan.key is not None:
        band.configure(style=plan.genre, key=plan.key)
        done.append(" · ".join(x for x in (f"genre {plan.genre}" if plan.genre else "",
                                           f"key {plan.key}" if plan.key else "") if x))
    t = plan.target
    if plan.intent in SLOT_INTENTS and not t:
        return done
    if plan.intent == "add":
        for spec in plan.layers[:4]:              # a runaway plan can't fill the strip
            l = band.add_layer(spec.instrument, spec.description, "small")
            done.append(f"added {l.name}")
    elif plan.intent == "tweak":                  # the words go to Stable Audio as written
        l = band.regenerate(t, description=text.strip()[:300], tier="small",
                            variation=tweak_amount, tweak=True)
        done.append(f"tweaked {l.name}")
    elif plan.intent == "new_part":
        l = band.regenerate(t, description=(plan.description or text).strip()[:300], tier="small")
        done.append(f"new part for {l.name}")
    elif plan.intent == "redo_bars" and plan.bar_from:
        l = band.punch_in(t, plan.bar_from, plan.bar_to, None, "small")
        done.append(f"redid bar{'s' if plan.bar_to != plan.bar_from else ''} "
                    f"{plan.bar_from}{'–' + str(plan.bar_to) if plan.bar_to != plan.bar_from else ''} of {l.name}")
    elif plan.intent == "level":
        cur = band.find(t)
        gain = None if plan.gain_change_db is None else cur.gain_db + plan.gain_change_db
        l = band.set_layer(t, gain, plan.muted)
        done.append(f"{l.name}: {'muted' if l.muted else f'{l.gain_db:+.0f} dB'}")
    elif plan.intent == "remove":
        if band.find(t).base is not None:  # your own loop: never delete it, put the original back
            done.append(f"{band.restore(t).name}: back to the original")
        else:
            band.remove(t)
            done.append(f"removed {t}")
    elif plan.intent == "polish":
        l = band.regenerate(t, tier="large", variation=POLISH_STRENGTH)
        done.append(f"polished {l.name} ({l.tier})")
    return done
