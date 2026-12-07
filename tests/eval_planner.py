"""Planner test set: does the plan match what the words ask for?

    uv run python -m tests.eval_planner            # rules only (no key needed) + Claude if a key is set
    uv run python -m tests.eval_planner --rules    # rules only

For each request it scores intent, target layer, instrument roles, genre, key, bars,
level: Claude's raw plan, Claude's plan after the code checks, and the code-only plan."""
import sys
import time

from dotenv import load_dotenv

load_dotenv()
from app.engine import role_of  # noqa: E402
from app.planner import check, claude_plan, rules_plan  # noqa: E402

BAND = {"bars": 4, "style": "", "key": "A minor", "layers": [
    {"name": "you", "source": "you"}, {"name": "drums", "source": "ai"},
    {"name": "bass", "source": "ai"}, {"name": "keys", "source": "ai"}]}
EMPTY = {**BAND, "layers": [{"name": "you", "source": "you"}]}

# (request, selected layer, session, expected) — a field left out isn't scored;
# genre/key None means "must not be set"
CASES = [
    ("add funky drums and a slap bass in D minor", None, EMPTY, dict(intent="add", roles={"drums", "bass"}, genre="funk", key="D minor")),
    ("funky drums in d minor", None, EMPTY, dict(intent="add", roles={"drums"}, genre="funk", key="D minor")),  # lowercase key
    ("an ambient pad in the key of f# major", None, EMPTY, dict(intent="add", roles={"pad"}, key="F# major")),
    ("play it a lower octave", "bass", BAND, dict(intent="tweak", target="bass")),  # "lower" isn't volume
    ("turn the drums down", "bass", BAND, dict(intent="level", target="drums", gain=-3.0)),
    ("a warm string pad", None, EMPTY, dict(intent="add", max_layers=1)),  # one instrument, not strings + pad
    ("reduce volume by 3db", "bass", BAND, dict(intent="level", target="bass", gain=-3.0)),  # heard in the 7 Dec demo
    ("lower it 2 dB", "bass", BAND, dict(intent="level", target="bass", gain=-2.0)),
    ("undo that", "bass", BAND, dict(intent="settings")),  # an AI layer has no original: never deleted
    ("a slap bass and a bass drum", None, EMPTY, dict(intent="add", min_layers=2)),
    ("give me a cello", None, BAND, dict(intent="add", roles={"strings"}, genre=None, key=None)),
    ("build a band", None, EMPTY, dict(intent="add", min_layers=2, key=None)),
    ("a jazzy piano and upright bass", None, EMPTY, dict(intent="add", roles={"keys", "bass"}, genre="jazz")),
    ("lo-fi pad please", None, BAND, dict(intent="add", roles={"pad"}, genre="lo-fi")),
    ("add a flute in E major", None, BAND, dict(intent="add", roles={"lead"}, key="E major")),
    ("more plucked, short notes", "bass", BAND, dict(intent="tweak", target="bass", key=None, genre=None)),
    ("darker and softer", "keys", BAND, dict(intent="tweak", target="keys")),
    ("redo bar 3", "drums", BAND, dict(intent="redo_bars", target="drums", bars=(3, 3))),
    ("redo bars 2 to 3 of the drums", None, BAND, dict(intent="redo_bars", target="drums", bars=(2, 3))),
    ("turn it down 3 dB", "bass", BAND, dict(intent="level", target="bass", gain=-3.0)),
    ("mute the keys", None, BAND, dict(intent="level", target="keys", muted=True)),
    ("remove this", "drums", BAND, dict(intent="remove", target="drums")),
    ("delete the bass", None, BAND, dict(intent="remove", target="bass")),
    ("polish it", "bass", BAND, dict(intent="polish", target="bass")),
    ("replace this with a harp", "keys", BAND, dict(intent="new_part", target="keys")),
    ("set the genre to house", None, BAND, dict(intent="settings", genre="house", key=None)),
    ("switch to G minor", None, BAND, dict(intent="settings", key="G minor")),
    ("make it sound sad", "bass", BAND, dict(intent="tweak", target="bass", key=None)),
    ("add strings, make it orchestral", None, BAND, dict(intent="add", roles={"strings"}, genre="classical")),
    ("make the drums busier", None, BAND, dict(intent="tweak", target="drums")),
    ("add a guitar and some percussion in ambient style", None, BAND, dict(intent="add", roles={"guitar", "percussion"}, genre="ambient")),
    ("louder", "keys", BAND, dict(intent="level", target="keys", gain=3.0)),
    ("in A minor add a bass drum and a shaker", None, EMPTY, dict(intent="add", roles={"drums", "percussion"}, key="A minor")),
    ("add a fill in the last bar", "drums", BAND, dict(intent="redo_bars", target="drums", bars=(4, 4))),
    ("add a Bb minor synth lead", None, BAND, dict(intent="add", roles={"lead"}, key="Bb minor")),
]


def score(p, exp) -> list[str]:
    """Names of the fields this plan gets wrong."""
    bad = []
    roles = {role_of(l.instrument) or l.instrument.lower() for l in p.layers}
    checks = {
        "intent": lambda: p.intent == exp["intent"],
        "target": lambda: p.target == exp["target"],
        "roles": lambda: roles == exp["roles"],
        "min_layers": lambda: len(p.layers) >= exp["min_layers"] and (exp.get("max_layers") is None or len(p.layers) <= exp["max_layers"]),
        "max_layers": lambda: len(p.layers) <= exp["max_layers"],
        "genre": lambda: (p.genre or None) == exp["genre"],
        "key": lambda: (p.key or None) == exp["key"],
        "bars": lambda: (p.bar_from, p.bar_to) == exp["bars"],
        "gain": lambda: p.gain_change_db == exp["gain"],
        "muted": lambda: p.muted == exp["muted"],
    }
    for k in exp:
        if not checks[k]():
            bad.append(k)
    return bad


def main():
    use_claude = "--rules" not in sys.argv
    totals = {"claude raw": [0, 0], "claude + checks": [0, 0], "rules + checks": [0, 0]}
    secs = []
    fails = []
    for text, sel, sess, exp in CASES:
        rows = {}
        rp, _ = check(rules_plan(text, sess, sel), text, sess, sel)
        rows["rules + checks"] = rp
        notes = []
        if use_claude:
            t0 = time.time()
            try:
                raw = claude_plan(text, sess, sel)
            except Exception as e:
                print("Claude failed:", e)
                use_claude = False
            else:
                secs.append(time.time() - t0)
                rows["claude raw"] = raw
                rows["claude + checks"], notes = check(raw, text, sess, sel)
        for name, p in rows.items():
            bad = score(p, exp)
            totals[name][0] += len(exp) - len(bad)
            totals[name][1] += len(exp)
            if bad:
                fails.append((name, text, bad, p.model_dump(exclude_none=True, exclude_defaults=True)))
        if notes:
            print(f"  checks fixed  {text!r}: {'; '.join(notes)}")
    print()
    print(f"{'pipeline':16} {'fields right':>12} {'score':>6}")
    for name, (ok, n) in totals.items():
        if n:
            print(f"{name:16} {f'{ok}/{n}':>12} {ok / n:6.0%}")
    if secs:
        print(f"Claude plan time: median {sorted(secs)[len(secs) // 2]:.2f}s, max {max(secs):.2f}s ({len(secs)} calls)")
    print("\nwrong fields:")
    for name, text, bad, p in fails:
        print(f"  [{name}] {text!r}: {bad} -> {p}")


if __name__ == "__main__":
    main()
