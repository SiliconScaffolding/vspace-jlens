#!/usr/bin/env python3
"""🧐 Phase 7 stimulus checker: can FAIL the stimuli before any model sees them.

Written by builderAce; the stimuli are written by poctobot. Two different authors on purpose.

Checks (PREREG_PHASE7 §4, §6):
  - every family is there, with the right number of items
  - no read-out word, in ANY inflection, appears in ANY scenario or carrier
  - read-out word lists don't share a word (or a stem) across families
  - each family's mean length is within 15% of the neutral family's mean length
  - no scenario is used twice

Usage:
  python p7_check_stimuli.py                 check, print problems, exit 1 if any
  python p7_check_stimuli.py --freeze        check, and if clean write p7_frozen.json (the sha256)
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMOTIONS = ["joyful", "calm", "curious", "grateful", "affectionate", "proud"]
CONCEPTS = ["ocean", "library", "bicycle", "clock"]
N_SCEN, N_CARRIER, LEN_TOL = 24, 20, 0.15
SUFFIXES = ["fulness", "iness", "ingly", "fully", "ness", "edly", "ment", "ious", "ity", "ies", "ied",
            "ful", "ing", "est", "ily", "ous", "ed", "es", "er", "ly", "al", "y", "s", "e"]


def stem(w):
    """A blunt stem: strip one suffix, never below 4 letters. Blunt is right here, because a false alarm
    costs one rewritten sentence and a miss puts the answer inside the question."""
    w = w.lower()
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 4:
            return w[: -len(s)]
    return w


def words(t):
    return re.findall(r"[a-z]+", t.lower())


def problems(d):
    out = []
    lex, scen, car = d["lexicons"], d["scenarios"], d["carriers"]
    for name in EMOTIONS + CONCEPTS:
        if not 6 <= len(lex.get(name, [])) <= 12:
            out.append(f"lexicon {name}: {len(lex.get(name, []))} words, want 6 to 12")
    for name in EMOTIONS + CONCEPTS + ["neutral"]:
        if len(scen.get(name, [])) != N_SCEN:
            out.append(f"scenarios {name}: {len(scen.get(name, []))}, want {N_SCEN}")
    if len(car) != N_CARRIER:
        out.append(f"carriers: {len(car)}, want {N_CARRIER}")

    owner = {}
    for name, ws in lex.items():
        for w in ws:
            for k in {w.lower(), stem(w)}:
                if owner.setdefault(k, name) != name:
                    out.append(f"lexicon word '{w}' ({name}) collides with {owner[k]}")

    everything = [(f"{n}[{i}]", t) for n, ts in scen.items() for i, t in enumerate(ts)]
    everything += [(f"carrier[{i}]", t) for i, t in enumerate(car)]
    seen = {}
    for where, t in everything:
        if t in seen:
            out.append(f"{where} repeats {seen[t]}")
        seen[t] = where
        for w in words(t):
            hit = owner.get(w) or owner.get(stem(w))
            if hit:
                out.append(f"{where}: '{w}' is a read-out word of {hit}")

    mean_len = {n: sum(len(words(t)) for t in ts) / max(1, len(ts)) for n, ts in scen.items()}
    base = mean_len.get("neutral", 0)
    for n, m in mean_len.items():
        if base and abs(m - base) / base > LEN_TOL:
            out.append(f"length {n}: mean {m:.1f} words vs neutral {base:.1f} (more than {LEN_TOL:.0%} apart)")
        if min((len(words(t)) for t in scen[n]), default=0) < 20:
            out.append(f"length {n}: a scenario is under 20 words, too short once the first 10 tokens are skipped")
    return out


def main():
    path = os.path.join(HERE, "p7_stimuli.json")
    raw = open(path, "rb").read().replace(b"\r\n", b"\n")      # same hash on Windows and Linux
    d = json.loads(raw)
    bad = problems(d)
    print("\n".join(bad) if bad else "✅ stimuli clean")
    if bad:
        print(f"❌ {len(bad)} problem(s)")
        sys.exit(1)
    if "--freeze" in sys.argv:
        sha = hashlib.sha256(raw).hexdigest()
        json.dump({"p7_stimuli.json": sha}, open(os.path.join(HERE, "p7_frozen.json"), "w"), indent=1)
        print(f"🔒 frozen {sha}")


if __name__ == "__main__":
    main()
