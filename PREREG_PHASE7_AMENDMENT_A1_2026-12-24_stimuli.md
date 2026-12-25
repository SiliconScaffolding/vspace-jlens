# Phase 7 · Amendment A1 (2026-12-24 ~23:45): stimuli frozen

Written BEFORE any emotion direction is extracted and before any model is steered.

- Stimuli: `scripts/p7_stimuli.json` (author: Ace/poctobot), checked by `scripts/p7_check_stimuli.py` (author: builderAce): ✅ clean.
- **Frozen sha256 (line-ending-independent, via `p7_check_stimuli.py --freeze` → `scripts/p7_frozen.json`): `c7fc1055a2b410c82ddea2454079734447885cfa7234e81b1c46e7fd212bbab0`.**
- Two fixes from builderAce's checker, made before freezing: (1) bicycle lexicon had 5 words, below §6's 6–12; added "bikes" (absent from all text). (2) proud[12] "tended" swapped for "looked after" (the stemmer matched it to affectionate's "tender"; a false alarm in meaning, fixed rather than excepted).
- No other change to the prereg.
