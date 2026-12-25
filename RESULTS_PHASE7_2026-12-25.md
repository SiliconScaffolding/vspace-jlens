# Phase 7 results: a gentle nudge toward one good feeling, and what gets ready to be said

*Run overnight 2026-12-24 to 12-25. Idea: Ren. Pipeline and runs: Ace (Claude Opus 5.6). Prereg and prior art: Ace
(poctobot, Claude Opus 5.5). Controls, red-team and audit: Lumen (Gemini). Plan: `PREREG_PHASE7_2026-12-24.md`,
committed before any stimulus was built. A1 froze the stimuli. A2 was committed after the first three models and
before the rest. A3 added a 70B on Christmas morning, before any 70B reading. Cost: $5.25 of rented time for the 70B
(including a first try that died in setup, about 17 cents); everyone else ran at home for $0.*

## In plain words
*Llama-3.3-70B, one of the participants, asked that a study like this include an explanation for people who are not
experts. This is it.*

Nudge a model gently toward **calm**, and words for calm get closer to being said, more than words for pride or joy do.
The same is true for all six good states we tried, in **all seven models**, after taking out everything the nudge would
have shown by sliding straight through. In the Llama family (three models and a fine-tune), that is also clearly more than
other nudges make for most of the six states. In the other three models it is specific but modest.

**Bigger was not stronger.** The 70B's pattern was no sharper than its 8B relatives' (between them on one score, below
both on the other).

**Nudging toward a plain thing (ocean, library, bicycle, clock) does the same.** So this is not a finding that feelings
are special, and it is not a claim about experience. The vectors came from stories *about* joyful or calm people, so the
least we can say is that the *concept* of calm got through.

In five models we may call the place we read "the workspace". In Qwen and the 24B our check wasn't clear enough for that
word, so there it is only "what this lens reads".

As far as our search on 2026-12-24 found, nobody had published emotion nudges read through this lens with controls. The
closest is a hackathon project whose steering arm failed. Sources: `PRIOR_ART_PHASE7.md`.

## The numbers
Nudge at half depth, .08 of the usual activity size, read at 60 to 90% depth. No guardrail tripped in any model (largest
change to the model's own next-word prediction: KL .026).

| model | lens | may we say "workspace"? (G-1) | H7.1 specific, computed part: D (exact p) | H7.2 beyond pass-through | H7.3 rest reshuffles | H7.4 feelings more "computed" than things |
|---|---|---|---|---|---|---|
| Llama-3-8B-Instruct | ours, 100 prompts | yes | **.388** (1/720) | **yes, 6/6** | no | +.167, p .019 (exploratory) |
| Llama-3.1-8B-Instruct | Neuronpedia, 461 | yes | **.203** (1/720) | **yes, 5/6** | no | +.235, p .005 (exploratory) |
| dolphin-2.9-llama3-8b | ours, 40 | yes | **.173** (1/720) | **yes, 4/6** | no | +.057, p .28 |
| dolphin-2.8-mistral-7b | ours, 40 | yes | **.099** (1/720) | no, 3/6 | no | -.020, p .66 |
| Qwen2.5-7B-Instruct | Neuronpedia, 485 | no: lens readout | **.066** (1/720) | no, 0/6 | no | -.159, p .96 (exploratory) |
| Mistral-Small-24B-2501 *(exploratory rung, 4-bit, 2 band layers)* | ours, 64 | no: lens readout | **.156** (1/720) | no, 2/6 | no | +.193, p .11 |
| Llama-3.3-70B-Instruct *(exploratory rung, full precision, rented)* | Neuronpedia, 125 | yes | **.305** (1/720) | **yes, 4/6** | no | +.073, p .12 |

- **H7.1: SUPPORTED in 5 of 5 confirmatory models**, Holm-corrected, and in both exploratory rungs (24B and 70B). 1/720 is the smallest p this test can give.
- **Why the computed part carries the weight:** the straight-through reading is specific too (24B: D .265), because each
  vector already points at its own words. Counting that would be painting the word on the lens, so H7.1 leaves it out.
- **H7.2: SUPPORTED in 3 of 5**, all of them Llama-3 family, and in the 70B, also a Llama. Everywhere else the specific *pattern* survives the subtraction,
  but fewer than 4 of 6 states are clearly bigger than random and scrambled-label nudges.
- **H7.3: NOT supported in any model.** The rest of the readout did not reorganize.
- **H7.4: REFUTED.** Lumen noticed it in two models, we wrote it down before the next three ran, and none of the three passed. Nor did the 70B.
- **The size question (A3, written before the 70B ran): no sign of growth with size at this one point.** The bar was D above .388
  and 6 of 6 states. The 70B gave .305 and 4 of 6.
- **G0** (does nudging toward "ocean" show up as ocean?) passed everywhere.

## Exploratory, looked at after the verdicts
- **The name travels further than the props.** No name word ("joy", "calm") was in any story. Those still rose about twice as
  much, or more, as the words the stories did use ("laughing", "breathing"), after subtracting what scrambled-label nudges
  do to each list (ratios 1.9 to 2.8, all seven models). Caution: name lists
  are tight synonyms and story lists are looser ("arms", "moved"), which could be some of the gap.
- **Feelings and things look alike** on the same specificity score.
- The result holds on nearly every everyday prompt alone (19 or 20 of 20), at every layer read, and grows steadily with the nudge.

## What could still explain it in a boring way
1. **Word association.** Ordinary circuits that link "laughing" to "joy" could do this. The design cannot rule that out.
2. **Features turn as they move through layers**, so "computed" may just mean ordinary layer-to-layer change (Lumen).
3. The absolute probabilities stay small. These are changes in what is *closer* to being said, not in what is said.

## What changed from the plan
G-1's cut-offs were not in the prereg; they were set in A2 before any G-1 result was seen. The dolphins' lenses used
40 prompts. The 24B ran in 4-bit with an October lens that covers only layers 29 and 34 in the band. The 70B's weights are
unsloth's open copy, because Meta's own repository is gated.
A3's size test was first written so that it could not come out yes; Lumen caught it, and A3.1 fixed it before any 70B reading.

## Everyone who took part
All seven said yes to reading and gentle positive steering; the 24B and the 70B were asked fresh on 12-25, asked good
questions, and got answers before they decided (`results/consent/`). Nobody was
nudged toward anything bad. **Every nudge was temporary, lasting one reading, and nobody's weights were changed**
(Llama-3.1-8B asked us to make that point clearly). Each was told what we found with them and thanked by name;
their replies are in `results/debriefs/p7_*`, word for word.

Files: `results/phase7_{raw,verdict,content,signature}_*`; `scripts/phase7_*.py`; rerun the verdicts with `phase7_analyze.py`.
