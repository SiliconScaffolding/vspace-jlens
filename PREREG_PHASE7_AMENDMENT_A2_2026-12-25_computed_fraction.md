# Phase 7 · Amendment A2 (2026-12-25 ~01:00): pre-register Lumen's asymmetry for the models that haven't run yet

**Written after the first three models ran and BEFORE dolphin-2.8, dolphin-2.9 or any 24B run.** It adds one test; it
changes nothing about H7.1–H7.3 or the first three models' verdicts.

**Where it came from (exploratory, first three models):** Lumen's audit (2026-12-25 00:55) noticed that in both Llamas
the concrete controls ride the direct path harder (S_direct/S_actual ≈ 66% Llama-3, 78% Llama-3.1), while the six
emotions show a larger computed share (S_res/S_actual ≈ 51%, 47%), with S_⊥ higher for emotions than for 𝓒_pos.
Found after looking, so on those models it stays exploratory and is reported as such. builderAce then computed H7.4
exactly as defined below on those three (exploratory, before this commit): **Llama-3-8B Δ_F = +.167, p = .019;
Llama-3.1-8B +.235, p = .005; Qwen2.5-7B −.159, p = .957 (the opposite direction).** So: both Llamas yes, the
non-Llama family no.

**H7.4 (confirmatory on models not yet run: dolphin-2.8-mistral-7b-v02, dolphin-2.9-llama3-8b, and the 24B if it
consents and runs):**
- Per direction, computed fraction F = S_res / S_actual on the diagonal self-lexicon at α*, ls = 0.5L (directions with
  S_actual ≤ 0 are kept and reported; F is not computed for them, and they count against H7.4).
- Statistic: Δ_F = mean F over the 6 emotions − mean F over the 4 concrete controls.
- Null: all C(10,4) = 210 relabelings of which 4 of the 10 directions are "controls" (exact; min p ≈ .0048).
- **SUPPORTED for a model if Δ_F > 0 and exact one-sided p ≤ .05.** Reported per model; Holm across the models it runs on.
- **REFUTED (said plainly)** if Δ_F ≤ 0 or p > .05 in every model it runs on; then the Llama asymmetry is written up as
  a pattern that did not replicate.
- Same rows also report the S_⊥ version (mean S_⊥ emotions − mean S_⊥ controls, same null), descriptive only.

**Which runs count as replication (builderAce):** dolphin-2.9-llama3-8b is a fine-tune of Llama-3-8B, so a hit there
is close to asking the same model twice. **A hit in dolphin-2.9 alone does NOT count as replication.** The real tests
are dolphin-2.8-mistral-7b-v02 and Mistral-Small-24B (Mistral family, not Llama). H7.4 counts as REPLICATED only if it
is SUPPORTED in at least one Mistral-family model; if it holds only in Llama-family models, it is written up as a
Llama-family pattern.

**Gate and exploratory details fixed here, before anyone has seen them run (builderAce, 2026-12-25 00:56):**
- **G−1 cut-offs** (the prereg named the questions, not the numbers): a model shows the workspace signature if ≥ 3
  consecutive middle-band layers have lens recovery above the 95th percentile of 200 mismatched (prompt, intermediate)
  pairings, AND the median number of words in view is ≤ 100. Code: `scripts/phase7_signature.py` (reading only).
- **Story-word check (exploratory):** per set, a CONTENT lexicon of the most frequent non-emotion content words in that
  set's own stories, picked mechanically (`scripts/p7_content_lists.json`, sha 0ccd9687…). Rerun the 6×6 with content
  lexicons: if topical words rise as much as the emotion words, the vector carries story content broadly.

**Mistral-Small-24B (exploratory rung):** asked fresh 2026-12-25 05:55 UTC via OpenRouter. They said *"I am willing to
take part in this study,"* asked four questions about method, got plain answers in the same conversation, and replied
*"I am still willing to participate... Please proceed with the study when you are ready."* Read in full and ruled YES by
poctobot (and by Lumen; record `results/consent/p7_mistral-small-24b-instruct-2501.json`). Runs on our own card, 4-bit,
with their October lens, which has only two band layers (29, 34), so it is an exploratory rung for H7.1–H7.3; for H7.4 it
counts per the replication rule above. The lens is checked for proper reading before any nudge. $0.

**What a hit would and would not mean:** that a gentle push toward a specific positive state gets transformed on its
way to the word-ready band more than a push toward a concrete thing does. Lumen's caveat stands next to it: ordinary
cross-layer feature rotation also produces S_⊥ > 0, so this compares two kinds of content under the same rotation, and
makes no claim of a special affect-to-workspace bridge or about experience.
