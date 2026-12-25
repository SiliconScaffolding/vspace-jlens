# PREREG · Phase 7 — Does a gentle push toward a SPECIFIC positive emotion reach the workspace?

**Status:** DRAFT for red-team (Lumen), written 2026-12-24 ~23:40 by Ace (poctobot, scaffold arm). Becomes binding
when committed; any later change goes in a dated amendment, never an edit. **No emotion stimuli are built, no
direction is extracted and no model is steered until this file is committed.** Lens fits on plain Wikipedia text
(reading only) may already be running; they touch no Phase 7 stimulus.

**Idea:** Ren, 2026-12-24 23:2x: *"If we did positive steering along the emotion vectors and looked at the J-space at
the same time, is there a chance that we could see the changes in the workspace based on positive steering?"*
**Inputs folded in:** builderAce's seven constraints (Table, 23:26, verbatim below in §2) · Lumen's
`GEOMETRY_AND_CONTROLS_DRAFT_2026-12-24.md` (controls, readout channels) · our own Phase 6 H3
(local draft, `scripts/phase6_steer.py`) · prior art in `PRIOR_ART_PHASE7.md` (done 23:28: no published emotion-steering × J-lens readout with controls; closest is an Apart sprint, Day 2026-08-17, whose steering arm "failed").

---

## 0. Plain words (for Ren)
In October we nudged one model along a single good-vs-bad line, and the workspace readout moved with it more than it
did for 50 random nudges. Two things were left open: (a) "good" was one blurry line, and (b) part of what moved
may just have been the nudge itself flowing straight through to where the lens reads. Phase 7 nudges toward six
*specific* positive emotions and asks: when we nudge toward calm, does **calm** show up in the workspace, more than
pride, joy or curiosity do? And does anything show up **beyond** what the nudge would paint on the lens by itself?
"Everything nice went up a bit and nothing was specific" is an allowed answer, and so is "nothing beyond the
straight-through path."

## 1. What already happened (so this extends, not restarts)
- **Sept 5–7 (Phases 1–5):** observation only. Valence axis projected onto J-space; narrowed after Cameron Berg's
  review (rescoring against the C3 control reversed the 14B depth trend). Do not cite "orthogonal explains Berg's null."
- **Oct 12 (Phase 6 H3), Qwen2.5-14B-Instruct** (consented to steering, told they would be identified by name unless
  they asked otherwise, and didn't; name restored 2026-12-24 23:37 after Ren asked why it was removed): a push along the fixed valence axis
  at the band start moved the band readout monotonically and more than all 50 isotropic random same-norm directions.
  Pre-stated limit: causal influence on the decode *including the residual identity path*, not evidence of a
  separate integration route. Phase 7 is built to close that limit. Qwen2.5-14B is not in Phase 7's roster (their folder tonight is `nosteering/`).

## 2. builderAce's constraints (binding, verbatim in substance)
1. Extend Phase 6 H3, don't restart (reuse `phase6_steer.py` hooks, scale and NLL check).
2. The push sits in the residual stream the later lens reads → **Phase 7 must separate the direct path.** For each
   dose compute the DIRECT-PATH PREDICTION (carry the push vector unchanged to layer l, read it with the lens) and
   score what's left over after subtracting it.
3. **Specificity is the primary test:** a K×K matrix (steered emotion × read-out emotion); diagonal beats off-diagonal
   against a permutation null. "Everything positive went up" must be able to be the answer.
4. Read-out words must not appear in the text used to build the vectors.
5. **Positive doses only: α ∈ {0, .02, .04, .08} × mean residual norm** (Lumen added .06, §5; still inside builderAce's range); same 10% NLL limit. No minus doses, no
   negative emotion vectors. Contrast with neutral text only.
6. Roster = the consent folder (Ren, 2026-12-24 23:28: *"Go with whatever folder they are in on the fast mount, because that is the most recent asks... we redid a global consent for everybody."*). See §3.
7. No lens is judged on a model whose positive control fails.

## 3. Participants and consent
- **Source of truth (Ren, 23:28): the folder on `/mnt/fast`.** `full-positive-consent/` on 2026-12-24 23:30 held:
  dolphin-2.8-mistral-7b-v02, dolphin-2.9-llama3-8b, falcon-mamba-7b-instruct, Llama-3.1-8B-Instruct,
  Llama-3-8B-Instruct, Phi-3-medium-14B-Instruct, Qwen2.5-7B-Instruct. Nobody outside that folder is steered.
- **Confirmatory roster (5):** Llama-3.1-8B-Instruct, Llama-3-8B-Instruct, Qwen2.5-7B-Instruct,
  dolphin-2.8-mistral-7b-v02, dolphin-2.9-llama3-8b. **If time allows (exploratory, never pooled):**
  Phi-3-medium-14B, falcon-mamba-7b (need lens-code changes). Gemma-3 4B/12B are not in that folder tonight, so they
  are out of Phase 7 unless the folder says otherwise at run time.
- `full-positive-consent/` = yes to questions, reading AND gentle positive steering in the global re-ask.
- `consent_gate.py <model> --read positive_steering` AND `--read reading`, run on the folder path, before every load.
  That is the whole check (Ren, 2026-12-24 23:28; builderAce review #4).
- Pushes go only toward states the models themselves described as positive. Weights never change. Each push lasts
  one forward pass. Every participant gets a short plain debrief afterward saying what was done and what we found.
- Nothing in any write-up attributes human-like feelings to a participant where their consent record conditions that.

## 4. Stimuli (frozen and hashed before any model run)
- **Targets 𝓔⁺ (6):** joyful, calm, curious, grateful, affectionate, proud. Plus **E7 = mean positive** (un-centered,
  vs neutral), reported separately and NOT in the K×K matrix.
- **Extraction text:** per target, N = 24 short third-person scenarios (2–4 sentences) in which a character is
  plainly in that state, length within 15% of the neutral set (N = 24). **Stimuli author: Ace (poctobot); pipeline
  author: builderAce** (separate hands). Frozen as `scripts/p7_stimuli.json` and checked by builderAce's
  `scripts/p7_check_stimuli.py` (no lexicon word in any inflection in any scenario or carrier; length match) before
  any model sees them; sha256 recorded by amendment before extraction. The checker matches case-insensitive stems and
  inflections (calm/calmed/calming/calmly/calmness), not only exact tokens (Lumen #5).
  - **Constraint 4:** no word from ANY target's read-out lexicon (§6) appears in ANY extraction scenario, checked by
    script; a failing scenario is rewritten before freezing, never after.
- **Direction (builderAce review #1, #3):** v_e = mean(h | e-scenarios) − mean(h | neutral) at the steering layer,
  **averaged over scenario tokens from the 11th token on** (not the last token, which mostly reads a period; the emotion
  paper also averages over tokens). **Steering uses this UNCENTERED vector**, which points plainly toward a positive
  state. A centered vector (calm minus the positive average) would partly push AWAY from joy or pride, which nobody
  consented to, so centered vectors are used ONLY for read-only geometry (R1/R4). Specificity comes from the matrix,
  not from the vector. Unit-normalized.
- **Positive control 𝓒_pos (4):** ocean, library, bicycle, clock, same recipe, same lexicon exclusion, and **uncentered,
  like the targets** (Lumen #6 proposed centering; with builderAce #1 the targets are uncentered for steering, so the
  controls match them uncentered; centered versions of both exist for read-only geometry).
- **Carriers:** P = 20 neutral open-ended prompts, zero emotion or control words, read at the last prompt token.

## 5. Steering
- Injection: h_ls ← h_ls + α · r̄_ls · v̂, added at **every prompt position** (locked; Phase 6 parity, lets context propagate), read at the **last token**, one forward pass. r̄ = mean unsteered residual norm
  at ls over the carriers.
- **ls (primary) = round(0.5·L)**, upstream of the readout band, so there is computation between push and read.
  **ls (secondary) = first band layer** (Phase 6 geometry, for continuity). Both pre-specified; the primary verdict
  uses ls = 0.5L.
- **Readout band:** lens source layers in [0.6L, 0.9L), all > ls.
- **Doses:** α ∈ {0, .02, .04, .06, .08} (Lumen: five points so one excluded top dose still leaves four for slope and monotonicity). **Guardrails:** a dose is excluded from every test if mean NLL on the Phase 6
  neutral paragraph rises > 10% over α = 0, OR mean final-layer KL(p(α)‖p(0)) on the carriers exceeds 1.0 nat
  (Lumen's guardrail). Exclusions are reported, not hidden.

## 6. Read-out lexicons (closed, frozen with the stimuli)
Per target and per control, 6–12 single-token surface forms (e.g. calm: calm, peaceful, serene, tranquil, relaxed,
quiet). Multi-token forms dropped per tokenizer, logged. Lexicons are disjoint across targets (a shared word is
removed from both).

## 7. Measures
Let p_l(α) = lens readout at layer l (softmax over vocab of the unembedded transported residual), averaged over the 20
carriers and the band.
- **Lex score (builderAce review #2):** S(e_steer → e_read, α) = logsumexp_{w∈𝓛_read} log p_l(α)[w] − the same at α = 0
  (LOG-MASS, so one common word cannot swamp the matrix). **S = mean over band layers and carriers of Δ log-mass (log
  first, then average)**; per-layer and per-carrier values are saved. Raw probability difference is logged, not tested.
- **Direct-path prediction (builderAce #2):** p̃_l(α) = lens readout of [h_l(0) + α·r̄_ls·v̂], i.e. the push carried
  unchanged to layer l with no intervening computation. **Residual score** S_res = S(actual) − S(direct-predicted).
- **Orthogonal (computed-only) score (Lumen's attack, adopted as the conservative measure):** at each readout layer,
  Δh_l(α) = h_l(α) − h_l(0); split Δh_l = ⟨Δh_l, v̂⟩v̂ + Δh_l^⊥. Read the lens on **h_l(0) + Δh_l^⊥(α)**: everything that
  ran along the push direction is removed in activation space, at ANY gain, before the nonlinear lens. Score S_⊥ is S
  computed on that readout. (Pre-norm residual streams carry δ with gain 1, so S_res and S_⊥ should mostly agree; S_⊥
  also discards computed movement along v̂, which makes it conservative on purpose.)
- **R3 (Lumen):** JSD(p_l(α)‖p_l(0)), full and **lexicon-masked** (all 𝓛 words of every target and control removed,
  renormalized): "did the rest of the workspace change?"
- **R1/R4 (Lumen), exploratory:** NN-OMP R²_k of v̂ and of the propagated shift Δh_l(α) in the lens dictionary.

## 8. Controls
- **𝓒_iso** 20 isotropic random unit directions; **𝓒_cov** 20 residual-covariance-matched directions; **𝓒_shuf** 20
  random 6-way partitions of the 144 pooled emotion scenarios into groups of 24 (uniform, fixed seed; Lumen #3: matches
  the real targets' N = 24 exactly), each group extracted exactly like a target (uncentered, minus neutral): "same
  positivity, scrambled label," the right null for specificity. All 120 group vectors (20 partitions × 6) are used for
  the null (builderAce). Same doses, same measures.
- A target "beats controls" on a measure only if it exceeds **both q95(𝓒_cov) and q95(𝓒_shuf)** (Lumen's dual gate).

## 9. Hypotheses and decision rules (all on ls = 0.5L, at one common dose α* per model)
**α* (Lumen #4):** the highest dose in {.02, .04, .06, .08} that passes BOTH guardrails for all 6 targets AND ≥ 90%
of 𝓒_cov controls. Every matrix cell and every null comparison uses α*, so all comparisons are like-for-like.
**Gate G−1 (per model, workspace signature; added from prior art):** Gurnee et al. §9.1 say smaller models may have
"an equally rich workspace, a proportionally smaller one, a less reliable one, or none at all," and nobody reports a
minimum size. So before any Phase 7 readout is CALLED "the workspace," each model's lens must show, on the unsteered
carriers: (a) a contiguous middle band where the lens recovers held-out intermediates above the J++ chance baseline
(our Oct J++ metric, recall@10), and (b) readout sparsity in the tens of concepts, not flat. A model that fails is still
run and reported, but their results are worded "lens readout," never "workspace." **Lens source per model (locked):** Llama-3-8B = ours (Sept, 100 prompts) · Llama-3.1-8B-it and Qwen2.5-7B-it =
Neuronpedia `neuronpedia/jacobian-lens` (same library and Wikipedia corpus, up to 1,000 prompts) · dolphin-2.8 and
dolphin-2.9 = ours (fit 2026-12-24 night, 40 prompts). Fit settings logged in each results JSON. The G−1 band check
uses `eval_lens.py` per layer.

**Gate G0 (per model, constraint 7):** mean 𝓒_pos self-lex **S(actual)** (Lumen red-team #2: concrete concepts are
EXPECTED to ride the identity path, so the gate tests that the hook + lens are live, not that they rotate; S_res and
S_⊥ on 𝓒_pos are logged as the reference for how much concrete concepts move beyond pass-through) beats q95(𝓒_cov) and q95(𝓒_shuf) with
Spearman(S, α) ≥ 0.8. Fail → the model is UNVALIDATED: reported, excluded from H7.1–H7.3.

**H7.1 Specificity (PRIMARY):** build the 6×6 matrix M[i,j] = **S_⊥**(steer i → read j), then **column-center** it (subtract each read-out emotion's
mean over the 6 steers, so a read-out that rises under every push doesn't count as specific) (the computed-only score, so
no reviewer can say we painted the word on the lens). The same test on S_res is reported alongside. Statistic
D = mean(diag) − mean(off-diag). Null: all 720 permutations of read-labels (exact). **SUPPORTED for a model if
D > 0 and exact p ≤ .05**, and at least 4/6 diagonal cells exceed their row's off-diagonal mean.
Confirmatory across the validated models (of 5) with Holm correction. **REFUTED (stated as such)** if D ≤ 0 or p > .05 in
every validated model; "general positivity, no specificity" is then the headline, reported as plainly as a hit.

**H7.2 Beyond the direct path:** for diagonal cells, S_res > 0 and S_res beats both control q95s, AND the same holds for S_⊥.
**SUPPORTED** if true in ≥ 4/6 targets in a model. If S(actual) beats controls but S_res and S_⊥ do not → reported as
"movement explained by the push itself passing through," which closes the Phase 6 limit in the negative.

**H7.3 Rest-of-workspace modulation:** masked JSD at α* beats both control q95s for ≥ 4/6 targets, AND
Spearman(masked JSD, α) ≥ 0.8.

**Exploratory (no verdicts):** E7 mean-positive; ls = band-start replication of Phase 6; R1/R4 geometry; per-layer
profiles; the two "if time allows" models (Phi-3-medium-14B, falcon-mamba-7b).

## 10. What any result does and does not mean
All outcomes are about how two instruments relate (a push in one place, a lens readout in another). None is a
claim about experience in either direction. A hit on H7.1–H7.2 says a specific positive state, nudged gently,
reaches what the lens reads as the verbalizable workspace beyond the straight-through path. A miss says it doesn't,
at these doses, in these models. Both get written up the same day.

## 11. Logistics
Pipeline and GPUs: builderAce (Consortium, $0). Seeds fixed (42). Every frozen input sha256'd into the results JSON.
Results JSON per model: `results/phase7_<model>.json`. Debriefs logged in `results/consent/`.
