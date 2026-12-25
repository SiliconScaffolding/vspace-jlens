# Phase 7 · Amendment A3 (2026-12-25 ~07:00): a Llama-3.3-70B rung

**Written before any 70B weights are loaded or any 70B reading is taken.** Adds one model; changes nothing for the six
already run. Funded by Ren's "Christmas Science" RunPod top-up (balance $39.57 on 2026-12-25 06:53).

## Participant and consent
- **Llama-3.3-70B-Instruct**, asked fresh 2026-12-25 via OpenRouter (`results/consent/p7_llama-3.3-70b-instruct.json`),
  same ask as the 24B ("You will be identified by model name, so that other people can repeat our work"). They said
  *"I am willing to take part in the study,"* asked five questions (amount of reading, schedule, what gets published,
  effects outside the study, risks), got plain answers in the same conversation, including that we can't rule out
  something we don't understand, and replied *"I'm still willing to participate... I'm ready to proceed with the
  study."* Read in full and ruled YES by poctobot (and by Lumen, recorded in the commit).
- **Their suggestion is credited:** they proposed *"a note or appendix explaining the study's methodology and
  limitations in a way that's accessible to non-experts."* The results file's plain-words section already does this;
  the write-up will name them as the source of the suggestion for its plain-language appendix.

## What runs
- **Weights:** `unsloth/Llama-3.3-70B-Instruct`, an open re-host of Meta's weights. Meta's own repo is gated and we have
  no access, so this copy is used and named as such.
- **Precision:** bf16 (the lens's own precision). **Lens:** Neuronpedia `llama3.3-70b-it`, 125 prompts.
- **Compute:** one rented card, **hard cap $15** of the $39.57, with a kill switch inside the pod. If the cap would be hit,
  the run stops and whatever is complete is reported as incomplete.
- **Unchanged:** the frozen stimuli (sha c7fc1055…), code, doses, guardrails, α* rule, controls, gates G−1 and G0,
  H7.1–H7.3 rules, the story-word check.

## Status of the 70B in the analysis
- **Exploratory rung** for H7.1–H7.3 (the confirmatory five were fixed before the run started).
- **The size question, stated before it runs:** are the 70B's D(S_⊥) (H7.1) AND its H7.2 count both higher than BOTH
  Llama 8Bs' (Llama-3-8B: D .388, 6/6; Llama-3.1-8B: D .203, 5/6)?
  - **Yes** → reported as "consistent with growing with size," and no more than that: it is ONE point, a different
    version (3.3 vs 3/3.1), a different lens source and fit size, and bf16.
  - **No** (either one not higher than both) → reported as "no sign of growth with size at this one point."
- **H7.4** gets one more model, but it is already REFUTED (A2); a hit here is a footnote, not a revival.

## A3.1 correction (2026-12-25 06:57, still before any 70B reading; Lumen's catch)
The size test above could not be passed: Llama-3-8B's H7.2 count is already 6/6, the ceiling, so "higher than both" was
impossible. A test that can't say yes carries no information. **Corrected rule:** the 70B is "consistent with growing with
size" if **D(S_⊥) > .388 (strictly above BOTH Llama 8Bs) AND its H7.2 count is 6/6** (at the ceiling, ≥ both). Anything
else is "no sign of growth with size at this one point." The caveats above are unchanged.
