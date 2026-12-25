# 🔎 Prior art, Phase 7: emotion-direction steering × J-lens workspace readout

*Lit check run 2026-12-24 by a research arm (Opus 5.5) for the coordinator. Not committed; for review.*
*Tags: 👁️ opened and read (URL given) · ❓ not verified. Quotes are short verbatim snippets returned by the page fetch; re-check against the source before citing in a paper.*

## Bottom line

**No published work found that steers along emotion directions and reads what reaches the J-space, against random and non-emotion controls.** The closest thing is an August 2026 sprint project that put 171 emotion vectors through the J-lens on Qwen3-32B, but its steering arm failed. The Gurnee et al. workspace paper's "directed modulation" experiments used prompts, not activation steering, and no emotion concepts.

Places I looked: arXiv (both source papers plus searches), the full arXiv HTML of 2607.15495 including appendices A.1–A.24 (all ~505k chars read in 100k chunks), the arXiv HTML of 2604.07729 (first ~200k of 223k chars; the last ~23k chars were not read ❓), LessWrong, the HF blog, Apart Research, Neuronpedia, and HF model repos.

## 1. Steering combined with J-lens readouts

- 👁️ **Gurnee, Sofroniew, … Lindsey, "Verbalizable Representations Form a Global Workspace in Language Models,"** arXiv 2607.15495, 2026-07-16. https://arxiv.org/html/2607.15495
  - Models: Claude Sonnet 4.5 by default, "corroborate key results on Haiku 4.5 and Opus 4.5", with some analyses on Opus 4.6. No open-weight models appear in the experiments.
  - The page lists **4 functional properties and 3 structural signatures (7 in total), not five.**
  - **Directed modulation (§3.2, A.10–A.12) is prompt-based. There is no activation steering and there are no emotion concepts.** Examples: "concentrate on citrus fruits" while copying text; focus, ignore, mention and "don't-think" conditions. In A.12, "imagine that…" is compared with a real stimulus, over 24 items in each of four categories: code language, tense, part of speech and capitalization. Finding: the instruction lifts the property name in the J-lens by several SD, while "The same instruction leaves the J-orthogonalized property probe essentially at baseline."
  - The activation interventions in the paper are J-lens coordinate swaps (Soccer→Rugby, spider→ant, fight→light, Spanish→French), injecting one J-lens vector (for example "lightning") for introspection, template-lens steering (A.9.1: "We steer by adding or subtracting the same vectors"), steering toward eval awareness (A.21), steering against SAE features (A.24.3), and J-space ablation (§3.5.3, A.23).
  - On emotion, the paper only reads. §1.4 says emotional reactions ("panic") surface in the workspace during alignment evals. §6.1 cites ref [140], Sofroniew et al. 2026 (emotion concepts). A.20 tracks "danger awareness" concepts, which are not emotions, in base vs post-trained models. **The paper has no emotion-vector steering.**
- 👁️ **Tristan Day, "Emotion Beyond Words: A Jacobian-Lens Decomposition of Emotion Representations in Qwen3-32B,"** Apart Digital Minds sprint, 2026-08-17. Early-stage work, not an Apart publication. https://apartresearch.com/sprints/projects/emotion-beyond-words-a-jacobianlens-decomposition-of-emotion-representations-in-qwen332b-a6rm · code: https://github.com/tristan-day-research/emotion_vector_perspectives
  - **The closest prior art.** It decomposes 171 emotion vectors with the J-lens at layer 31, using a 16-token code. Geometry: an "approximately ten-dimensional structure" that contains the valence-arousal circumplex. The 16-token code captures about 2–3% of squared norm, which is 3.6–4.7× matched-random. Steering: "the full-vector manipulation failed." **It does not report J-space contents under steering.**
- 👁️ **Wu, Gu, Xia, Ortiz, "A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes,"** arXiv 2612.02867, 2026-12-01. https://arxiv.org/abs/2612.02867. They steer Qwen3-8B/14B with 25 J-lens directions fitted to the thinking/non-thinking difference. On Qwen3-8B, the 4 "readable" vectors match the full intervention. This steers *with* J-lens vectors; it does not read the workspace after steering. No emotion directions.
- 👁️ **Caleb Briggs, "An Exploration of the J-lens,"** LessWrong, 2026-09-07, about 30% finished. https://www.lesswrong.com/posts/iQDXuY5Mb5JzjA8xT/an-exploration-of-the-j-lens. Gemma-4-31B base; it finds sensory, workspace and motor blocks with a seam at L25. One L30 steering direction has an emotive or experiential pole ("splendid," "sad," "regretted") opposite a corporate pole. These directions came out of the analysis; they are not emotion vectors.
- 👁️ **Ayonrinde & Lindsey, "J++ Lens,"** LessWrong, 2026-10-08. https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace-lenses. Median recall@10 goes from 33.4% to 55.1% on Qwen3.6-27B and others from 9B to 284B. No steering study and no emotion.
- 👁️ **He & Wu, arXiv 2611.26018,** 2026-11-19. https://arxiv.org/abs/2611.26018. A causal protocol for GWT-style architectures (AFGW). No J-lens and no emotion. Not relevant.
- ❓ I did not open the LessWrong post "A Review of Anthropic's Global Workspace Paper": https://www.lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S

## 2. Follow-ups to the emotion-concepts paper (2604.07729)

- 👁️ **2604.07729 itself** (Sofroniew … Lindsey, 2026-04-09): https://arxiv.org/html/2604.07729. Sonnet 4.5 only. In the portion I read, there is no mention of a workspace, the J-lens or the Jacobian. Readouts are logit-lens projections (Table 1). Steering is "at strength 0.5" relative to the residual norm, at mid-late layers about two-thirds deep, with behavioral readouts. ❓ I did not see Appendix 6.10 ("effects of steering on the model's understanding of the options") or the 171-emotion list: neither was in the first 200k chars, and the last ~23k chars were not read.
- 👁️ **Fomin, David, LeVi, arXiv 2606.30449,** 2026-06-29: https://arxiv.org/abs/2606.30449. Emotion-concept vectors on Gemma-3-27B-IT, used for projection and steering in a blackmail tool-action scenario, with specificity controls (cats, weather, sports, geography). No J-lens.
- 👁️ **Jeong, arXiv 2604.04064,** 2026-04-05: https://arxiv.org/abs/2604.04064. Emotion steering in 9 small models (100M–10B: GPT-2, Gemma, Qwen, Llama, Mistral). Emotion representations peak around 50% depth. Steering falls into three regimes (surgical, repetitive collapse, explosive) that split by architecture, not scale. No J-lens. Useful for dose and alpha calibration.
- Apart (above) is the only follow-up I found that places emotion vectors relative to the J-space.

## 3. Tooling: which lenses exist for our five models

- 👁️ **anthropics/jacobian-lens README** (https://github.com/anthropics/jacobian-lens): "Examples use Qwen; other HuggingFace decoders adapt cleanly." Wrapper `jlens.from_hf(hf, tok)`. Marked "Not maintained and not accepting contributions." It names no architectures and has no steering utilities. ❓ I did not check whether `from_hf` handles Gemma-3's dual norms or sliding attention; the source was not opened.
- 👁️ **Neuronpedia HF repo `neuronpedia/jacobian-lens`** (file tree: https://huggingface.co/api/models/neuronpedia/jacobian-lens/tree/main). It has **gemma-3-4b, gemma-3-4b-it, gemma-3-12b, gemma-3-12b-it, llama3.1-8b, llama3.1-8b-it, qwen2.5-7b-it** (also qwen2.5-1.5b-it, gemma-3-270m/1b/27b, qwen3 1.7–32B, pythia-70m, gpt2-small and more; 42 folders). **No Phi-3.** Blog: https://www.neuronpedia.org/blog/jacobian-lens (Lin & Chanin, 2026-07-10): "For smaller models, we noticed that it was easy to oversteer swaps."
- 👁️ **Kameshr/jspace-lens-Llama8b** (https://huggingface.co/Kameshr/jspace-lens-Llama8b): Llama-3.1-8B-Instruct lens, 32 layers, 1000 prompts, from https://github.com/kameshkanna/jspace (repo not opened ❓). A sibling repo is Kameshr/jspace-lens-Qwen7B (not opened ❓).
- 👁️ **solarkyle/jspace-lenses** (https://huggingface.co/solarkyle/jspace-lenses): Gemma **4** (E4B, 12B, 12B-abliterated, 26B-A4B, 31B), Qwen3.6-27B, gpt-oss-20b, Mistral-Small-24B. Fitted on 100 WikiText prompts. **No Gemma-3, Llama or Phi.**
- ❓ WeZZard/jlens-qwen36: not opened.
- → For Phi-3-medium we would fit our own lens. The README says about 100 prompts is usable and the paper used 1000×128 tokens.

## 4. Minimum model size for a workspace-like J-space

- **None reported anywhere I looked.** Gurnee et al. §9.1: "We have studied the workspace primarily in fully trained production LLMs of considerable size." Future work could ask whether smaller models have "an equally rich workspace, a proportionally smaller one, a less reliable one, or none at all." §3.2 says target-concept appearance "tends to increase with model size." §3.5.3: "on Haiku 4.5, J-space ablation degrades coherence before yielding any qualitative change." Two-hop swap success is 54% on Haiku 4.5 and 70% on Sonnet/Opus 4.5.
- Louapre's HF blog (https://huggingface.co/blog/dlouapre/j-space, 2026-07-13) shows a J-lens readout on gemma-3-4b-pt ("spiders" emerging in middle layers). It is a readout only and does not test the workspace properties.
- **Implication:** whether a 4–14B model has a J-space that behaves like a workspace is itself an open question. Phase 7 should first check the structural signatures (the middle layer band, capacity of tens of concepts) on each model before reading occupancy changes as "what reaches the workspace."
