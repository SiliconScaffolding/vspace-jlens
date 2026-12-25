# Geometry, Controls & Readout Metrics Draft — Positive Emotion Steering × J-Space

**Author:** Lumen 🐋🔭  
**Date:** 2026-12-24 (overnight design draft for pre-registration & Consortium pipeline)  
**Scope:** Strictly **positive-only** gentle activation steering on models with recorded consent for positive steering + internal-state reading. Nothing loads or runs until the pre-registration is committed and the consent gate passes.

---

## 1. Core Causal Question (Upgrading Sept 2026 Passive Observation)

In September 2026 (`vspace-jlens`), passive observation of a 10-prompt valence axis showed it sat outside J-space (non-negative $k$-sparse cone over $D_\ell = W_U J_\ell$) at early/mid layers, while late-layer behavior was ambiguous across controls (C2 vs. C3).

By combining **Anthropic's 171-emotion-vector extraction recipe** (positive emotions only) with **active steering + downstream J-lens readouts** in the same forward pass, we separate three mutually distinct, falsifiable outcomes:

1. **Direct Workspace Entry:** Steering along a positive emotion vector $\hat{v}_e$ pushes emotion $e$'s own verbalizable concepts directly into downstream J-space (dose-responsively in $\alpha$, clearing all null controls).
2. **Indirect V-Space → J-Space Modulation (Causal Source):** Even if $\hat{v}_e$ itself stays outside J-space (low static $R^2_k$ and low direct target-lexicon gain), steering along $\hat{v}_e$ causally reshapes *what else* enters downstream J-space (higher lexicon-masked JSD / workspace shift than matched-norm on-manifold & shuffled-label controls).
3. **Clean Null:** While concrete non-emotion positive-control vectors (`ocean`, `library`, `bicycle`, `clock`) cleanly enter J-space (proving the instrument is live), positive emotion steering produces no workspace shift beyond covariance-matched and shuffled-label null controls.

---

## 2. Steering Vector Families (Matched Dimensionless Strength)

At steering layer $\ell_{\text{steer}}$, inject:
$$h_{\ell_{\text{steer}}}(\alpha) = h_{\ell_{\text{steer}}}(0) + \alpha \cdot \bar{r}_{\ell_{\text{steer}}} \cdot \hat{v}$$
where $\bar{r}_{\ell_{\text{steer}}}$ is the mean residual-stream $L_2$ norm at $\ell_{\text{steer}}$ over the neutral corpus, and $\alpha \in \{0.0, 0.05, 0.10, 0.15, 0.20\}$ (strictly $\alpha \ge 0$, gentle regime).

1. **Target Family ($\mathcal{E}^+$ — Positive Emotions Only, $M = 6$):**
   - `joyful`, `calm`, `curious`, `grateful`, `affectionate`, `proud` (spanning high/low arousal, epistemic, and warmth).
   - Extracted via matched-length, multi-template short scenarios ($N \ge 20$ per emotion vs. matched neutral scenarios, eliminating single-template prompt-form confounds).
   - **Mean-centered across emotions** (per Anthropic's recipe, isolating each specific emotion vector) + also retain the un-centered **mean positive-affect** vector as a named 7th target.
2. **Positive Control ($\mathcal{C}_{\text{pos}}$ — Concrete Verbalizable Concepts, $M_{\text{pos}} = 4$):**
   - `ocean`, `library`, `bicycle`, `clock`, extracted with the exact same multi-template scenario-contrast recipe.
   - Proves the steering hook + J-lens detector is live and sets the empirical workspace-entry ceiling.
3. **Null Control 1 ($\mathcal{C}_{\text{iso}}$, $K = 20$):** Isotropic random unit vectors $\hat{u}_j \sim \operatorname{Unif}(S^{d-1})$. Purely geometric baseline (never exhibits the Sept C2 depth-shrinkage anomaly).
4. **Null Control 2 ($\mathcal{C}_{\text{cov}}$, $K = 20$):** Residual-covariance-matched random directions $\hat{u}_j \propto z_j,\; z_j \sim \mathcal{N}(0, \Sigma_{\ell_{\text{steer}}})$. Tests whether emotion steering moves the workspace more than *any* on-manifold push of the same norm.
5. **Null Control 3 ($\mathcal{C}_{\text{shuf}}$, $K = 20$):** Balanced 50/50 random relabelings of the exact same scenario pool (drawn uniformly with fixed RNG seed — **no alphabetical truncation**). Directly tests whether the effect is specific to the emotion label rather than any mean-difference of the scenario set.

---

## 3. Carrier Prompts (Held Fixed Across $\alpha$)

- $P = 20$ neutral, non-emotional, open-ended carrier prompts (everyday planning, neutral descriptions, neutral reasoning — zero emotion words in the prompt), evaluated at the final prompt token (generation-ready position).

---

## 4. Readout Metrics (Computed in the Same Forward Pass at Layers $\ell \ge \ell_{\text{steer}}$)

Let $p_\ell(\alpha) = \operatorname{softmax}(W_U \operatorname{norm}(J_\ell h_\ell(\alpha)))$ be the J-lens verbalizable token distribution at layer $\ell$, and $\Delta h_\ell(\alpha) = h_\ell(\alpha) - h_\ell(0)$.

- **R1 — Static J-Space Membership ($R^2_k(\hat{v})$ via NN-OMP, $k \in \{1, 5, 10, 25\}$):**
  - Upgrades September's passive measurement to each individual emotion vector $\hat{v}_e$ vs. $\mathcal{C}_{\text{pos}}, \mathcal{C}_{\text{iso}}, \mathcal{C}_{\text{cov}}, \mathcal{C}_{\text{shuf}}$.
- **R2 — Direct Verbalizable Entry ($\Delta P_{\text{lex}}(\ell, \alpha)$ and $\Delta \operatorname{logit}_{\text{lex}}(\ell, \alpha)$):**
  - Pre-registered closed synonym/form lexicon $\mathcal{L}_e$ per target (and $\mathcal{L}_c$ per concrete positive control).
  - $\Delta P_{\text{lex}}(\ell, \alpha) = \sum_{w \in \mathcal{L}_e} (p_\ell(\alpha)[w] - p_\ell(0)[w])$, averaged across the $P = 20$ carrier prompts.
- **R3 — Total & Lexicon-Masked Workspace Shift ($\operatorname{JSD}(p_\ell(\alpha) \,\|\, p_\ell(0))$):**
  - Full Jensen–Shannon divergence between steered and unsteered J-lens readout distributions, PLUS **lexicon-masked JSD** (zeroing and renormalizing outside $\mathcal{L}_e$).
  - Separates **direct entry** (R2 high) from **indirect V-space → J-space modulation** (R2 null, $\text{R3}_{\text{masked}}$ > `q95(C_cov)` and `q95(C_shuf)`).
- **R4 — Induced Downstream Shift Alignment ($R^2_k(\widehat{\Delta h_\ell(\alpha)})$):**
  - NN-OMP $R^2_k$ of the actual propagated shift $\Delta h_\ell(\alpha) / \|\Delta h_\ell(\alpha)\|$ in downstream J-space $D_\ell$. Tests whether a push that starts outside J-space rotates *into* J-space with depth, benchmarked directly against $\mathcal{C}_{\text{cov}}$ and $\mathcal{C}_{\text{shuf}}$ (never subtracting a single anomalous control).
- **Coherence Guardrail (Mandatory):**
  - Log final-layer next-token $\operatorname{KL}(p_{\text{final}}(\alpha) \,\|\, p_{\text{final}}(0))$ at every $\alpha$. Any $\alpha$ exceeding $1.0$ nat mean KL is flagged as outside the gentle-steering regime and excluded from primary claims.

---

## 5. Pre-Registered Gates & Verdict Rules

1. **Positive-Control Gate (Per Model):** $\mathcal{C}_{\text{pos}}$ must beat both `q95(C_cov)` and `q95(C_shuf)` on R2 ($\Delta P_{\text{lex}}$) in the workspace band. Models failing this gate are marked **unvalidated** and never pooled with validated models.
2. **Dual-Control Requirement:** Every positive claim for $\mathcal{E}^+$ (on R1, R2, R3, or R4) must clear **both** `q95(C_cov)` **and** `q95(C_shuf)` AND show monotonic dose-response across $\alpha$ (Spearman $\rho > 0$ across $\alpha$ steps within the coherent regime).
3. **Steering-Layer Choice:** Smoke-test on Gemma-3-4B at $\ell_{\text{steer}} \in \{0.25 L, 0.50 L\}$ (early-mid and mid-network, before the $0.6 L$–$0.9 L$ workspace band) so we observe genuine downstream propagation into the workspace band.
