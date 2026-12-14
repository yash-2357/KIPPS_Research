# 03 — Methodology: Reproducing KIPPS and the Proposed Extension **KIPPS+**

> **KIPPS+: Privacy-sound, neuro-symbolic knowledge infusion for differentially private synthetic tabular data**

This chapter (i) formalises the KIPPS pipeline as I re-implemented it, (ii) identifies precisely where it leaks information or loses knowledge, and (iii) introduces four contributions that together form **KIPPS+**. It also states and proves an end-to-end privacy guarantee.

---

## 1. Notation

* D = {x₁,…,x_N} is the private table, with columns split into categorical 𝒞 and numeric 𝒩 columns.
* 𝒦 = (𝒯, 𝒮, 𝒢, ℛ) is the domain knowledge graph:
  * 𝒯 — triples (s, p, o), e.g. `(edu:Bachelors, hasYearsOfEducation, 13)`, `(port:53, rdf:type, portClass:DNS)`, `(role:camera, hasAddressRange, 192.168.1.16/28)`;
  * 𝒮 — public schema: the domain of every categorical column and the range and **knowledge-defined bins** of every numeric column (WHO BMI classes, IANA port ranges, census coding);
  * 𝒢 — generalisers g: raw value ↦ property (IP ↦ network role, port ↦ port class, country ↦ region) together with their inverse samplers g⁻¹: property ↦ random admissible value;
  * ℛ — Horn rules r: A₁ ∧ … ∧ A_n → C₁ ∧ … ∧ C_m, where every literal is `col ∈ S`, `col ∉ S` or `col ∈ [lo, hi]`. Rules are *derived by querying 𝒯*. For example, the 16 education rules come from `hasYearsOfEducation`.
* G_θ is the generator, D_φ the critic, c the conditional vector, and ε, δ the privacy parameters.

## 2. KIPPS as re-implemented (faithful reproduction)

| Phase | Operation | Implementation (`kipps/`) |
|---|---|---|
| 1.1/1.2 | x ↦ 𝒢(x): replace and group attributes | `KnowledgeGraph.enrich` |
| 1.3 | append flag r_k(x) = 𝟙[A_k(x)] for each flagged rule | `KnowledgeGraph.enrich` |
| 2.1 | CTGAN encoding (VGM modes fitted on D, vocabularies from D) and conditional vector with training-by-sampling | `Transformer(mode='vgm')`, `CondSampler.sample/rows_matching` |
| 2.2 | L_G = −E[D(G(z,c))] + CE_cond + **H(KG(c))**, where H is applied only to rows whose c selects a flag r_k = T | `Synthesizer._kipps_rule_loss` |
| 3 | DP-SGD on the critic (per-example clip C, noise σC) | `Synthesizer._critic_step_dp` (vectorised per-example gradients with `torch.func.vmap`) |

### 2.1 Where KIPPS leaks or loses knowledge

1. **Pre-processing leak (L1).** The VGM means and variances, the observed vocabularies and the min/max used for clipping are computed from D *without noise*, and they are embedded in the released generator.
2. **Sampling leak (L2).** CTGAN samples c from the exact (log-)frequencies of D and then a real row matching c. The batch is therefore not a uniform or Poisson sub-sample, so the amplification-by-subsampling bound used by the accountant does not formally apply. The frequencies are also released, without noise, at generation time.
3. **Knowledge loss (K1).** H(KG(c)) is active only for the fraction of rows whose condition selects a rule flag. For Adult that is ≈ 5/20 columns × P(flag = T), so about 2–4 % of generated rows.
4. **Knowledge loss (K2).** Numeric consequents (education → years = 13, DNS ⇒ packet ≤ 128 B, capital-gain > 0 ⇒ capital-loss = 0) cannot be written as a cross-entropy over VGM modes, so they are silently dropped.

## 3. KIPPS+ contributions

### Contribution 1 — Knowledge-defined, data-independent encoding (fixes L1 and K2)
Every encoder parameter is taken from the public schema 𝒮 instead of from D:

* categorical vocabularies = KG domains (this even allows values that are *unseen* in the training data);
* the *modes* of numeric column j are the public bins B_j = {[l₁,h₁],…,[l_K,h_K]}. A value is encoded as β = one-hot(bin) and α = 2(x − l_k)/(h_k − l_k) − 1, and decoded as x = l_k + (α + 1)(h_k − l_k)/2. Point bins (l = h, e.g. capital-gain = 0, MentHlth = 30) represent zero-inflation and heaping exactly.

**Lemma 1 (KG-aligned bins make numeric rules categorical).** If every numeric literal `col ∈ [lo, hi]` in ℛ is a union of bins of B_col, then for any decoded row, *literal holds ⇔ β_col ∈ {k : [l_k, h_k] ⊆ [lo, hi]}*.
*Proof.* Decoding maps bin k to a value inside [l_k, h_k], which is contained in [lo, hi] exactly when bin k is selected by the set above. ∎

Lemma 1 lets numeric rules (K2) be supervised through the mode indicators. The rule bounds are aligned with the bins *by design* because both come from the same KG.

### Contribution 2 — Privacy-correct conditional training (fixes L2)
* **Critic step (per-record conditioning).** Each record is included independently with probability q = B/N (Poisson sampling). For each sampled record i, a column j_i is chosen *uniformly at random* (independently of the data), and the condition c_i is the one-hot of record i's own category in column j_i. The per-example critic loss
  ℓ_i(φ) = D_φ(G(z_i, c_i), c_i) − D_φ(x_i, c_i) + λ(‖∇_x̂ D_φ(x̂_i, c_i)‖ − 1)²
  depends on record i alone, so per-example clipping bounds its influence.
* **Generator step and generation.** Conditions are drawn from **noisy marginals** ñ_j = n_j + 𝒩(0, z²·|𝒞|) released once with the Gaussian mechanism (the L2 sensitivity of all |𝒞| histograms together is √|𝒞|). Log-frequency re-weighting (for imbalance) and sampling are post-processing.

### Contribution 3 — Neuro-symbolic semantic rule loss on every generated row (fixes K1, uses Lemma 1 for K2)
Given (z, c), the generator defines independent categorical distributions p_s over every one-hot span s. For a literal ℓ on span s with admissible set S_ℓ, P(ℓ) = Σ_{v∈S_ℓ} p_s(v). For rule r: A → C,

  P_viol(r) = Π_{ℓ∈A} P(ℓ) · (1 − Π_{ℓ∈C} P(ℓ)),   L_SL = E_{z,c} Σ_{r∈ℛ'} −log(1 − P_viol(r)),

where ℛ' contains all KG rules plus, for every flagged rule, the rule `flag_r = T → A ∧ C`.

**Proposition 1.** When the literals of r refer to pairwise distinct columns (true for every rule in our KGs), P_viol(r) is the *exact* probability that a sample drawn from the generator's categorical outputs violates r. L_SL is therefore the semantic loss of Xu et al. (2018) for r, not a fuzzy approximation.
*Proof.* Spans are sampled independently given the logits, so P(∧ℓ) = Π P(ℓ). ∎

The final generator objective is

  **L_G = −E[D(G(z,c),c)] + CE_cond + λ_r·H(KG(c)) + λ_s·L_SL**,  with λ_r = λ_s = 1.

### Contribution 4 — DP-marginal anchoring (fixes the "vacuous satisfaction" failure of Contribution 3)
**Observed failure.** The first version of KIPPS+ (Contributions 1–3 only, reported as the ablation *KIPPS+ −MA*) reduced Adult's CVR from 0.87 to 0.055, but it did so partly by **collapsing**. 94.7 % of generated people had an advanced degree (real data: 8.3 %), and capital-loss > 0 disappeared completely. A semantic loss Σ_r −log(1 − P(A)(1 − P(C))) can be minimised in two ways: by making C true (desired), or by making A false or concentrating mass on a few easy modes (undesired, i.e. *vacuously* satisfying the rules). The DP-noised critic is too weak to resist this pull. To my knowledge this failure mode has not been discussed for semantic losses in generative models.

**Fix.** The released noisy marginals ñ are extended from the categorical columns to *every* one-hot span (categorical columns **and KG bins**), still as **one** Gaussian-mechanism release (sensitivity √(#spans)). The generator is then anchored to them:

  L_MA = Σ_s KL( π̃_s ‖ p̄_s ),  p̄_s = (1/B) Σ_b softmax(G(z_b, c_b))_s,  c_b ~ Freq(ñ),

so rule satisfaction can no longer be "bought" by shifting the marginals. Because π̃ is already DP, L_MA is post-processing and costs **no additional privacy budget**. The generator objective becomes

  **L_G = −E[D] + CE_cond + λ_r·H(KG(c)) + λ_s·L_SL + λ_a·L_MA**, with λ_a = 1.

### Contribution 5 — KG validator at generation time (optional, KIPPS+ +KGV)
Rows violating any rule in ℛ are rejected and re-sampled (at most 10 rounds). Because the validator uses only the public KG and the already-trained generator, it is post-processing and costs **no** privacy budget. The released distribution is the generator's distribution conditioned on compliance. I report the model **with and without** the validator so that the effect of the learned knowledge (Contributions 1–3) is not hidden by filtering.

### Contribution 6 — Extended evaluation protocol
In addition to the KIPPS metrics I report:
* the **Constraint Violation Rate (CVR)**, i.e. the fraction of synthetic rows that violate ≥ 1 KG rule (per-rule rates are also stored);
* ROC-AUC and macro-F1 for utility, because accuracy hides majority-class collapse;
* membership-inference **AUC** for a DCR attack (GAN-Leaks style) and a DOMIAS-style k-NN density-ratio attack;
* the **exact-match rate** (synthetic rows identical to a training row) and **identifier reuse** (fraction of synthetic IPs that occur in the training data);
* a pairwise association difference (Cramér's V);
* the ε actually spent, as reported by the accountant, plus σ and the training time.

## 4. Algorithm

```
Algorithm 1  KIPPS+ training
Input: private table D (N rows), knowledge graph K, privacy (eps, delta), steps T, batch B
 1: X  <- Encode_S( Enrich_K(D) )                       # Contribution 1: public encoder, KG context
 2: n~ <- marginals of all one-hot spans(X) + N(0, z^2 #spans I)   # Contribution 2/4: ONE DP release
 3: sigma <- Calibrate(eps, delta, q=B/N, T, RDP_gauss(z))  # RDP accountant (Mironov et al. 2019)
 4: compile rules R' into literal masks M                # Lemma 1 / Proposition 1
 5: for t = 1..T do
 6:    I <- Poisson(D, q)                               # critic step
 7:    for i in I: j_i ~ U(C);  c_i <- onehot(x_i[j_i]); f_i <- G(z_i, c_i)
 8:    g_i <- grad_phi l_i(phi);  g_i <- g_i / max(1, ||g_i|| / Cclip)
 9:    phi <- Adam(phi, (sum_i g_i + N(0, sigma^2 Cclip^2 I)) / B)
10:    c ~ LogFreq(n~);  x~ <- G(z, c)                   # generator step (post-processing)
11:    L_G = -D(x~, c) + CE_cond + H(KG(c)) + L_SL(x~; M) + KL(n~ || batch-marginals(G(z', c'~Freq(n~))))
12:    theta <- Adam(theta, grad L_G)
13: return G
Generation: c ~ Freq(n~); x <- Decode_S(G(z,c)); x <- Restore_K(x)  [+ KG validator]
```

## 5. Privacy analysis

**Theorem 1 (end-to-end DP of KIPPS+).** Treat N (and hence q) and the knowledge graph 𝒦 as public. Under add/remove-one-record adjacency, Algorithm 1 followed by generation (with or without the KG validator) satisfies (ε, δ)-DP with

  ε = min_α [ T·RDP_SGM(q, σ, α) + α/(2z²) + log((α−1)/α) − (log δ + log α)/(α − 1) ],

where RDP_SGM is the RDP of the Poisson-subsampled Gaussian mechanism (Mironov et al., 2019).

*Proof sketch.*
1. *Encoding.* Enrich_𝒦 and Encode_𝒮 are fixed, record-wise functions that depend only on public 𝒦 and 𝒮, so no privacy is consumed.
2. *Marginals.* Adding or removing one record changes each of the S one-hot-span histograms (categorical columns and KG bins) by 1 in exactly one cell, so the L2 sensitivity is √S. Gaussian noise with standard deviation z√S gives RDP α/(2z²).
3. *Critic updates.* At step t the sampled set is Poisson(q). Each per-example term ℓ_i depends on the current parameters (a function of past outputs), on record i, and on data-independent randomness (j_i, z_i, ε_i). Clipping bounds every summand by C. Adding 𝒩(0, σ²C²I) and normalising by the *fixed* B is a sampled Gaussian mechanism with noise multiplier σ. Adaptive composition over T steps gives T·RDP_SGM.
4. *Generator updates (including the semantic and anchoring losses), sampling, decoding and the KG validator* use only the critic parameters, ñ, and public 𝒦, so they are post-processing.
5. RDP composes additively. The conversion to (ε, δ) uses Balle et al. (2020) / Canonne et al. (2020). ∎

**Remark (KIPPS / DP-CTGAN).** For these models the same accountant gives only a *nominal* ε: the VGM parameters, vocabularies, clipping ranges and exact frequencies (L1, L2) are outside the analysis. This is not a criticism of the idea of knowledge infusion; it is an implementation-level gap that KIPPS+ closes at no utility cost.

## 6. Design choices and hyper-parameters

| Item | Value | Reason |
|---|---|---|
| Generator | 2 residual blocks (256, 256), BatchNorm, Gumbel-softmax τ = 0.2 | CTGAN default |
| Critic | MLP (128, 128), LeakyReLU, **no** dropout/BN | per-example gradients are required by DP-SGD; a smaller critic means less noise per parameter (tuned, see §7) |
| Optimiser | Adam, lr 2·10⁻⁴, β = (0.5, 0.9) | CTGAN default |
| Batch / steps | B = 1000, T = 1000 | best AUC under the same ε in a pilot study (§7) |
| DP | ε = 3, δ = 10⁻⁵, C = 1, σ calibrated (≈ 1.67) | δ < 1/N; ε = 3 is a common moderate budget |
| Marginal noise | z = 15 (costs ≈ 1 % of the RDP budget) | negligible utility loss |
| λ_r, λ_s | 1, 1 | no tuning (to avoid over-fitting the method to the benchmark) |

## 7. Pilot study (hyper-parameter selection, Adult, KIPPS+)

| Setting | σ | Mean TSTR AUC (RF) | CVR |
|---|---|---|---|
| non-private, B = 500, T = 1500 | 0 | 0.813 | 0.066 |
| ε = 3, B = 500, T = 1500, critic 256×256 | 1.16 | **0.505** (no signal) | 0.054 |
| ε = 3, B = 1000, T = 1000, critic 128×128 | 1.67 | **0.769** | 0.055 |
| ε = 3, B = 2000, T = 600, critic 128×128 | 2.43 | 0.755 | 0.056 |
| ε = 3, B = 2000, T = 600, lr = 10⁻³ | 2.43 | 0.753 | 0.048 |

*Observation.* With a small batch the DP noise norm (∝ σC√d / B) exceeds the clipped signal. Larger batches and a smaller critic recover most of the utility at the same ε. **All methods in the main experiments use the selected setting**, so the comparison is fair.
