# 01 — Paper Study: *KIPPS: Knowledge Infusion in Privacy Preserving Synthetic Data Generation*

**Paper:** A. Kotal and A. Joshi, "KIPPS: Knowledge infusion in Privacy Preserving Synthetic Data Generation," arXiv:2409.17315 [cs.LG], Sept. 2024 (UMBC / UTEP).

---

## 1. Problem statement in my own words

Machine-learning models in **healthcare** and **cyber-security** need large, diverse training sets, but the data in these domains are *siloed* and legally protected (GDPR, HIPAA, organisational policy). Releasing **synthetic data** produced by a generative model is an attractive alternative to sharing raw records or running federated learning. When this is combined with **differential privacy (DP)**, the release has a provable privacy guarantee.

The paper argues that existing (DP) generative models for tabular data fail in these domains for three reasons:

| # | Challenge | Example used by the authors | Consequence |
|---|-----------|-----------------------------|-------------|
| C1 | **Limited diversity** of discrete values in small training sets | only a handful of private IP addresses are observed | the generator can only re-emit the observed (sensitive) values, so there is **re-identification risk** even under DP training |
| C2 | **Very high cardinality** of discrete attributes | ports 0–65535 (2¹⁶ values) | one-hot input dimension explodes and the model becomes intractable |
| C3 | **Domain constraints** that the data alone do not reveal | DNS ⇒ UDP/53, home → gateway direction only | unrealistic rows that are easy to detect and that mislead downstream IDS classifiers |

## 2. Proposed method (KIPPS)

KIPPS adds a domain **Knowledge Graph (KG)** to a CTGAN-style conditional WGAN-GP that has a DP critic. Training has three phases (Fig. 1 of the paper):

### Phase 1 — Adding domain context to the training data
1. **Replace attributes with domain properties.** Sensitive or sparse values, such as an IP, are replaced by a KG property such as its role, organisation or geo-location. At generation time, *new* values that share the property are produced.
2. **Group attribute values by property.** For example, any port in 49152–65535 becomes `DYNAMIC`. This reduces the cardinality from 2¹⁶ to a handful of classes.
3. **Conditional rules.** For each row, the KG reasoner evaluates which domain rules are *triggered*. Each rule is added as a binary flag column r₁…r_k.

### Phase 2 — Conditional training with a domain-rule-enforced loss
* The row encoding follows CTGAN: mode-specific normalisation (α, β) for continuous columns, one-hot vectors for discrete columns, feature masks and rule flags:
  `row = α ⊕ β ⊕ … ⊕ d ⊕ … ⊕ f ⊕ … ⊕ r` (Eq. 1).
* A CTGAN **conditional vector** selects one discrete value (including a rule flag). This handles class imbalance.
* The critic is trained with WGAN-GP (Eq. 2). The generator loss (Eq. 3) is augmented with a **cross-entropy towards the values implied by the KG rule** selected in the condition:

  `L_G = −E[D(x̃)] + H(KG(cond))`  (Eq. 4)

### Phase 3 — Differentially private discriminator
Only the critic touches real data. It is trained with **DP-SGD** (Abadi et al., 2016): per-example gradient clipping to norm C, Gaussian noise 𝒩(0, σ²C²), and a moments accountant. By the post-processing property of DP, the generator is then also DP (the argument of Fang et al., 2022).

## 3. Experimental protocol of the paper

* **Datasets:** Adult Income, Opioid Prescription (private UMB data), CDC Diabetes Health Indicators, a lab IoT Network Traffic capture (private), and UNSW-NB15.
* **Baselines:** DP-CTGAN, DP-WGAN, PATE-GAN, TVAE.
* **Metrics:**
  * *fidelity* – pMSE (Snoke et al.), mean χ² / KS p-values (Bowen & Snoke), CI overlap and standardised coefficient difference (Woo/Karr et al.);
  * *utility* – train-on-synthetic / test-on-real accuracy of RF, KNN, DT, SVM and MLP;
  * *privacy* – membership-inference and attribute-inference attack accuracy.
* **Headline results:** average TSTR accuracy close to real data (for example RF 0.78 vs. 0.83 real), MIA accuracy 0.47, AIA accuracy 0.40 (0.17 on network data), and a pMSE of 0.24.

## 4. Critical analysis (strengths and weaknesses)

### Strengths
1. **Well-motivated idea.** Domain knowledge is cheap and public in regulated domains (IANA port registry, WHO BMI classes, coding manuals). Using it as a *prior* is natural for small and sensitive data.
2. **Generalisation as a privacy tool.** Replacing IPs with properties attacks challenge C1 directly. It is the only component that reduces *identifier reuse*, which DP-SGD alone does not prevent when the vocabulary is copied from the data.
3. **Simple integration.** The method plugs into CTGAN/DP-CTGAN with minimal architectural change.
4. **Broad evaluation.** The paper covers three metric families and five datasets across three domains.

### Weaknesses / open questions (these motivate my extension)
| # | Observation | Why it matters |
|---|-------------|----------------|
| W1 | **The privacy budget ε is never reported.** Neither σ, C, the batch size nor the number of epochs is given. | DP claims cannot be compared or reproduced. |
| W2 | **Pre-processing touches the private data outside DP.** The CTGAN mode-specific normalisation fits a Bayesian GMM on the raw columns, and the category vocabularies are read from the data. | The released generator leaks GMM means/variances and the exact set of observed values, so the "post-processing" argument does not cover the whole pipeline. Audits of DP synthesisers find this kind of violation repeatedly (Annamalai et al., USENIX Security 2024). |
| W3 | **Training-by-sampling breaks the DP-SGD sampling assumption.** CTGAN picks a condition from data-dependent (log-)frequencies and then a real row *matching* it. | The amplification-by-subsampling analysis in Abadi et al. assumes uniform/Poisson sampling. The data-dependent frequencies are also released without noise. |
| W4 | **The rule loss acts only when the condition vector selects a rule flag** (Eq. 4). | Most generated rows are conditioned on ordinary columns and receive no rule supervision, so constraint violations can persist. The paper **never measures constraint compliance**, even though C3 is its central motivation. |
| W5 | **Numeric constraints cannot be expressed.** H(·) is a cross-entropy over one-hot vectors, but rules such as *education → years-of-education = 13* or *DNS ⇒ packet ≤ 512 B* involve continuous columns encoded with GMM modes. | A large class of realistic rules is ignored. |
| W6 | **The evaluation is weak on privacy.** It uses black-box MIA/AIA accuracy only, with no AUC, DCR or density-based attack, and no exact-match or identifier-reuse statistics. | MIA "accuracy ≈ 0.47" is uninformative without a threshold/AUC analysis (Stadler et al., 2022; van Breugel et al., 2023). |
| W7 | **Reproducibility.** Two of the five datasets and the KGs are private. Table 1 does not indicate which dataset it refers to, and the result figures report no variance. | Results cannot be independently verified. |
| W8 | **Some reported numbers look odd**, e.g. CI overlap = 5.688 (the measure is bounded in [0, 1]) and identical pMSE across all methods (≈ 0.24–0.25, close to the worst value of 0.25). | This suggests the metrics may be un-normalised or saturated. |

## 5. Research questions for this project

* **RQ1 (Reproduction).** Does knowledge infusion as described in KIPPS improve utility and privacy over DP-CTGAN/DP-WGAN at the *same, explicitly reported* privacy budget?
* **RQ2 (Compliance).** How often does each generator violate the domain rules that motivated KIPPS? This is measured with a new **Constraint Violation Rate (CVR)**.
* **RQ3 (Novelty).** Can the weaknesses W2–W5 be removed? The proposal is (a) a knowledge-defined, data-independent encoding, (b) privacy-correct conditional sampling with an end-to-end RDP accountant, and (c) a neuro-symbolic semantic loss that applies to every generated row and to numeric rules, without losing utility.
* **RQ4 (Privacy evaluation).** Are the conclusions robust under stronger privacy attacks (DCR, DOMIAS-style density ratio, exact-match and identifier reuse)?

The answers are given in `05_Experiments_and_Results.md`.
