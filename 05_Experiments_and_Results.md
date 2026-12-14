# 05 — Experiments, Results and Discussion

All numbers below come from `code/results/tables.md` (auto-generated) and `code/results/all_runs.csv`. Every private model is trained at **(ε = 3, δ = 10⁻⁵)** with identical architecture and hyper-parameters. Results are reported as mean ± std over 2 seeds unless stated otherwise. ↑ means higher is better, ↓ means lower is better. The "REAL" row trains on the real training set and is the upper bound for utility. It is also the *worst* case for privacy.

---

## 5.1 Headline results

| Dataset | Metric | DP-WGAN | DP-CTGAN | KIPPS (repr.) | **KIPPS+** | **KIPPS+ +KGV** |
|---|---|---|---|---|---|---|
| Adult | Constraint violation rate ↓ | 0.908 | 0.871 | 0.866 | **0.231** | **0.000** |
| | pMSE ↓ | 0.231 | 0.217 | 0.209 | **0.132** | 0.143 |
| | Mean TSTR accuracy ↑ | 0.723 | 0.733 | **0.783** | 0.763 | 0.763 |
| | Mean TSTR AUC ↑ | 0.666 | **0.773** | 0.751 | 0.736 | 0.730 |
| CDC Diabetes | pMSE ↓ | 0.191 | 0.132 | 0.127 | **0.099** | **0.099** |
| | TVD ↓ | 0.141 | 0.090 | 0.091 | **0.019** | **0.019** |
| | Mean TSTR AUC ↑ | 0.517 | **0.706** | 0.642 | 0.686 | 0.686 |
| IoT Network | Constraint violation rate ↓ | 0.994 | 0.987 | 0.257 | **0.121** | **0.000** |
| | Mean TSTR accuracy (14 classes) ↑ | 0.328 | 0.496 | 0.808 | 0.826 | **0.877** |
| | Mean macro-F1 ↑ | 0.131 | 0.303 | 0.646 | 0.649 | **0.749** |
| All | MIA-DCR AUC (0.5 = random) | 0.497–0.511 | 0.495–0.509 | 0.497–0.504 | 0.499–0.510 | 0.496–0.510 |
| All | ε covered end-to-end by the accountant | ✘ (nominal) | ✘ (nominal) | ✘ (nominal) | **✔** | **✔** |

![Domain-constraint violation rate](code/results/figures/fig_cvr.png)

**Summary.**
1. **Reproduction (RQ1).** Knowledge infusion as described in KIPPS clearly helps. On the network data, KIPPS improves mean TSTR accuracy from 0.496 (DP-CTGAN) to 0.808 and cuts constraint violations from 98.7 % to 25.7 %. On Adult it gives the best TSTR accuracy (0.783). This *confirms the main claim of the paper* under a controlled comparison.
2. **Compliance (RQ2).** Without KIPPS+, constraint violations are pervasive: **87–99 % of rows** from DP-WGAN, DP-CTGAN, and even KIPPS on Adult break at least one rule. The paper never measured this quantity.
3. **Novelty (RQ3).** KIPPS+ reduces violations by **73 %** (Adult) and **53 %** (IoT) relative to KIPPS, and to **zero** with the free KG validator. It also gives the best fidelity on all three datasets and the only *end-to-end* DP guarantee. Utility stays within about 2 accuracy points of KIPPS on Adult and is higher on IoT.
4. **Privacy evaluation (RQ4).** At ε = 3 none of the black-box attacks can separate the DP methods (AUC ≈ 0.50 for all, versus 0.57 when releasing the real data). The privacy differences claimed in the KIPPS paper (MIA accuracy 0.47 vs 0.53) are therefore **not distinguishable from noise** under our stronger protocol.

---

## 5.2 Utility (train on synthetic, test on real)

![TSTR accuracy per classifier](code/results/figures/fig_utility_accuracy.png)

| Dataset | REAL | DP-WGAN | DP-CTGAN | KIPPS | KIPPS+ | KIPPS+ +KGV |
|---|---|---|---|---|---|---|
| Adult – mean acc | 0.840 | 0.723 ± 0.019 | 0.733 ± 0.010 | **0.783 ± 0.013** | 0.763 ± 0.010 | 0.763 ± 0.020 |
| Adult – mean macro-F1 | 0.768 | 0.535 ± 0.067 | **0.680 ± 0.002** | 0.623 ± 0.092 | 0.625 ± 0.066 | 0.608 ± 0.094 |
| CDC – mean acc | 0.844 | 0.796 ± 0.024 | 0.833 ± 0.021 | **0.846 ± 0.004** | 0.836 ± 0.002 | 0.836 ± 0.002 |
| CDC – mean AUC | 0.741 | 0.517 ± 0.120 | **0.706 ± 0.017** | 0.642 ± 0.052 | 0.686 ± 0.011 | 0.686 ± 0.011 |
| IoT – mean acc | 0.971 | 0.328 ± 0.075 | 0.496 ± 0.005 | 0.808 ± 0.009 | 0.826 ± 0.010 | **0.877 ± 0.010** |
| IoT – mean macro-F1 | 0.940 | 0.131 ± 0.013 | 0.303 ± 0.006 | 0.646 ± 0.012 | 0.649 ± 0.032 | **0.749 ± 0.031** |

**Observations.**
* *Accuracy alone is misleading.* On CDC (14 % positives) and Adult (24 % positives), a classifier that always predicts the majority class already scores 0.86 / 0.76. KIPPS reaches the highest CDC accuracy (0.846), but its AUC (0.642) is lower than that of DP-CTGAN and KIPPS+, which means part of its accuracy comes from predicting the majority class. This is why I add AUC and macro-F1 to the paper's accuracy-only protocol (weakness W6).
* *The network domain benefits most from knowledge.* Without the KG, the 13,516 source ports and 46 IPs (challenges C1/C2) make DP-CTGAN collapse (macro-F1 0.30). Generalisation into roles and port classes is the single biggest factor. With the validator, KIPPS+ reaches macro-F1 0.749, i.e. **80 % of the real-data F1** under ε = 3.
* *Adult utility cost.* KIPPS+ is 2.0 accuracy points and 1.5 AUC points below KIPPS (the AUC gap is within one standard deviation). This is the price of making the encoding data-independent, a trade-off that the ablation below quantifies.

## 5.3 Fidelity

| Dataset | Method | pMSE ↓ | TVD ↓ | KS stat ↓ | KS p ↑ | Assoc. diff ↓ |
|---|---|---|---|---|---|---|
| Adult | DP-CTGAN | 0.217 | 0.114 | 0.380 | 0.000 | 0.087 |
| | KIPPS | 0.209 | 0.121 | 0.233 | 0.001 | **0.059** |
| | **KIPPS+** | **0.132** | **0.053** | **0.062** | **0.202** | 0.064 |
| CDC | DP-CTGAN | 0.132 | 0.090 | 0.223 | 0.000 | 0.068 |
| | KIPPS | 0.127 | 0.091 | 0.212 | 0.000 | **0.058** |
| | **KIPPS+** | **0.099** | **0.019** | **0.053** | **0.017** | 0.064 |
| IoT | DP-CTGAN | 0.248 | 0.266 | 0.308 | 0.000 | 0.346 |
| | KIPPS | 0.242 | **0.081** | 0.236 | 0.011 | 0.134 |
| | **KIPPS+** | **0.186** | 0.113 | **0.116** | **0.085** | **0.106** |

* KIPPS+ has the **best pMSE on every dataset** (−37 % on Adult, −22 % on CDC, −23 % on IoT compared with KIPPS) and reduces the marginal error on numeric columns (KS statistic) by a factor of 2–4.
* The improvement comes from two contributions together. *Knowledge-defined bins* represent zero-inflated and heaped values exactly: capital-gain = 0 for 92 % of people, 40 working hours per week, 0 or 30 bad-health days. A Gaussian mixture smears these point masses. *DP-marginal anchoring* then keeps every bin frequency close to its (noisy) true value.
* Our baseline pMSE values (0.21–0.25) are in the same range as those reported in the KIPPS paper (0.24–0.25). This confirms that the protocols are comparable. KIPPS+ is the only method well below that range.
* *Regression-based metrics* (CI overlap, standardised coefficient difference; see `tables.md`) are poor for **every** DP method (CI overlap ≤ 0.24). At ε = 3, none of the GANs preserves logistic-regression coefficients well enough for inference. The paper's CI-overlap value of 5.688 is outside the valid range [0, 1] (weakness W8). We therefore do not use this metric to rank methods.

## 5.4 Knowledge compliance (new metric)

| Dataset | REAL | DP-WGAN | DP-CTGAN | KIPPS | KIPPS+ | KIPPS+ +KGV |
|---|---|---|---|---|---|---|
| Adult | 0.000 | 0.908 | 0.871 | 0.866 | **0.231** | **0.000** |
| CDC | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| IoT | 0.000 | 0.994 | 0.987 | 0.257 | **0.121** | **0.000** |

* On **Adult**, the dominant violations for the baselines are the 16 *education ⇒ education-num* rules and *capital-gain > 0 ⇒ capital-loss = 0*. Both have **numeric** consequents, which the KIPPS rule loss cannot express (weakness W5). The KIPPS rule loss therefore leaves Adult compliance unchanged (0.871 → 0.866). KIPPS+ handles these rules through KG-aligned bins (Lemma 1) and the semantic loss.
* On **IoT**, KIPPS already helps a great deal (0.987 → 0.257), because most network rules are categorical and are reached through the rule flags. KIPPS+ halves the remaining violations again, because the semantic loss also supervises rows whose condition did not select a rule.
* On **CDC**, every method complies once values are clipped to the valid ranges. CDC contains range constraints only, so this dataset does not discriminate between methods. We report it for completeness.
* **The KG validator** removes all remaining violations at no privacy cost. On IoT it also *raises* utility (acc 0.826 → 0.877), because invalid rows such as UDP port scans act as label noise for the downstream IDS. On Adult the utility is unchanged.

## 5.5 Privacy

![Membership inference](code/results/figures/fig_mia.png)

| Dataset | Metric | REAL | DP-WGAN | DP-CTGAN | KIPPS | KIPPS+ | KIPPS+ +KGV |
|---|---|---|---|---|---|---|---|
| Adult | MIA-DCR AUC | 0.574 | 0.498 | 0.501 | 0.501 | 0.499 | 0.496 |
| | MIA-DOMIAS AUC | 0.509 | 0.499 | 0.497 | 0.499 | 0.490 | 0.488 |
| | AIA acc. (marital-status) ↓ | 0.878 | 0.463 | 0.523 | 0.550 | **0.481** | **0.462** |
| CDC | MIA-DCR AUC | 0.572 | 0.511 | 0.509 | 0.504 | 0.510 | 0.510 |
| | AIA acc. (HighBP) ↓ | 0.871 | 0.570 | 0.609 | 0.616 | **0.533** | **0.533** |
| | Exact-match rate | 1.000 | 0.004 | 0.009 | 0.016 | 0.039 | 0.039 |
| IoT | MIA-DCR AUC | 0.558 | 0.497 | 0.495 | 0.497 | 0.500 | 0.496 |
| | AIA acc. (source IP) ↓ | 0.975 | 0.281 | 0.280 | **0.183** | 0.196 | 0.195 |
| | Identifier reuse ↓ | 1.000 | 1.000 | 1.000 | **0.220** | 0.234 | 0.258 |

**Interpretation.**
* **Membership inference is at chance level for every DP model.** The DCR attack separates members from non-members when the real data are released (AUC 0.57), but against every DP model the AUC is 0.495–0.511, and the member and non-member attribute-inference accuracies are equal. This is what DP at ε = 3 predicts. It also agrees with Annamalai et al. (2024): black-box attacks are too weak to *rank* DP synthesisers. The paper's claim that KIPPS is more private than DP-CTGAN (MIA 0.47 vs 0.53) is not supported once the threshold-free AUC is used.
* **Attribute inference** measures how well synthetic data teach the *population* relation between quasi-identifiers and a sensitive attribute. KIPPS+ gives the lowest AIA among the high-utility methods on Adult and CDC. Because member and non-member accuracies are equal, this is distributional learning, not individual leakage.
* **Identifier reuse (challenge C1).** Every model without the KG copies the training IPs (reuse = 100 %). Generalisation in KIPPS/KIPPS+ reduces this to 22–26 %. The remaining reuse is *expected* rather than leaked: each device role is a /28 pool of only 14 addresses, so a newly sampled address falls on an observed one by chance. This shows that KIPPS's phase 1 is the only component that addresses identifier-level privacy, which DP-SGD alone does not fix.
* **Exact matches on CDC** (3.9 % for KIPPS+) are *below the natural rate*. Of the real CDC *test* records, which the models never saw, **5.0 %** are identical to some training record, because the table has 22 mostly binary columns. These matches are therefore collisions, not memorisation. On Adult and IoT, all synthetic exact-match rates are 0.

## 5.6 Ablation study (seed 0, ε = 3)

| Variant | Adult CVR ↓ | Adult AUC ↑ | Adult pMSE ↓ | IoT CVR ↓ | IoT acc ↑ | IoT F1 ↑ | CDC AUC ↑ | CDC TVD ↓ |
|---|---|---|---|---|---|---|---|---|
| KIPPS (baseline) | 0.889 | 0.779 | 0.223 | 0.278 | 0.802 | 0.637 | 0.679 | 0.108 |
| **KIPPS+ (full)** | 0.248 | 0.766 | **0.122** | 0.115 | 0.819 | 0.626 | 0.678 | **0.018** |
| − marginal anchoring (−MA) | **0.054** | 0.620 | 0.246 | **0.017** | **0.865** | **0.704** | 0.586 | 0.112 |
| − semantic loss (−SL) | 0.599 | **0.783** | 0.156 | 0.383 | 0.719 | 0.519 | **0.683** | 0.020 |
| − KG encoding (−KGenc, VGM instead) | 0.763 | 0.784 | 0.217 | 0.139 | 0.832 | 0.650 | 0.606 | 0.030 |

**What each component does.**
* **Semantic loss → compliance.** Removing it raises violations on Adult from 0.248 to 0.599 and on IoT from 0.115 to 0.383. It also lowers IoT accuracy from 0.819 to 0.719. The semantic loss is the main driver of rule compliance.
* **KG-aligned encoding → numeric rules.** With the CTGAN GMM encoding (−KGenc), the semantic loss can no longer "see" numeric literals, so Adult CVR jumps back to 0.763 while IoT (mostly categorical rules) is hardly affected (0.139). This is exactly what Lemma 1 predicts. −KGenc also gives up the end-to-end DP guarantee.
* **Marginal anchoring → no vacuous satisfaction.** Without anchoring, the semantic loss achieves the *lowest* violation rates, but partly *by distorting the data*. 94.7 % of generated Adult rows had an advanced degree (real: 8.3 %) and capital-loss never occurred, so pMSE and TVD degrade sharply and Adult AUC falls to 0.620. On IoT, the same collapse happens to suit the 14-class task (higher accuracy) while fidelity is worst (TVD 0.318). Anchoring trades some compliance for faithful marginals. Together with the free validator this gives zero violations *and* the best fidelity. Identifying this failure mode and fixing it with a privacy-free DP-marginal anchor is, in my view, the most interesting finding of the project.

## 5.7 Effect of the privacy budget (Adult, seed 0)

![Privacy budget sweep](code/results/figures/fig_eps_sweep.png)

| ε | KIPPS AUC | KIPPS+ AUC | KIPPS CVR | KIPPS+ CVR | KIPPS pMSE | KIPPS+ pMSE |
|---|---|---|---|---|---|---|
| 1 | 0.778 | 0.713 | 0.873 | 0.206 | 0.201 | 0.150 |
| 3 | 0.779 | 0.766 | 0.889 | 0.248 | 0.223 | 0.122 |
| 10 | 0.768 | 0.741 | 0.932 | 0.221 | 0.235 | 0.136 |
| ∞ (non-private) | 0.819 | 0.791 | 0.793 | 0.270 | 0.221 | 0.098 |

* **Compliance is independent of ε.** KIPPS violates 79 % of rows *even without any privacy noise*. The violations are therefore caused by missing knowledge supervision, not by DP. KIPPS+ stays at 21–27 % for every budget, because knowledge is public and costs no privacy budget.
* Utility and fidelity improve with ε as expected. The non-monotonic step between ε = 3 and ε = 10 is within seed variance (single seed).
* KIPPS+ fidelity at ε = 1 (pMSE 0.150) is still better than KIPPS *without privacy* (0.221).

## 5.8 Cost

KIPPS+ needs one extra generator forward pass per step (for anchoring) and the semantic-loss computation. On CDC, where the run was not interrupted, training took 4,900 s versus 2,070 s for KIPPS, i.e. about 2.4× slower. *Note:* the wall-clock times of 35,700 s recorded for Adult/IoT KIPPS+ are **not** representative, because the laptop was asleep during those runs. A clean timing is expected to be similar to CDC. Generation with the validator needed fewer than 2 resampling rounds on average.

## 5.9 Threats to validity and limitations

1. **Few seeds and a moderate budget.** Two seeds for the main grid and one for the ablation and sweep, because DP-SGD with exact per-example gradients on a CPU takes 15–40 min per model. Differences smaller than about two standard deviations (e.g. Adult AUC KIPPS vs KIPPS+) should not be over-interpreted.
2. **Simulated network data.** The KIPPS lab capture is not public. Our IoT data follow the paper's description but are cleaner than real traffic, so absolute IoT numbers are optimistic for all methods. Relative comparisons remain valid because all methods see the same data and the same KG.
3. **Baselines.** PATE-GAN and TVAE from the paper and modern DP marginal methods (AIM, MST) were not included. Marginal-based methods are known to be strong on Adult (Tao et al., 2021) and should be added in future work.
4. **Knowledge engineering.** The rules were written by me from public sources. Results depend on how complete and correct the KG is (verified: 0–0.009 % violations on real data). An incorrect rule would be *enforced*, which is the main risk of knowledge infusion.
5. **The privacy attacks are black-box.** White-box or canary-based audits (Annamalai et al., 2024) would be needed to measure *tight* empirical ε. Our MIA results only show that no practical leakage is detectable.
6. **The utility gap on Adult** (−2 accuracy points versus KIPPS) is the honest cost of removing data-dependent pre-processing.

## 5.10 Conclusions

* The KIPPS idea (knowledge infusion into DP GANs) is **reproducible and useful**, most of all for high-cardinality, rule-heavy cyber-security data, where it lifts macro-F1 from 0.30 to 0.65 at ε = 3.
* KIPPS as published **does not deliver rule compliance**. Up to 87 % of rows still violate domain rules, especially rules involving numeric attributes, and its ε does not cover data-dependent pre-processing.
* **KIPPS+** fixes both issues: a knowledge-defined encoding, privacy-correct conditional sampling with one accounted marginal release, a semantic rule loss, a newly identified anchoring term that prevents vacuous rule satisfaction, and a free KG validator. Together these give **0 % violations, the best fidelity on all datasets, equal empirical privacy and an end-to-end (ε, δ) guarantee**, at a modest utility cost on Adult and a gain on network data.

### Future work
1. Replace the soft semantic loss with a *constraint layer* (Stoian et al., 2024) so that compliance is guaranteed by construction without rejection sampling.
2. Learn λ_s and λ_a automatically, e.g. with Lagrangian constrained optimisation.
3. Evaluate on real network captures (UNSW-NB15, CIC-IDS-2017) using a UCO-derived KG, and add PATE-GAN, TVAE, AIM and diffusion baselines.
4. Use white-box auditing to measure the empirical ε of KIPPS vs KIPPS+ and quantify the leakage of CTGAN pre-processing.
5. Federated setting: share only the public KG and per-site DP generators.
