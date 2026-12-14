# 02 — Literature Review: Related Work on Knowledge-Infused, Privacy-Preserving Synthetic Tabular Data

This review places KIPPS among five research threads that it combines: (A) deep generative models for tabular data, (B) differential privacy for generative models, (C) privacy attacks and evaluation of synthetic data, (D) knowledge-/constraint-guided deep learning, and (E) knowledge graphs for cyber-security and network-traffic synthesis. For each thread I summarise the key papers, explain how they relate to KIPPS, and note the gap that my extension (KIPPS+) targets. A comparison matrix and a reading list follow at the end.

---

## A. Deep generative models for tabular data

| Paper | Venue | Key idea | Relation to KIPPS |
|---|---|---|---|
| Goodfellow et al., *Generative Adversarial Nets* | NeurIPS 2014 | Minimax game between a generator and a discriminator. | Foundation. |
| Arjovsky et al., *Wasserstein GAN*; Gulrajani et al., *Improved Training of WGANs* (WGAN-GP) | ICML 2017; NeurIPS 2017 | Earth-mover critic with a gradient penalty for stable training. | KIPPS critic loss (Eq. 2) is WGAN-GP. |
| Park et al., *Data Synthesis based on GANs* (table-GAN) | PVLDB 2018 | DCGAN on tabular data, plus information and classification losses. | Early tabular GAN; an auxiliary loss idea similar to KIPPS's added loss. |
| Xu & Veeramachaneni, *Synthesizing Tabular Data using GANs* (TGAN) | arXiv 1811.11264, 2018 | LSTM generator, mode-specific normalisation. | Ref. [7] of KIPPS. |
| **Xu et al., *Modeling Tabular Data using Conditional GAN* (CTGAN & TVAE)** | NeurIPS 2019 | VGM mode-specific normalisation, conditional vector, training-by-sampling. | **The backbone of KIPPS.** Its data-dependent pre-processing and sampling are the source of weaknesses W2/W3. |
| Zhao et al., *CTAB-GAN* / *CTAB-GAN+* | ACML 2021 / Frontiers in Big Data 2024 | Mixed-type encoder, classifier and information losses; CTAB-GAN+ adds DP-SGD. | Strong DP tabular GAN baseline. |
| Kotelnikov et al., *TabDDPM* | ICML 2023 | Diffusion models for mixed-type tables. | State-of-the-art non-private fidelity; adds no knowledge or DP. |
| Liu et al., *GOGGLE* | ICLR 2023 | Learns the relational structure between columns with a GNN. | Learns structure that KIPPS obtains *for free* from the KG. |
| Qian et al., *Synthcity* | NeurIPS Datasets & Benchmarks 2023 | Benchmarking library (fidelity, utility, privacy). | Source of several evaluation conventions used here. |

**Gap.** All of these learn constraints *only from data*. With small samples they generate rows that break hard domain rules (Stoian et al., 2024, report that in 5 of 6 datasets **every** sample from unconstrained models violates at least half of the constraints).

## B. Differential privacy for synthetic data

### B.1 Foundations
* **Dwork, McSherry, Nissim & Smith**, *Calibrating noise to sensitivity*, TCC 2006 – the definition of (ε, δ)-DP. **Dwork & Roth**, *The Algorithmic Foundations of DP*, 2014 – the composition and post-processing theorems used in my privacy proof.
* **Abadi et al.**, *Deep Learning with Differential Privacy*, ACM CCS 2016 – DP-SGD (per-example clipping, Gaussian noise, moments accountant).
* **Mironov**, *Rényi Differential Privacy*, IEEE CSF 2017; **Mironov, Talwar & Zhang**, *RDP of the Sampled Gaussian Mechanism*, arXiv 1908.10530, 2019 – the exact integer-order RDP bound for **Poisson**-subsampled Gaussian noise. I implement this accountant (`kipps/privacy.py`).
* **Balle et al.**, *Hypothesis testing interpretations and Rényi DP*, AISTATS 2020; **Canonne, Kamath & Steinke**, 2020 – the tighter RDP → (ε, δ) conversion used here.

### B.2 DP generative models
| Paper | Mechanism | Remark |
|---|---|---|
| Xie et al., *DPGAN* (arXiv 1802.06739, 2018) | DP-SGD on the WGAN critic (weight clipping) | Baseline "DP-WGAN" in KIPPS. |
| Torkzadehmahani et al., *DP-CGAN*, CVPR-W 2019 | Conditional GAN + DP-SGD | Conditional DP generation. |
| Jordon, Yoon & van der Schaar, *PATE-GAN*, ICLR 2019 | PATE teacher ensemble as the discriminator | Baseline in KIPPS. |
| Chen et al., *GS-WGAN*, NeurIPS 2020 | Gradient sanitisation only on the generator's input gradient | A tighter way to privatise GANs. |
| **Fang, Dhami & Kersting, *DP-CTGAN*, AIME 2022** | DP-SGD on the CTGAN critic | **The privacy mechanism KIPPS inherits** (post-processing argument). |
| Rosenblatt et al., *DP synthetic data: applied evaluations and enhancements*, arXiv 2011.05537, 2020 | DP-CTGAN / PATE-CTGAN evaluation | KIPPS ref. [32]. |
| Abay et al., ECML-PKDD 2018 | DP auto-encoders per label | KIPPS ref. [19]. |

### B.3 Marginal-based (non-neural) DP synthesis
* **Zhang et al.**, *PrivBayes*, ACM TODS 2017 – DP Bayesian networks.
* **McKenna, Sheldon & Miklau**, *Graphical-model based estimation for DP* (Private-PGM), ICML 2019; **McKenna, Miklau & Sheldon**, *Winning the NIST Contest* (MST), J. Privacy & Confidentiality 2021; **McKenna et al.**, *AIM*, PVLDB 2022.
* **Zhang et al.**, *PrivSyn*, USENIX Security 2021.
* **Tao et al.**, *Benchmarking DP synthetic data generation algorithms*, arXiv 2112.09238, 2021 – finds that marginal-based methods often beat DP-GANs on utility.

**Relevance.** The marginal-based methods release **noisy marginals** with the Gaussian mechanism. KIPPS+ borrows this idea for the conditional sampler. Instead of using exact category frequencies (the CTGAN default, which is a leak), it uses Gaussian-noised marginals that are composed in the same RDP accountant.

### B.4 Public knowledge in DP
* **Liu, Vietri, Steinke, Ullman & Wu**, *Leveraging Public Data for Practical Private Query Release*, ICML 2021 – public data as a prior improves DP query release.

**Relevance.** A domain KG is *public prior knowledge*. KIPPS+ uses it to replace *every* data-dependent pre-processing step (vocabularies, GMM modes, value ranges) with KG-defined ones, which costs no privacy budget.

## C. Privacy attacks and evaluation of synthetic data

| Paper | Contribution | Use in this project |
|---|---|---|
| Shokri et al., *Membership inference attacks*, IEEE S&P 2017 | Shadow-model MIA | Conceptual basis of the KIPPS MIA. |
| Hayes et al., *LOGAN*, PoPETs 2019; Chen et al., *GAN-Leaks*, CCS 2020 | MIAs against generative models (distance-based) | My **DCR attack** follows GAN-Leaks' distance-to-closest-record idea. |
| **van Breugel et al., *DOMIAS*, AISTATS 2023** | Density-ratio MIA that targets local over-fitting | My **DOMIAS-kNN** attack (k-NN density ratio between the synthetic and a reference set). |
| Stadler, Oprisanu & Troncoso, *Synthetic Data – Anonymisation Groundhog Day*, USENIX Security 2022 | Synthetic data without DP does not protect outliers | Motivates reporting AUC rather than accuracy. |
| Houssiau et al., *TAPAS*, arXiv 2211.06550, 2022 | Toolbox for adversarial privacy auditing | Threat-model taxonomy. |
| Annamalai, Gadotti & Rocher, *Linear reconstruction attribute inference*, arXiv 2301.10053, 2023 | AIA against synthetic data | KIPPS ref. [31]; my AIA protocol. |
| **Annamalai, Ganev & De Cristofaro, *"What do you want from theory alone?" Tight auditing of DP-SDG*, USENIX Security 2024** | Found DP violations in 4 of 6 DP synthesiser implementations | Motivates my end-to-end privacy analysis (W2/W3). |
| Ganev & De Cristofaro, *On the Inadequacy of Similarity-based Privacy Metrics*, arXiv 2312.05114, 2023 | DCR-style metrics can themselves leak | Explains why I use DCR only as an **attack**, never as a guarantee. |
| Snoke et al., *General and specific utility measures for synthetic data*, JRSS-A 2018 | pMSE | Fidelity metric (as in KIPPS). |
| Bowen & Snoke, *Comparative study of DP synthetic data algorithms (NIST challenge)*, arXiv 1911.12704 / J. Priv. Conf. 2021 | χ²/KS p-value distance | Fidelity metric (as in KIPPS). |
| Karr et al., *A framework for evaluating the utility of data altered to protect confidentiality*, The American Statistician 2006 | Confidence-interval overlap | Regression-based fidelity (bounded in [0, 1]). |

## D. Knowledge- and constraint-guided deep learning (neuro-symbolic)

| Paper | Venue | Mechanism | Relation |
|---|---|---|---|
| **Xu, Zhang, Friedman, Liang & Van den Broeck, *A Semantic Loss Function for Deep Learning with Symbolic Knowledge*** | ICML 2018 | −log P(constraint satisfied) under the network's output distribution | **Direct theoretical basis of my semantic rule loss** (KIPPS+ contribution iii). |
| Fischer et al., *DL2: Training and querying neural networks with logic* | ICML 2019 | Logic → differentiable loss, including numeric comparisons | Numeric constraints. |
| Badreddine et al., *Logic Tensor Networks* | Artificial Intelligence 2022 | Fuzzy first-order logic (t-norms) | The product t-norm used in my loss. |
| Giunchiglia, Stoian & Lukasiewicz, *Deep Learning with Logical Constraints* (survey) | IJCAI 2022 | Taxonomy: loss-based vs. layer-based vs. output-correction | Positions KIPPS (loss-based, condition-gated) and KIPPS+ (loss-based on all samples, plus optional rejection). |
| **Stoian et al., *How Realistic Is Your Synthetic Data? Constraining Deep Generative Models for Tabular Data* (C-DGM)** | ICLR 2024 | Linear-inequality constraints compiled into a **constraint layer** that guarantees compliance | Closest non-private competitor. It measures a constraint violation coverage metric, which inspired my **CVR**. It does **not** consider DP or KGs. |

**Gap.** Neuro-symbolic generative work ignores privacy, and DP generative work ignores symbolic knowledge. KIPPS is one of the few papers at this intersection, but its rule loss is *condition-gated* and cross-entropy only (W4/W5). Semantic-loss theory shows how to supervise **every** sample with the probability of rule satisfaction.

## E. Knowledge graphs, cyber-security and network-traffic synthesis

* **Hogan et al.**, *Knowledge Graphs*, ACM Computing Surveys 2021 – the triple model and reasoning.
* **Syed et al.**, *UCO: A Unified Cybersecurity Ontology*, AAAI Workshop on AI for Cyber Security 2016 – the ontology the KIPPS network KG extends.
* **Piplai et al.**, *Creating cybersecurity knowledge graphs from malware after-action reports*, IEEE Access 2020; **Narayanan et al.**, *Early detection of cybersecurity threats using collaborative cognition*, IEEE CIC 2018 – KGs improve situational awareness.
* **Hui et al.**, *Knowledge Enhanced GAN for IoT Traffic Generation*, ACM Web Conference 2022 – the KG conditions IoT traffic generation (no DP).
* **Kotal et al.**, *PriveTab: Secure and privacy-preserving sharing of tabular data*, ACM IWSPA 2022 – the authors' predecessor (t-closeness on CTGAN output).
* **Kotal et al.**, *KiNETGAN: Enabling Distributed Network Intrusion Detection through Knowledge-Infused Synthetic Data Generation*, arXiv 2405.16476, 2024 – the sibling paper. The KG acts as an *independent discriminator* for network data (lab data and UNSW-NB15).
* **Moustafa & Slay**, *UNSW-NB15*, MilCIS 2015 – a benchmark NIDS dataset.

---

## Comparison matrix

| Method | Tabular mixed types | Conditional / imbalance | DP | End-to-end DP pre-processing | Uses KG / rules | Rule supervision on all samples | Numeric rules | Reports rule compliance |
|---|---|---|---|---|---|---|---|---|
| CTGAN (2019) | ✔ | ✔ | ✘ | – | ✘ | ✘ | ✘ | ✘ |
| DP-WGAN (2018) | ✔ | ✘ | ✔ | ✘ | ✘ | ✘ | ✘ | ✘ |
| PATE-GAN (2019) | ✔ | ✘ | ✔ | ✘ | ✘ | ✘ | ✘ | ✘ |
| DP-CTGAN (2022) | ✔ | ✔ | ✔ | ✘ | ✘ | ✘ | ✘ | ✘ |
| MST / AIM (2021–22) | discretised | – | ✔ | ✔ | ✘ | ✘ | ✘ | ✘ |
| KG-GAN IoT (2022) | ✔ | ✔ | ✘ | – | ✔ | partly | ✘ | ✘ |
| C-DGM (2024) | ✔ | ✔ | ✘ | – | linear constraints | ✔ (layer) | ✔ | ✔ |
| KiNETGAN (2024) | ✔ | ✔ | partly | ✘ | ✔ | KG-discriminator | ✘ | ✘ |
| **KIPPS (2024)** | ✔ | ✔ | ✔ | ✘ | ✔ | ✘ (condition-gated) | ✘ | ✘ |
| **KIPPS+ (this work)** | ✔ | ✔ | ✔ | **✔** | ✔ | **✔** | **✔ (KG-aligned bins)** | **✔ (CVR)** |

## Research gap (summary)
1. No knowledge-infused DP synthesiser gives an **end-to-end** DP argument that covers pre-processing and conditional sampling.
2. The KIPPS rule loss supervises only rows whose condition vector selects a rule. Neuro-symbolic **semantic loss** has not been used inside a DP tabular GAN.
3. **Constraint compliance** is the stated motivation of knowledge infusion, yet it is never measured in the DP setting.

These three gaps define the novelty of KIPPS+ (see `03_Methodology_and_Novelty.md`).

---

## Reading list (recommended order for the viva/defence)
1. Xu et al., 2019 (CTGAN) → 2. Abadi et al., 2016 (DP-SGD) → 3. Fang et al., 2022 (DP-CTGAN) → 4. Kotal & Joshi, 2024 (KIPPS) → 5. Xu et al., 2018 (Semantic Loss) → 6. Stoian et al., 2024 (C-DGM) → 7. Mironov et al., 2019 (sampled Gaussian RDP) → 8. van Breugel et al., 2023 (DOMIAS) → 9. Annamalai et al., 2024 (auditing DP-SDG) → 10. Tao et al., 2021 (benchmark).
