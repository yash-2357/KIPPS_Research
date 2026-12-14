# KIPPS Research Project: Start Here

**Topic:** Knowledge infusion in privacy-preserving synthetic data generation. This project reproduces *KIPPS* (Kotal & Joshi, arXiv:2409.17315) and proposes the **KIPPS+** extension.

| File | Content |
|---|---|
| `RUNNER.md` | **Step-by-step run guide, with a worked example on the real UCI Bank Marketing data** |
| `reports\` | **Automatic Word report per dataset run**: `<dataset>_<timestamp>.docx` |
| `KIPPS_Research_Report.docx` | All chapters combined into one Word report, with figures |
| `01_Paper_Study_and_Critical_Analysis.md` | Summary of the paper, strengths, 8 weaknesses, research questions |
| `02_Literature_Review.md` | About 45 related papers in 5 research threads, comparison matrix, research gap |
| `03_Methodology_and_Novelty.md` | KIPPS formalised, the KIPPS+ contributions, algorithm, privacy theorem with proof sketch |
| `04_Implementation_and_Experimental_Setup.md` | Code, datasets, knowledge graphs, baselines, metrics |
| `05_Experiments_and_Results.md` | Results, ablation, ε-sweep, discussion, limitations, conclusion |
| `code/` | Full Python/PyTorch implementation and all raw results (see `code/README.md`) |
| `code/results/tables.md`, `figures/`, `all_runs.csv` | Auto-generated tables and figures, and every metric of every run |
| `code/results/synthetic/` | 5,000-row samples of the synthetic data produced by each model |

## Novelty in one paragraph
KIPPS+ makes knowledge infusion *privacy-sound* and *effective*:
1. a **knowledge-defined, data-independent encoding** (public KG bins and domains instead of GMMs fitted on private data);
2. **privacy-correct conditional training**, with Poisson sampling and one accounted DP release of the marginals, which gives an **end-to-end (ε, δ) guarantee**;
3. a **neuro-symbolic semantic rule loss** applied to every generated row, including numeric rules;
4. **DP-marginal anchoring**, a newly identified fix for "vacuous" rule satisfaction that costs no privacy budget;
5. a free **KG validator** applied at generation time.

At ε = 3, KIPPS+ reduces domain-rule violations from 87 % to 23 % on Adult and from 26 % to 12 % on IoT network traffic, and to 0 % with the validator. It also achieves the best fidelity (pMSE) on all three datasets, with equal empirical privacy.

## Datasets
* Adult Income: UCI ML Repository (public).
* CDC Diabetes Health Indicators: UCI id 891, BRFSS 2015 (public).
* IoT network traffic: **simulated** (the paper's lab capture is not public); generated reproducibly by `code/kipps/datasets.py`.

## Reproducing the results
```powershell
cd code
..\.venv\Scripts\python run_experiments.py --workers 7 --threads 2 --steps 1000 --seeds 0 1
..\.venv\Scripts\python make_report.py
cd ..
.venv\Scripts\python build_report_docx.py
```
