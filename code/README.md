# KIPPS / KIPPS+ — Implementation

This is a from-scratch PyTorch implementation of **KIPPS** (Kotal & Joshi, arXiv:2409.17315) and of the proposed extension **KIPPS+**. It also includes the DP-WGAN and DP-CTGAN baselines and the complete evaluation suite.

## Layout

```
code/
├── kipps/
│   ├── kg.py           # triple store, ColumnSpec, Rule/literals, generalisers, rule reasoner (CVR)
│   ├── datasets.py     # Adult, CDC Diabetes, simulated IoT network + their knowledge graphs
│   ├── transformer.py  # CTGAN VGM encoder ('vgm') and knowledge-defined encoder ('kg')
│   ├── privacy.py      # RDP accountant: Poisson-subsampled Gaussian + Gaussian mechanism
│   ├── model.py        # generator / critic / conditional samplers / losses / DP-SGD
│   └── evaluation.py   # utility, fidelity, privacy attacks, constraint compliance
├── run_job.py          # one (dataset, method, eps, seed) experiment -> results/runs/*.json
├── run_experiments.py  # full grid in parallel (resumable)
├── make_report.py      # tables.md, all_runs.csv, figures/*.png
├── data/               # adult.data, adult.test, cdc_diabetes.csv (downloaded from UCI)
└── results/            # runs/, logs/, synthetic/ (samples), figures/, tables.md
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
# data (already present in data/):
curl -o data/adult.data https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
curl -o data/adult.test https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test
curl -o data/cdc_diabetes.csv https://archive.ics.uci.edu/static/public/891/data.csv
```
The IoT network dataset is simulated deterministically (seed 7) by `kipps/datasets.py`.

## Running

```powershell
# a single experiment
.venv\Scripts\python run_job.py --dataset adult --method "KIPPS+" --eps 3 --seed 0 --steps 1000
# full grid (39 jobs; ~2 h on a 14-core CPU)
.venv\Scripts\python run_experiments.py --workers 7 --threads 2 --steps 1000 --seeds 0 1
# tables + figures
.venv\Scripts\python make_report.py
```
Methods: `REAL`, `DP-WGAN`, `DP-CTGAN`, `KIPPS`, `KIPPS+` (this run also evaluates `KIPPS+ +KGV`, i.e. with the KG validator), and the ablations `KIPPS+ -SL` and `KIPPS+ -KGenc`. Use `--eps -1` for non-private training.

## Using the library

```python
from kipps.datasets import load
from kipps.model import Synthesizer, make_config

ds  = load("adult", "data")
cfg = make_config("KIPPS+", epsilon=3.0, delta=1e-5, steps=1000)
gen = Synthesizer(ds.kg, cfg).fit(ds.train)
print("sigma =", gen.sigma, "epsilon spent =", gen.eps_spent)
syn = gen.sample(10000, kg_filter=True)        # KG validator (post-processing, free)
print(ds.kg.violation_report(syn)[0])          # constraint violation rate
```

## Adding a new domain
1. Declare a `KnowledgeGraph`: add triples, a `ColumnSpec` per column (public domain / bins), `Generaliser`s and `Rule`s (preferably derived by querying the triples).
2. Make the bin edges of numeric columns **aligned** with the numeric bounds used in the rules (Lemma 1 in `03_Methodology_and_Novelty.md`).
3. Wrap it in a `Dataset` (ML target, attribute-inference columns, regression spec).

## Implementation notes
* Per-example gradients for DP-SGD are computed exactly with `torch.func.vmap(grad(...))`, including the gradient-penalty term (a double backward per example). The critic therefore has no BatchNorm or dropout.
* The accountant uses the integer-order RDP bound for the Poisson-subsampled Gaussian mechanism (Mironov et al., 2019) and the conversion of Balle et al. (2020).
* For DP-CTGAN / KIPPS the reported ε is *nominal* (data-dependent pre-processing and training-by-sampling are outside the analysis, as in the original implementations). For KIPPS+ it is end-to-end (Theorem 1).
* Baseline decoders clip numeric values to the observed min/max of the training data (SDV/CTGAN behaviour). KIPPS+ uses the public KG ranges instead.
