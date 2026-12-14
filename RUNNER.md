# RUNNER.md: How to Run KIPPS / KIPPS+ on Any Dataset

This guide explains, step by step, how to install the project, run it on a dataset, and read the results. It uses a **real-world dataset as a worked example: UCI Bank Marketing** (45,211 real customers of a Portuguese bank; Moro, Cortez & Rita, 2014).

> **No external AI model, API key or GPU is needed.** The generative model (a GAN) is built and trained from scratch on your own computer each time you run it.

---

## 0. What the pipeline does

```
 your CSV ──► (1) load + split ──► (2) add domain knowledge (KG) ──► (3) train DP generative model
                                                                              │
 report ◄── (6) tables/charts ◄── (5) evaluate (utility, fidelity, privacy, rules) ◄── (4) generate synthetic data
```

| Step | What happens |
|---|---|
| 1 | The CSV is read and split into a training part (to learn from) and a test part (used only for checking). |
| 2 | The knowledge graph adds context: value domains, meaningful bins, rule flags, and generalisation of identifiers. |
| 3 | A generator and a critic are trained. The critic is trained with **differential privacy** (DP-SGD, ε = 3 by default). |
| 4 | New, artificial rows are generated. Optionally, a KG validator removes rows that break a rule. |
| 5 | The synthetic data is scored: ML usefulness, similarity, rule compliance, and resistance to privacy attacks. |
| 6 | A summary table, charts, and the synthetic CSV are written to `code\results\`. |

---

## 1. Requirements (one-time)

| Item | Minimum |
|---|---|
| OS | Windows 10/11 (Linux/macOS also work; use `/` in paths) |
| Python | 3.10 or newer |
| CPU / RAM | 4+ cores, 8 GB RAM (16 GB+ recommended) |
| Disk | about 3 GB |
| Internet | only for installation and dataset download |
| GPU | **not required** |

## 2. Installation (one-time)

Open **PowerShell** and run:

```powershell
cd "C:\My space\KIPPS_Research"
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r code\requirements.txt
```

Check the installation:

```powershell
.venv\Scripts\python -c "import torch, sklearn, pandas; print('OK', torch.__version__)"
```

> On this laptop the environment already exists, so you can skip to Step 3.

---

## 3. Worked example on real data: UCI Bank Marketing

### 3.1 About the dataset
* **Source:** UCI Machine Learning Repository, dataset id 222, https://archive.ics.uci.edu/dataset/222/bank+marketing
* **Content:** 45,211 phone-marketing contacts, with 17 columns: age, job, marital status, education, credit default, account balance, housing/personal loan, contact type, day/month, call duration, number of contacts, days since previous campaign (`pdays`), number of previous contacts (`previous`), previous outcome (`poutcome`), and the target **`y`** (did the customer subscribe to a term deposit?).
* **Why it is a good test:** it is *real* and *sensitive* (financial data about individuals), it is imbalanced (11.7 % "yes"), and it has **genuine domain rules**.

### 3.2 Download the data

```powershell
cd "C:\My space\KIPPS_Research\code\data"
curl.exe -L -o bank.zip "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
Expand-Archive -Force bank.zip bank_tmp
Expand-Archive -Force bank_tmp\bank.zip bank_tmp\bank
Copy-Item bank_tmp\bank\bank-full.csv bank-full.csv
Remove-Item -Recurse -Force bank_tmp, bank.zip
```

Result: `code\data\bank-full.csv` (semicolon-separated, 45,211 rows).

### 3.3 The knowledge graph for this dataset (already implemented)

The loader `load_bank()` and the knowledge graph `build_bank_kg()` are in `code\kipps\datasets.py`. They encode **public bank-campaign and calendar knowledge**:

| Knowledge | Encoded as |
|---|---|
| `pdays = -1` is the code for "never contacted in a previous campaign" | rule **never_contacted**: `pdays = -1 ⇒ previous = 0 ∧ poutcome = unknown` |
| No previous contact means no "days since previous contact" | rule **no_previous**: `previous = 0 ⇒ pdays = -1` |
| A known previous outcome needs a previous contact | rule **prior_outcome**: `poutcome ∈ {failure, other, success} ⇒ previous ≥ 1 ∧ pdays ≥ 0` |
| Calendar facts (e.g. February has at most 29 days) | 5 rules **days_feb/apr/jun/sep/nov**: `month = m ⇒ day ≤ maxDays(m)` |
| Meaningful numeric bins | age decades; balance: negative / 0 / small / medium / large; duration bands; `pdays = -1` as its own bin |
| Value domains | the documented category lists of every column (12 jobs, 12 months, …) |

**Checking the knowledge against the real data** (always do this for a new dataset):

```powershell
cd "C:\My space\KIPPS_Research\code"
..\.venv\Scripts\python -c "from kipps.datasets import load; ds=load('bank','data'); print(ds.train.shape, ds.test.shape); print('real-data rule violations:', ds.kg.violation_report(ds.train)[0])"
```

Output on this laptop:
```
(30000, 17) (15211, 17)
real-data rule violations: 0.0
```
A result of 0 % means that all 8 rules are true in the real data, so the knowledge base is correct.

### 3.4 Run everything with one command

```powershell
cd "C:\My space\KIPPS_Research\code"
..\.venv\Scripts\python run_pipeline.py --dataset bank
```

This command trains and evaluates **5 methods** in parallel:

| Method | Meaning |
|---|---|
| `REAL` | real training data itself (upper bound for usefulness, no privacy) |
| `DP-WGAN` | basic differentially private GAN |
| `DP-CTGAN` | DP version of CTGAN (the backbone used by KIPPS) |
| `KIPPS` | the paper's method (reproduction) |
| `KIPPS+` | our extension (and `KIPPS+ +KGV`, the same model with the KG validator) |

Expected time: about **30–45 minutes** on a 14-core CPU. Keep the laptop plugged in and stop it from sleeping. Progress is written to `code\results\logs\`.

**Useful options**

| Option | Example | Effect |
|---|---|---|
| `--methods` | `--methods "KIPPS+"` | run only selected methods |
| `--eps` | `--eps 1` | stronger privacy (smaller ε), less accuracy |
| `--eps -1` | | no privacy (for comparison only) |
| `--steps` | `--steps 300` | faster, lower-quality quick test |
| `--seed` | `--seed 1` | repeat with a different random seed |
| `--workers` | `--workers 2` | fewer parallel jobs (for low-RAM machines) |

Runs that have already finished are **skipped automatically**, so you can simply re-run the command after an interruption.

**Automatic Word report.** At the end, `run_pipeline.py` writes a new Word report to the `reports\` folder in the project root, named `<dataset>_<YYYYMMDD_HHMMSS>.docx` (e.g. `reports\bank_20261214_103439.docx`). Every run creates a **new** file, so older reports are never overwritten. The report contains: key findings (written automatically from the numbers), dataset description, knowledge-graph rules and their validation, a results table (best value in bold), accuracy per classifier, privacy cost, 2 charts, a metric guide, and the list of output files. To create a report again without re-training:
```powershell
..\.venv\Scripts\python make_dataset_report.py --dataset bank
```
> The research report `KIPPS_Research_Report.docx` (the thesis chapters) is *not* changed by this. The automatic report describes numbers only; the interpretation should still be checked by the researcher.

### 3.5 Results on the real Bank Marketing data (ε = 3, seed 0)

These are the actual results of `run_pipeline.py --dataset bank` on this laptop (about 35 min of training per method), copied from `code\results\summary_bank.md`:

| Method | Mean acc ↑ | Macro-F1 ↑ | AUC ↑ | pMSE ↓ | TVD ↓ | Rule violations ↓ | MIA AUC (0.5 best) | AIA acc ↓ | Exact copies ↓ |
|---|---|---|---|---|---|---|---|---|---|
| REAL | 0.895 | 0.686 | 0.856 | 0.012 | 0.012 | 0.000 | 0.562 | 0.990 | 1.000 |
| DP-WGAN | 0.847 | 0.477 | 0.540 | 0.207 | 0.217 | 0.751 | 0.488 | 0.838 | 0.000 |
| DP-CTGAN | 0.849 | **0.543** | **0.696** | 0.170 | 0.092 | 0.365 | 0.502 | 0.798 | 0.000 |
| KIPPS | **0.869** | 0.497 | 0.640 | 0.177 | 0.091 | 0.152 | 0.495 | **0.680** | 0.000 |
| KIPPS+ | 0.863 | 0.477 | 0.510 | 0.117 | **0.018** | 0.003 | 0.506 | 0.809 | 0.000 |
| KIPPS+ +KGV | 0.862 | 0.480 | 0.531 | **0.110** | **0.018** | **0.000** | 0.502 | 0.815 | 0.000 |

**How to interpret this table**

1. **Rule compliance.** Without knowledge, 75 % (DP-WGAN) and 37 % (DP-CTGAN) of the synthetic customers are impossible: for example "never contacted (`pdays = -1`) but previous outcome = success", or "30 February". KIPPS reduces this to 15 %, KIPPS+ to 0.3 %, and the KG validator to **0 %**.
2. **Realism.** KIPPS+ gives the most realistic data: pMSE 0.11 versus 0.17–0.21, and its category frequencies (TVD 0.018) are almost identical to the real data (0.012).
3. **Privacy.** All DP models are at chance level for membership inference (AUC ≈ 0.50, versus 0.56 for the real data), and no synthetic row is a copy of a real customer.
4. **Usefulness for prediction (weak point).** Accuracy looks high for every method only because 88 % of customers say "no". The real signal is **AUC**: here DP-CTGAN is best (0.70), and KIPPS+ (0.51–0.53) barely learned the relation between the features and `y` at ε = 3. The main predictor (`duration`) is a long-tailed numeric column, which is hard to learn under DP noise. This is the same utility/realism trade-off as on Adult (chapter 05, §5.9). To improve it, try `--eps 10` or `--steps 2000`, or add a finer bin structure for `duration`.

**Conclusion for this dataset:** KIPPS+ produces the most realistic, fully rule-compliant and private synthetic customers, which suits *data sharing and statistical analysis*. If the main goal is to *train a predictor of `y`*, DP-CTGAN gives better AUC at ε = 3. A practitioner should choose by purpose; this is exactly what the evaluation table is for.

**Example: two synthetic customers generated by KIPPS+ +KGV**

Open `code\results\synthetic\bank__KIPPSp__eps3__s0__KGV.csv`. Every row follows the bank rules (e.g. `pdays = -1` always comes with `previous = 0` and `poutcome = unknown`), and no row is a copy of a real customer.

### 3.6 Where the outputs are

| File | Content |
|---|---|
| `reports\bank_<YYYYMMDD_HHMMSS>.docx` | **automatic Word report for this run** (key findings, dataset, rules, results, charts) |
| `code\results\summary_bank.md` | the summary table above |
| `code\results\synthetic\bank__KIPPSp__eps3__s0.csv` | **the synthetic, shareable dataset** (5,000-row sample) |
| `code\results\synthetic\bank__KIPPSp__eps3__s0__KGV.csv` | the same, after the KG validator (0 rule violations) |
| `code\results\runs\bank__*.json` | all metrics for each method (about 60 values each) |
| `code\results\logs\bank__*.log` | training/evaluation logs (check here if a run fails) |

To add the dataset to the global tables and charts (`tables.md`, `figures\`), run:
```powershell
..\.venv\Scripts\python make_report.py
```

---

## 4. How to read the results

| Metric | Question it answers | Good value |
|---|---|---|
| **Mean acc / Macro-F1 / AUC** | If I train ML models on the synthetic data, how well do they predict *real* data? | close to the REAL row |
| **pMSE** | Can a classifier tell synthetic rows from real ones? | 0 = indistinguishable; 0.25 = completely different |
| **TVD** | How different are the category frequencies? | close to 0 |
| **Rule violations (CVR)** | What share of synthetic rows break a domain rule? | 0 |
| **MIA AUC** | Can an attacker tell whether a specific person was in the training data? | **0.5 = random guessing (best)**; REAL ≈ 0.57 |
| **AIA acc** | Can an attacker guess a sensitive attribute (here: personal loan)? | low; similar for members and non-members |
| **Exact copies** | Share of synthetic rows that are identical to a real training row | close to 0 |

**Note on imbalanced targets:** with only 11.7 % "yes", predicting "no" for everyone already gives 88 % accuracy. **Always look at macro-F1 and AUC, not only accuracy.**

---

## 5. Running your OWN dataset

### 5.1 Prepare the CSV
* One row per record, one column per attribute.
* No empty cells: fill them, or code them as a category such as `"unknown"`.
* A target column for the downstream ML task (e.g. `diagnosis`, `label`, `y`).
* Ideally 5,000–100,000 rows.
* Put the file in `code\data\`.

### 5.2 Write a loader with domain knowledge
Copy `load_bank()` / `build_bank_kg()` in `code\kipps\datasets.py` and adapt them:

```python
def build_mydata_kg(columns):
    kg = KnowledgeGraph("mydata", raw_columns=list(columns))
    # 1) categorical columns: list ALL allowed values (from documentation, not from the data)
    kg.specs["sex"] = _cat("sex", ["F", "M"])
    # 2) numeric columns: public min/max and meaningful bins (clinical bands, legal ranges, ...)
    kg.specs["age"] = _num("age", 0, 110, [(0, 17), (18, 39), (40, 64), (65, 110)])
    # 3) rules  "IF antecedent THEN consequent"
    kg.rules.append(Rule("pregnancy", (IN("pregnant", "yes"),), (IN("sex", "F"),)))
    kg.rules.append(Rule("minor", (RANGE("age", 0, 17),), (IN("marital", "single"),), flag=True))
    return kg

def load_mydata(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "mydata.csv"))
    # categorical -> str, numeric -> float
    ...
    return Dataset("mydata", build_mydata_kg(df.columns), train, test, target="diagnosis",
                   ml_drop=[], aia_sensitive="<sensitive column>", aia_qis=[<4-6 quasi-identifiers>],
                   regression=<function returning (X, y) for a logistic regression>)
```
Then register it in `load()` at the bottom of the file:
```python
    if name == "mydata":
        return load_mydata(data_dir)
```

**Rule-writing tips**
* Literals: `IN(col, values…)`, `NOTIN(col, values…)`, `RANGE(col, lo, hi)`.
* `flag=True` also gives the rule to the generator as context (the KIPPS rule flags). Use it for the most important rules.
* **Align numeric bins with rule bounds.** If a rule says `pdays = -1`, add a bin `(-1, -1)`. This is what lets KIPPS+ enforce numeric rules.
* Sensitive identifiers (IP addresses, postcodes, device IDs) can be replaced by a property with a `Generaliser` (see the IoT example in `load_network()`).

### 5.3 Validate, then run
```powershell
..\.venv\Scripts\python -c "from kipps.datasets import load; ds=load('mydata','data'); print(ds.kg.violation_report(ds.train))"
..\.venv\Scripts\python run_pipeline.py --dataset mydata --steps 300 --methods "KIPPS+"   # quick test (~5-10 min)
..\.venv\Scripts\python run_pipeline.py --dataset mydata                                   # full comparison
```
If the real data violates a rule, either the rule is wrong or the data has errors. Fix this before training.

---

## 6. Using it from Python (without the scripts)

```python
from kipps.datasets import load
from kipps.model import Synthesizer, make_config
from kipps.evaluation import evaluate

ds  = load("bank", "data")
gen = Synthesizer(ds.kg, make_config("KIPPS+", epsilon=3.0, steps=1000)).fit(ds.train)
syn = gen.sample(10000, kg_filter=True)            # synthetic data, 0 rule violations
syn.to_csv("bank_synthetic.csv", index=False)       # share this file
print(evaluate(ds.train, ds.test, syn, ds))         # all metrics
```

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | You used the system Python. Use `..\.venv\Scripts\python`. |
| `ValueError: <name>` in `load()` | The dataset is not registered in `load()` (Step 5.2). |
| `KeyError: '<column>'` | A column name in the KG does not match the CSV header. |
| Run fails with `MemoryError` | Lower `--workers` (e.g. 2). |
| Training is extremely slow | The laptop went to sleep. Disable sleep and re-run (finished methods are skipped). |
| `target epsilon not reachable` | ε is too small for the number of steps. Use a larger `--eps` or fewer `--steps`. |
| Utility ≈ majority-class accuracy, AUC ≈ 0.5 | ε is too small or the dataset is too small. Try `--eps 10`, or check with `--eps -1`. |
| Real-data rule violations > 0 | A rule is wrong (or the data contains errors). Fix it before training. |
