"""Automatic per-dataset Word report.

Creates  <project>/reports/<dataset>_<YYYYMMDD_HHMMSS>.docx  from the finished runs of one dataset.
Called automatically at the end of run_pipeline.py; can also be run on its own:

    python make_dataset_report.py --dataset bank
    python make_dataset_report.py --dataset adult --eps 3 --seed 0
"""
import argparse
import glob
import json
import os
import tempfile
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(HERE), "reports")
ORDER = ["REAL", "DP-WGAN", "DP-CTGAN", "KIPPS", "KIPPS+", "KIPPS+ +KGV",
         "KIPPS+ -MA", "KIPPS+ -SL", "KIPPS+ -KGenc"]
COLORS = {"REAL": "#34495e", "DP-WGAN": "#95a5a6", "DP-CTGAN": "#5d8aa8", "KIPPS": "#e74c3c",
          "KIPPS+": "#27ae60", "KIPPS+ +KGV": "#145a32"}
CLFS = ["RF", "KNN", "DT", "SVM", "MLP"]

METRICS = [  # key, label, direction (+1 higher better, -1 lower better, 0 closest to 0.5)
    ("acc_mean", "Mean accuracy", +1), ("f1_mean", "Macro-F1", +1), ("auc_mean", "AUC", +1),
    ("pmse", "pMSE", -1), ("tvd", "TVD", -1), ("ks_stat", "KS statistic", -1),
    ("assoc_diff", "Association diff.", -1), ("cvr", "Rule violation rate", -1),
    ("mia_dcr_auc", "MIA-DCR AUC", 0), ("mia_domias_auc", "MIA-DOMIAS AUC", 0),
    ("aia_acc_members", "AIA accuracy", -1), ("exact_match_rate", "Exact copies", -1),
    ("identifier_reuse", "Identifier reuse", -1),
]
DESCRIPTIONS = {
    "Mean accuracy": "Average accuracy of 5 classifiers trained on synthetic data and tested on real data.",
    "Macro-F1": "Like accuracy, but fair to the minority class (important for imbalanced targets).",
    "AUC": "Ranking quality of the classifiers; 0.5 = no signal, 1.0 = perfect.",
    "pMSE": "How easily a classifier separates synthetic from real rows; 0 = indistinguishable, 0.25 = fully separable.",
    "TVD": "Average difference of category frequencies; 0 = identical.",
    "KS statistic": "Average difference of numeric distributions; 0 = identical.",
    "Association diff.": "Average difference of pairwise column associations (Cramer's V).",
    "Rule violation rate": "Share of rows breaking at least one knowledge-graph rule.",
    "MIA-DCR AUC": "Membership-inference attack success; 0.5 = random guessing (best).",
    "MIA-DOMIAS AUC": "Density-based membership-inference attack; 0.5 = random guessing (best).",
    "AIA accuracy": "Accuracy of guessing the sensitive attribute from quasi-identifiers.",
    "Exact copies": "Share of synthetic rows identical to a real training row.",
    "Identifier reuse": "Share of synthetic identifiers (e.g. IPs) that occur in the training data.",
}


def load_runs(dataset, eps, seed):
    rows = []
    for f in glob.glob(os.path.join(HERE, "results", "runs", f"{dataset}__*__eps{eps:g}__s{seed}*.json")):
        with open(f, encoding="utf-8-sig") as h:
            rows.append(json.load(h))
    if not rows:
        raise SystemExit(f"No finished runs for dataset '{dataset}' (eps={eps:g}, seed={seed}).")
    df = pd.DataFrame(rows)
    df["_o"] = df.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def add_table(doc, header, rows, bold_cells=None, size=8):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Light Grid Accent 1"
    for j, h in enumerate(header):
        run = t.cell(0, j).paragraphs[0].add_run(str(h))
        run.bold, run.font.size = True, Pt(size)
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            run = t.cell(i, j).paragraphs[0].add_run(str(v))
            run.font.size = Pt(size)
            if bold_cells and (i - 1, j) in bold_cells:
                run.bold = True
    doc.add_paragraph()


def best_method(df, key, direction):
    d = df[(df.method != "REAL") & df[key].notna()] if key in df else pd.DataFrame()
    if d.empty:
        return None, None
    score = d[key] if direction > 0 else (-d[key] if direction < 0 else -(d[key] - 0.5).abs())
    r = d.loc[score.idxmax()]
    return r.method, r[key]


def charts(df, tmp):
    out = []
    syn = df[df.method.isin(COLORS)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(syn)
    for i, (_, r) in enumerate(syn.iterrows()):
        ax.bar(np.arange(5) + i * w, [r.get(f"acc_{c}", np.nan) for c in CLFS], w,
               label=r.method, color=COLORS.get(r.method))
    ax.set_xticks(np.arange(5) + 0.4 - w / 2)
    ax.set_xticklabels(CLFS)
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy of classifiers trained on each dataset (tested on real data)")
    ax.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    p = os.path.join(tmp, "acc.png")
    plt.savefig(p, dpi=150)
    plt.close()
    out.append((p, "Figure 1. Downstream ML accuracy per classifier."))

    panels = [("cvr", "Rule violation rate ↓", (0, 1.05)), ("pmse", "pMSE ↓", (0, 0.26)),
              ("mia_dcr_auc", "MIA AUC (0.5 = best)", (0.4, 0.7))]
    if "auc_mean" in df and df.auc_mean.notna().any():
        panels.insert(0, ("auc_mean", "Mean AUC ↑", (0.4, 1.0)))
    else:
        panels.insert(0, ("f1_mean", "Mean macro-F1 ↑", (0, 1.0)))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4))
    for ax, (k, title, ylim) in zip(axes, panels):
        ax.bar(range(len(syn)), syn[k], color=[COLORS.get(m) for m in syn.method])
        ax.set_xticks(range(len(syn)))
        ax.set_xticklabels(syn.method, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9)
        if k == "mia_dcr_auc":
            ax.axhline(0.5, ls="--", c="k", lw=0.8)
    plt.tight_layout()
    p = os.path.join(tmp, "summary.png")
    plt.savefig(p, dpi=150)
    plt.close()
    out.append((p, "Figure 2. Utility, rule compliance, realism and privacy at a glance."))
    return out


def findings(df, ds):
    """Rule-based natural-language summary of the numbers."""
    txt = []
    real = df[df.method == "REAL"].iloc[0] if (df.method == "REAL").any() else None
    syn = df[df.method != "REAL"]
    get = lambda m, k: syn.loc[syn.method == m, k].iloc[0] if (syn.method == m).any() and k in syn else np.nan

    m, v = best_method(df, "cvr", -1)
    if m is not None:
        worst = syn.loc[syn.cvr.idxmax()]
        txt.append(f"Rule compliance: {m} produced the fewest rule-violating rows ({v:.1%}), versus "
                   f"{worst.cvr:.1%} for {worst.method}. The real data violate {ds.kg.violation_report(ds.train)[0]:.2%} of rows.")
    m, v = best_method(df, "pmse", -1)
    if m is not None:
        txt.append(f"Realism: {m} has the lowest pMSE ({v:.3f}); 0 means synthetic and real rows are "
                   f"indistinguishable" + (f" (real data: {real.pmse:.3f})." if real is not None else "."))
    key = "auc_mean" if "auc_mean" in df and df.auc_mean.notna().any() else "f1_mean"
    label = "AUC" if key == "auc_mean" else "macro-F1"
    m, v = best_method(df, key, +1)
    if m is not None:
        ref = f" Training on the real data gives {real[key]:.3f}." if real is not None else ""
        txt.append(f"Usefulness: the best downstream {label} is {v:.3f} ({m}).{ref}")
        for meth in ("KIPPS+", "KIPPS"):
            x = get(meth, key)
            if not np.isnan(x) and real is not None and x < 0.6 and key == "auc_mean":
                txt.append(f"Caution: {meth} reaches only AUC {x:.3f}, i.e. little predictive signal for the "
                           f"target at this privacy level; consider a larger ε or more training steps.")
    if (df.method == "REAL").any():
        target_major = ds.test[ds.target].value_counts(normalize=True).iloc[0]
        if target_major > 0.75:
            txt.append(f"Note: the target is imbalanced (majority class {target_major:.1%}), so accuracy alone is "
                       f"misleading; use macro-F1 and AUC.")
    mia = syn.mia_dcr_auc.dropna()
    if len(mia):
        real_mia = f" (releasing the real data: {real.mia_dcr_auc:.3f})" if real is not None else ""
        verdict = "close to random guessing" if mia.max() < 0.53 else "above random guessing for some methods"
        txt.append(f"Privacy: membership-inference AUC ranges from {mia.min():.3f} to {mia.max():.3f}, which is "
                   f"{verdict}{real_mia}. Exact copies of real rows: "
                   f"{syn.exact_match_rate.max():.1%} at most.")
    if "identifier_reuse" in syn and syn.identifier_reuse.notna().any():
        m, v = best_method(df, "identifier_reuse", -1)
        txt.append(f"Identifiers: {m} re-uses the fewest real identifiers ({v:.1%}).")
    return txt


def build(dataset, eps=3.0, seed=0):
    import sys
    sys.path.insert(0, HERE)
    from kipps.datasets import load

    ds = load(dataset, os.path.join(HERE, "data"))
    df = load_runs(dataset, eps, seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(REPORT_DIR, exist_ok=True)
    out = os.path.join(REPORT_DIR, f"{dataset}_{stamp}.docx")

    doc = Document()
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(10.5)
    t = doc.add_heading(f"Synthetic Data Report: {dataset}", 0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(f"Generated automatically on {datetime.now():%d %B %Y, %H:%M}  ·  "
                          f"privacy budget ε = {eps:g}, δ = 1e-5  ·  seed {seed}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. Key findings", 1)
    for s in findings(df, ds):
        doc.add_paragraph(s, style="List Bullet")

    doc.add_heading("2. Dataset", 1)
    specs = ds.kg.raw_specs()
    cats = [c for c, s in specs.items() if s.kind == "cat"]
    nums = [c for c, s in specs.items() if s.kind == "num"]
    dist = ds.train[ds.target].value_counts(normalize=True)
    add_table(doc, ["Property", "Value"], [
        ["Training rows / test rows", f"{len(ds.train):,} / {len(ds.test):,}"],
        ["Categorical columns", f"{len(cats)}: {', '.join(cats)}"],
        ["Numeric columns", f"{len(nums)}: {', '.join(nums)}"],
        ["Target column", ds.target],
        ["Target distribution", ", ".join(f"{k}: {v:.1%}" for k, v in dist.head(6).items())],
        ["Sensitive attribute (attribute-inference attack)", ds.aia_sensitive],
    ])

    doc.add_heading("3. Domain knowledge graph", 1)
    cvr, per = ds.kg.violation_report(ds.train)
    doc.add_paragraph(f"The knowledge graph contains {ds.kg.store.size} triples, {len(ds.kg.rules)} rules "
                      f"({len(ds.kg.flag_rules)} also used as generator conditions) and "
                      f"{len(ds.kg.generalisers)} generalisers. Validation: {cvr:.2%} of the real training "
                      f"rows violate a rule" + (" (the knowledge base is consistent with the data)." if cvr < 0.001 else
                                                " - check the rules or the data."))
    add_table(doc, ["Rule", "Definition (IF ... THEN ...)", "Real-data violations"],
              [[r.name, str(r), f"{per[r.name]:.2%}"] for r in ds.kg.rules[:40]], size=7)
    if ds.kg.generalisers:
        add_table(doc, ["Raw attribute", "Replaced by property"],
                  [[g.raw, g.new] for g in ds.kg.generalisers])

    doc.add_heading("4. Methods compared", 1)
    add_table(doc, ["Method", "Description"], [
        ["REAL", "Real training data (upper bound for usefulness, no privacy)"],
        ["DP-WGAN", "Differentially private Wasserstein GAN"],
        ["DP-CTGAN", "Differentially private conditional tabular GAN"],
        ["KIPPS", "Knowledge-infused DP-CTGAN (Kotal & Joshi, 2024)"],
        ["KIPPS+", "Proposed extension: KG encoding, semantic rule loss, DP-marginal anchoring, end-to-end DP"],
        ["KIPPS+ +KGV", "KIPPS+ with the knowledge-graph validator at generation time"],
    ])

    doc.add_heading("5. Results", 1)
    methods = list(df.method)
    rows, bold = [], set()
    shown = [(k, l, d) for k, l, d in METRICS if k in df and df[k].notna().any()]
    for i, (k, l, d) in enumerate(shown):
        bm, _ = best_method(df, k, d)
        rows.append([l] + [fmt(df.loc[df.method == m, k].iloc[0]) for m in methods])
        if bm in methods:
            bold.add((i, 1 + methods.index(bm)))
    doc.add_paragraph("Bold = best synthetic method for that metric.")
    add_table(doc, ["Metric"] + methods, rows, bold, size=7)

    doc.add_heading("Accuracy per classifier", 2)
    add_table(doc, ["Method"] + CLFS, [[m] + [fmt(df.loc[df.method == m, f"acc_{c}"].iloc[0]) for c in CLFS]
                                       for m in methods])
    add_table(doc, ["Method", "ε (accountant)", "σ (noise)", "Training time (s)"],
              [[r.method, fmt(r.get("eps_spent"), 2), fmt(r.get("sigma"), 3), fmt(r.get("train_time"), 0)]
               for _, r in df.iterrows()])

    doc.add_heading("6. Charts", 1)
    with tempfile.TemporaryDirectory() as tmp:
        for path, cap in charts(df, tmp):
            doc.add_picture(path, width=Inches(6.4))
            c = doc.add_paragraph(cap)
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.runs[0].italic = True

    doc.add_heading("7. Metric guide", 1)
    add_table(doc, ["Metric", "Meaning"], [[l, DESCRIPTIONS[l]] for _, l, _ in shown])

    doc.add_heading("8. Output files", 1)
    syn_files = sorted(os.path.basename(f) for f in glob.glob(
        os.path.join(HERE, "results", "synthetic", f"{dataset}__*eps{eps:g}__s{seed}*.csv")) if "REAL" not in f)
    for f in syn_files:
        doc.add_paragraph(f"code/results/synthetic/{f}", style="List Bullet")
    doc.add_paragraph("Raw metrics: code/results/runs/  ·  logs: code/results/logs/")
    doc.add_paragraph("This report is generated automatically from the numbers; the interpretation "
                      "should be reviewed by the researcher.").runs[0].italic = True
    doc.save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("Report written to", build(a.dataset, a.eps, a.seed))
