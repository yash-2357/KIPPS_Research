"""One-command pipeline for a dataset: train every method, evaluate, and write a summary.

Usage:
    python run_pipeline.py --dataset bank
    python run_pipeline.py --dataset bank --methods "KIPPS+" --eps 1 --steps 500 --workers 2
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_METHODS = ["REAL", "DP-WGAN", "DP-CTGAN", "KIPPS", "KIPPS+"]
SHOW = [("acc_mean", "Mean acc ↑"), ("f1_mean", "Macro-F1 ↑"), ("auc_mean", "AUC ↑"), ("pmse", "pMSE ↓"),
        ("tvd", "TVD ↓"), ("cvr", "Rule violations ↓"), ("mia_dcr_auc", "MIA AUC (0.5 best)"),
        ("aia_acc_members", "AIA acc ↓"), ("exact_match_rate", "Exact copies ↓")]


def tag(d, m, e, s):
    return f"{d}__{m.replace(' ', '').replace('+', 'p')}__eps{e:g}__s{s}"


def run(d, m, e, s, steps, threads):
    path = os.path.join(HERE, "results", "runs", tag(d, m, e, s) + ".json")
    if os.path.exists(path):
        return f"[skip] {m} (already done)"
    log = os.path.join(HERE, "results", "logs", tag(d, m, e, s) + ".log")
    cmd = [sys.executable, os.path.join(HERE, "run_job.py"), "--dataset", d, "--method", m, "--eps", str(e),
           "--seed", str(s), "--steps", str(steps), "--threads", str(threads)]
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    return f"[{'ok' if r.returncode == 0 else 'FAILED - see ' + log}] {m}"


def summary(d, e, s):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "results", "runs", f"{d}__*__eps{e:g}__s{s}*.json"))):
        with open(f, encoding="utf-8-sig") as h:
            rows.append(json.load(h))
    order = {m: i for i, m in enumerate(DEFAULT_METHODS + ["KIPPS+ +KGV"])}
    rows.sort(key=lambda r: order.get(r["method"], 99))
    lines = [f"# Results for `{d}` (ε = {e:g}, seed {s})", "",
             "| Method | " + " | ".join(n for _, n in SHOW) + " |", "|---|" + "---|" * len(SHOW)]
    for r in rows:
        cells = [f"{r[k]:.3f}" if isinstance(r.get(k), (int, float)) else "–" for k, _ in SHOW]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    lines += ["", "Synthetic samples: `results/synthetic/`  ·  raw metrics: `results/runs/`"]
    out = os.path.join(HERE, "results", f"summary_{d}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out, "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results", "logs"), exist_ok=True)
    print(f"Running {len(a.methods)} methods on '{a.dataset}' (eps={a.eps:g}) ...", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda m: run(a.dataset, m, a.eps, a.seed, a.steps, a.threads), a.methods):
            print(msg, flush=True)
    path, text = summary(a.dataset, a.eps, a.seed)
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n" + text + f"\n\nSummary written to {path}")
    try:
        from make_dataset_report import build
        print("Word report written to", build(a.dataset, a.eps, a.seed))
    except Exception as e:  # the report must never hide the experiment results
        print("Word report could not be created:", e)
