"""Launch the full experimental grid in parallel (resumable: finished runs are skipped).

Usage:  python run_experiments.py --workers 6 --steps 1000
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["adult", "cdc_diabetes", "iot_network"]
MAIN = ["DP-WGAN", "DP-CTGAN", "KIPPS", "KIPPS+"]


def tag(d, m, e, s):
    return f"{d}__{m.replace(' ', '').replace('+', 'p')}__eps{e:g}__s{s}"


def jobs(seeds):
    out = [(d, "REAL", 3.0, 0) for d in DATASETS]
    out += [(d, m, 3.0, s) for s in seeds for d in DATASETS for m in MAIN]                   # main grid
    out += [(d, m, 3.0, 0) for d in DATASETS for m in ("KIPPS+ -MA", "KIPPS+ -SL", "KIPPS+ -KGenc")]       # ablations
    out += [("adult", m, e, 0) for m in ("KIPPS", "KIPPS+") for e in (1.0, 10.0, -1.0)]      # eps sweep
    return out


def run(job, steps, threads):
    d, m, e, s = job
    path = os.path.join(HERE, "results", "runs", tag(d, m, e, s) + ".json")
    if os.path.exists(path):
        return f"skip {path}"
    cmd = [sys.executable, os.path.join(HERE, "run_job.py"), "--dataset", d, "--method", m,
           "--eps", str(e), "--seed", str(s), "--steps", str(steps), "--threads", str(threads)]
    log = os.path.join(HERE, "results", "logs", tag(d, m, e, s) + ".log")
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    return f"{'OK ' if r.returncode == 0 else 'FAIL'} {tag(d, m, e, s)}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results", "logs"), exist_ok=True)
    js = jobs(a.seeds)
    print(f"{len(js)} jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run(j, a.steps, a.threads), js):
            print(msg, flush=True)
