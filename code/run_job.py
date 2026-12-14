"""Run one (dataset, method, epsilon, seed) experiment and store its metrics as JSON."""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    from kipps.datasets import load
    from kipps.evaluation import evaluate
    from kipps.model import Synthesizer, make_config

    ds = load(a.dataset, os.path.join(HERE, "data"))
    tag = f"{a.dataset}__{a.method.replace(' ', '').replace('+', 'p')}__eps{a.eps:g}__s{a.seed}"
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "synthetic"), exist_ok=True)
    n = len(ds.train)

    def save(method_name, syn, extra):
        res = dict(dataset=a.dataset, method=method_name, eps=a.eps, seed=a.seed, steps=a.steps, **extra)
        t = time.time()
        res.update(evaluate(ds.train, ds.test, syn, ds, seed=a.seed))
        res["eval_time"] = time.time() - t
        name = tag if method_name == a.method else tag + "__KGV"
        with open(os.path.join(a.out, "runs", name + ".json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        if a.seed == 0:
            syn.head(5000).to_csv(os.path.join(a.out, "synthetic", name + ".csv"), index=False)
        print(name, {k: round(v, 3) for k, v in res.items() if k in
                     ("acc_mean", "f1_mean", "pmse", "cvr", "mia_dcr_auc", "aia_acc_members")}, flush=True)

    if a.method == "REAL":
        save("REAL", ds.train.copy(), dict(train_time=0.0, sigma=0.0, eps_spent=0.0))
        return
    cache = os.path.join(a.out, "cache", tag + ".pkl")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache):
        import pickle
        with open(cache, "rb") as f:
            info, syn, syn_kgv = pickle.load(f)
    else:
        import pickle
        cfg = make_config(a.method, epsilon=a.eps if a.eps > 0 else float("inf"), steps=a.steps, seed=a.seed)
        syn_model = Synthesizer(ds.kg, cfg, verbose=False).fit(ds.train)
        info = dict(train_time=syn_model.train_time, sigma=syn_model.sigma, eps_spent=syn_model.eps_spent,
                    train_log=syn_model.log)
        syn = syn_model.sample(n, seed=a.seed)
        syn_kgv = syn_model.sample(n, seed=a.seed, kg_filter=True) if a.method == "KIPPS+" else None
        with open(cache, "wb") as f:
            pickle.dump((info, syn, syn_kgv), f)
    save(a.method, syn, info)
    if syn_kgv is not None:    # same trained model, KG validator applied at generation time
        save("KIPPS+ +KGV", syn_kgv, info)


if __name__ == "__main__":
    main()
