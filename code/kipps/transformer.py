"""Reversible tabular encoders.

mode='vgm' : CTGAN mode-specific normalisation (Bayesian GMM fitted on the *private* data) and
             categories observed in the private data. Used by DP-WGAN / DP-CTGAN / KIPPS,
             exactly as in the original papers.  NOTE: this pre-processing touches the raw data
             outside the DP mechanism.
mode='kg'  : KIPPS+ knowledge-defined encoding. Categories come from the public KG domain and
             the "modes" of a numeric column are the public, knowledge-defined bins
             (e.g. WHO BMI classes, IANA port ranges). No statistic of the private data is used,
             and every numeric rule whose bounds are aligned with the bins becomes a
             categorical constraint on the mode indicator.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import BayesianGaussianMixture


class Transformer:
    def __init__(self, specs: dict, mode: str = "vgm", max_modes: int = 10, seed: int = 0):
        self.specs, self.mode, self.max_modes, self.seed = specs, mode, max_modes, seed

    # ------------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame):
        self.columns = list(df.columns)
        self.meta = []
        start = 0
        rng = np.random.default_rng(self.seed)
        for c in self.columns:
            spec = self.specs[c]
            if spec.kind == "cat":
                if self.mode == "kg" and spec.categories is not None:
                    cats = list(spec.categories)
                else:
                    cats = sorted(df[c].astype(str).unique())
                m = dict(name=c, kind="cat", cats=cats, index={v: i for i, v in enumerate(cats)},
                         start=start, dim=len(cats))
                start += len(cats)
            else:
                x = df[c].to_numpy(dtype=float)
                if self.mode == "kg":
                    bins = np.array(spec.bins, dtype=float)
                    m = dict(name=c, kind="num", enc="bins", bins=bins, start=start, dim=1 + len(bins),
                             lo=spec.lo, hi=spec.hi, integer=spec.integer)
                else:
                    sample = x if len(x) <= 10000 else rng.choice(x, 10000, replace=False)
                    bgm = BayesianGaussianMixture(
                        n_components=self.max_modes, weight_concentration_prior_type="dirichlet_process",
                        weight_concentration_prior=0.001, max_iter=200, n_init=1, random_state=self.seed)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        bgm.fit(sample.reshape(-1, 1))
                    valid = bgm.weights_ > 0.005
                    m = dict(name=c, kind="num", enc="vgm", bgm=bgm, valid=valid,
                             means=bgm.means_.ravel()[valid],
                             stds=np.sqrt(bgm.covariances_.ravel()[valid]),
                             start=start, dim=1 + int(valid.sum()),
                             lo=float(x.min()), hi=float(x.max()), integer=spec.integer)
                start += m["dim"]
            self.meta.append(m)
        self.dim = start
        return self

    # spans: list of (start, dim, activation)
    @property
    def spans(self):
        out = []
        for m in self.meta:
            if m["kind"] == "cat":
                out.append((m["start"], m["dim"], "softmax"))
            else:
                out.append((m["start"], 1, "tanh"))
                out.append((m["start"] + 1, m["dim"] - 1, "softmax"))
        return out

    def cat_meta(self):
        return [m for m in self.meta if m["kind"] == "cat"]

    def meta_of(self, col):
        for m in self.meta:
            if m["name"] == col:
                return m
        return None

    # ------------------------------------------------------------------------------------
    def _bin_index(self, x, bins):
        idx = np.full(len(x), -1)
        for b in range(len(bins) - 1, -1, -1):
            lo, hi = bins[b]
            idx[(x >= lo) & (x <= hi)] = b
        # values between integer bins (e.g. 18.5 for BMI) go to the nearest bin
        miss = idx < 0
        if miss.any():
            centers = bins.mean(1)
            idx[miss] = np.abs(x[miss, None] - centers[None, :]).argmin(1)
        return idx

    def transform(self, df: pd.DataFrame, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(self.seed)
        out = np.zeros((len(df), self.dim), dtype=np.float32)
        for m in self.meta:
            s = m["start"]
            if m["kind"] == "cat":
                idx = df[m["name"]].astype(str).map(m["index"]).fillna(0).astype(int).to_numpy()
                out[np.arange(len(df)), s + idx] = 1
                continue
            x = df[m["name"]].to_numpy(dtype=float)
            if m["enc"] == "bins":
                x = np.clip(x, m["lo"], m["hi"])
                b = self._bin_index(x, m["bins"])
                lo, hi = m["bins"][b, 0], m["bins"][b, 1]
                width = np.where(hi > lo, hi - lo, 1.0)
                alpha = np.where(hi > lo, 2 * (np.clip(x, lo, hi) - lo) / width - 1, 0.0)
                out[:, s] = alpha
                out[np.arange(len(df)), s + 1 + b] = 1
            else:
                probs = m["bgm"].predict_proba(x.reshape(-1, 1))[:, m["valid"]] + 1e-6
                probs /= probs.sum(1, keepdims=True)
                k = (probs.cumsum(1) > rng.random((len(x), 1))).argmax(1)
                alpha = (x - m["means"][k]) / (4 * m["stds"][k])
                out[:, s] = np.clip(alpha, -0.99, 0.99)
                out[np.arange(len(df)), s + 1 + k] = 1
        return out

    def inverse(self, X: np.ndarray) -> pd.DataFrame:
        cols = {}
        for m in self.meta:
            s = m["start"]
            if m["kind"] == "cat":
                idx = X[:, s:s + m["dim"]].argmax(1)
                cols[m["name"]] = np.array(m["cats"], dtype=object)[idx]
                continue
            alpha = np.clip(X[:, s], -1, 1)
            k = X[:, s + 1:s + m["dim"]].argmax(1)
            if m["enc"] == "bins":
                lo, hi = m["bins"][k, 0], m["bins"][k, 1]
                x = lo + (alpha + 1) / 2 * (hi - lo)
            else:
                x = alpha * 4 * m["stds"][k] + m["means"][k]
            x = np.clip(x, m["lo"], m["hi"])
            if m["integer"]:
                x = np.round(x)
            cols[m["name"]] = x
        return pd.DataFrame(cols)[self.columns]

    # ------------------------------------------------------------------------------------
    def literal_mask(self, lit):
        """Indicator vector over the encoded row selecting the one-hot entries that satisfy
        a rule literal, or None if the literal cannot be expressed in this encoding."""
        m = self.meta_of(lit.col)
        if m is None:
            return None
        mask = np.zeros(self.dim, dtype=np.float32)
        if m["kind"] == "cat":
            sel = [i for i, v in enumerate(m["cats"]) if (v in lit.values) == (lit.op == "in")]
            if lit.op == "range":
                return None
            mask[[m["start"] + i for i in sel]] = 1
            return mask
        if m["enc"] != "bins" or lit.op != "range":
            return None
        inside = (m["bins"][:, 0] >= lit.lo) & (m["bins"][:, 1] <= lit.hi)
        mask[m["start"] + 1 + np.flatnonzero(inside)] = 1
        return mask
