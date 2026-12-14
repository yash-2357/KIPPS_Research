"""Conditional WGAN-GP synthesiser with a DP-SGD critic, covering

    DP-WGAN   : unconditional WGAN-GP, DP critic                                     (Xie et al. 2018)
    DP-CTGAN  : CTGAN conditional vector + training-by-sampling, DP critic          (Fang et al. 2022)
    KIPPS     : DP-CTGAN + KG context (generalised attributes, rule flags)
                + domain-rule-enforced generator loss  H(KG(cond))                  (Kotal & Joshi 2024)
    KIPPS+    : proposed extension (see docs/03_Methodology_and_Novelty.md)
                (i)   knowledge-defined, data-independent encoding
                (ii)  privacy-correct per-record conditional training (Poisson sampling) and
                      DP noisy marginals for the generator's condition sampler
                (iii) neuro-symbolic semantic rule loss on *every* generated row
                (iv)  optional KG validator (rejection sampling) at generation time
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from . import privacy as P
from .kg import IN, KnowledgeGraph, Rule
from .transformer import Transformer


@dataclass
class Config:
    name: str = "KIPPS+"
    conditional: str = "record"      # 'none' | 'ctgan' | 'record'
    kg_context: bool = True          # KIPPS phase 1 (generalisation + rule flags)
    encoding: str = "kg"             # 'vgm' | 'kg'
    kipps_rule_loss: bool = True     # KIPPS Eq.(4)
    semantic_loss: bool = True       # KIPPS+ (iii)
    dp_marginals: bool = True        # KIPPS+ (ii)
    anchor: bool = True              # KIPPS+ (v) DP-marginal anchoring
    anchor_lambda: float = 1.0
    kg_filter: bool = False          # KIPPS+ (iv)
    epsilon: float = 3.0             # float('inf') => non-private
    delta: float = 1e-5
    steps: int = 1000
    batch_size: int = 1000
    z_dim: int = 128
    hidden: tuple = (256, 256)
    d_hidden: tuple = (128, 128)
    lr: float = 2e-4
    clip: float = 1.0
    gp_lambda: float = 10.0
    rule_lambda: float = 1.0
    sl_lambda: float = 1.0
    marg_noise: float = 15.0         # noise multiplier for the marginal release
    tau: float = 0.2
    seed: int = 0
    extra: dict = field(default_factory=dict)


METHODS = {
    "DP-WGAN": dict(conditional="none", kg_context=False, encoding="vgm", kipps_rule_loss=False,
                    semantic_loss=False, dp_marginals=False, anchor=False),
    "DP-CTGAN": dict(conditional="ctgan", kg_context=False, encoding="vgm", kipps_rule_loss=False,
                     semantic_loss=False, dp_marginals=False, anchor=False),
    "KIPPS": dict(conditional="ctgan", kg_context=True, encoding="vgm", kipps_rule_loss=True,
                  semantic_loss=False, dp_marginals=False, anchor=False),
    "KIPPS+": dict(conditional="record", kg_context=True, encoding="kg", kipps_rule_loss=True,
                   semantic_loss=True, dp_marginals=True, anchor=True),
    # ablations of KIPPS+
    "KIPPS+ -MA": dict(conditional="record", kg_context=True, encoding="kg", kipps_rule_loss=True,
                       semantic_loss=True, dp_marginals=True, anchor=False),
    "KIPPS+ -SL": dict(conditional="record", kg_context=True, encoding="kg", kipps_rule_loss=True,
                       semantic_loss=False, dp_marginals=True, anchor=True),
    "KIPPS+ -KGenc": dict(conditional="record", kg_context=True, encoding="vgm", kipps_rule_loss=True,
                          semantic_loss=True, dp_marginals=True, anchor=True),
}


def make_config(method, **kw):
    base = dict(METHODS[method])
    base.update(kw)
    return Config(name=method, **base)


# ============================================================================================
class Residual(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.fc, self.bn = nn.Linear(i, o), nn.BatchNorm1d(o)

    def forward(self, x):
        return torch.cat([F.relu(self.bn(self.fc(x))), x], 1)


class Generator(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers.append(Residual(d, h))
            d += h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    """No dropout / batch-norm so that per-example gradients are well defined (DP-SGD)."""

    def __init__(self, in_dim, hidden):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LeakyReLU(0.2)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============================================================================================
class CondSampler:
    """Conditional vector over the discrete columns (one active entry)."""

    def __init__(self, tf: Transformer, X: np.ndarray, counts=None):
        self.metas = tf.cat_meta()
        self.offsets, off = [], 0
        for m in self.metas:
            self.offsets.append(off)
            off += m["dim"]
        self.dim = off
        self.cat_of_row = [X[:, m["start"]:m["start"] + m["dim"]].argmax(1) for m in self.metas]
        if counts is None:
            counts = [np.bincount(c, minlength=m["dim"]).astype(float)
                      for c, m in zip(self.cat_of_row, self.metas)]
        self.counts = [np.maximum(c, 0) for c in counts]
        self.p_log = []
        self.p_freq = []
        for c in self.counts:
            lg = np.log1p(c)
            self.p_log.append(lg / lg.sum() if lg.sum() > 0 else np.full(len(c), 1 / len(c)))
            self.p_freq.append(c / c.sum() if c.sum() > 0 else np.full(len(c), 1 / len(c)))
        self._rows = None

    def _vec(self, cols, cats):
        v = np.zeros((len(cols), self.dim), dtype=np.float32)
        v[np.arange(len(cols)), np.array(self.offsets)[cols] + cats] = 1
        return v

    def sample(self, n, rng, kind="log"):
        cols = rng.integers(len(self.metas), size=n)
        cats = np.zeros(n, dtype=int)
        probs = self.p_log if kind == "log" else self.p_freq
        for j in range(len(self.metas)):
            m = cols == j
            if m.any():
                cats[m] = rng.choice(len(probs[j]), size=m.sum(), p=probs[j])
        return self._vec(cols, cats), cols, cats

    def rows_matching(self, cols, cats, rng):
        """CTGAN training-by-sampling: pick a real row having category `cat` in column `col`."""
        if self._rows is None:
            self._rows = [[np.flatnonzero(c == k) for k in range(m["dim"])]
                          for c, m in zip(self.cat_of_row, self.metas)]
        idx = np.empty(len(cols), dtype=int)
        for i, (j, k) in enumerate(zip(cols, cats)):
            r = self._rows[j][k]
            idx[i] = rng.choice(r) if len(r) else rng.integers(len(self.cat_of_row[0]))
        return idx

    def from_records(self, rows, rng):
        cols = rng.integers(len(self.metas), size=len(rows))
        cats = np.array([self.cat_of_row[j][r] for j, r in zip(cols, rows)], dtype=int)
        return self._vec(cols, cats), cols, cats


# ============================================================================================
class Synthesizer:
    def __init__(self, kg: KnowledgeGraph, cfg: Config, verbose=True):
        self.kg, self.cfg, self.verbose = kg, cfg, verbose
        self.dp = np.isfinite(cfg.epsilon)
        self.log = []

    # ------------------------------------------------------------------ rule compilation
    def _compile_rules(self):
        """Turn KG rules into literal masks over the encoded row."""
        tf, kg = self.tf, self.kg
        masks, self.rule_terms = [], []

        def add(lit):
            mk = tf.literal_mask(lit)
            if mk is None or mk.sum() == 0:
                return None
            masks.append(mk)
            return len(masks) - 1

        rules = []
        if self.cfg.kg_context:
            for r in kg.rules:
                if r.flag:   # flag=T  ->  A ^ C
                    rules.append(Rule(r.name + "#flag", (IN(kg.flag_col(r), "T"),),
                                      tuple(r.antecedent) + tuple(r.consequent)))
                if r.consequent:
                    rules.append(r)
        for r in rules:
            ant = [add(l) for l in r.antecedent]
            if any(a is None for a in ant):
                continue
            con = [c for c in (add(l) for l in r.consequent) if c is not None]
            if con:
                self.rule_terms.append((r.name, ant, con))
        # KIPPS Eq.(4): when cond selects flag r_k = T, enforce every literal of A ^ C
        self.flag_targets = {}
        if self.cfg.kg_context:
            for r in kg.flag_rules:
                m = tf.meta_of(kg.flag_col(r))
                lits = [add(l) for l in tuple(r.antecedent) + tuple(r.consequent)]
                self.flag_targets[m["start"] + m["index"]["T"]] = [x for x in lits if x is not None]
        self.lit_masks = torch.tensor(np.stack(masks)) if masks else torch.zeros(0, tf.dim)

    # ------------------------------------------------------------------ helpers
    def _activate(self, raw, hard=False):
        outs, probs = [], []
        for s, d, act in self.tf.spans:
            x = raw[:, s:s + d]
            if act == "tanh":
                outs.append(torch.tanh(x))
                probs.append(torch.zeros_like(x))
            else:
                outs.append(F.gumbel_softmax(x, tau=self.cfg.tau, hard=hard))
                probs.append(F.softmax(x, 1))
        return torch.cat(outs, 1), torch.cat(probs, 1)

    def _cond_loss(self, raw, cols, cats):
        loss, n = 0.0, len(cols)
        for j, m in enumerate(self.sampler.metas):
            sel = cols == j
            if sel.any():
                logits = raw[torch.as_tensor(sel), m["start"]:m["start"] + m["dim"]]
                loss = loss + F.cross_entropy(logits, torch.as_tensor(cats[sel]), reduction="sum")
        return loss / n

    def _kipps_rule_loss(self, probs, cond):
        """KIPPS Eq.(4) H(KG(cond)): cross-entropy towards the rule-implied values."""
        if not self.flag_targets:
            return torch.zeros(())
        lit_p = probs @ self.lit_masks.T                 # (B, n_lits)
        tot, cnt = 0.0, 0
        cond_np = cond.numpy()
        for j, m in enumerate(self.sampler.metas):
            off = self.sampler.offsets[j]
            for k in range(m["dim"]):
                pos = m["start"] + k
                if pos in self.flag_targets and self.flag_targets[pos]:
                    rows = np.flatnonzero(cond_np[:, off + k] > 0)
                    if len(rows):
                        lp = lit_p[torch.as_tensor(rows)][:, self.flag_targets[pos]]
                        tot = tot - torch.log(lp.clamp_min(1e-8)).sum()
                        cnt += len(rows)
        return tot / max(cnt, 1)

    def _anchor_loss(self, rng):
        """DP-marginal anchoring: sum_s KL(noisy marginal_s || batch marginal_s) on a batch whose
        conditions follow the (noisy) data frequencies. Prevents the semantic loss from being
        satisfied vacuously (avoiding antecedents) or by mode collapse."""
        B = self.cfg.batch_size
        if self.cfg.conditional != "none":
            c_np, _, _ = self.sampler.sample(B, rng, "freq")
        else:
            c_np = np.zeros((B, 0), dtype=np.float32)
        raw = self.G(torch.cat([torch.randn(B, self.cfg.z_dim), torch.tensor(c_np)], 1))
        loss = 0.0
        for (s, d), target in zip(self.soft_spans, self.span_marg):
            pbar = F.softmax(raw[:, s:s + d], 1).mean(0).clamp_min(1e-8)
            t = torch.tensor(target, dtype=pbar.dtype)
            loss = loss + (t * (torch.log(t) - torch.log(pbar))).sum()
        return loss

    def _semantic_loss(self, probs):
        """Probability that a generated row violates A -> C under the product t-norm."""
        if not self.rule_terms:
            return torch.zeros(())
        lit_p = (probs @ self.lit_masks.T).clamp(0, 1)
        losses = []
        for _, ant, con in self.rule_terms:
            pa = lit_p[:, ant].prod(1) if ant else torch.ones(len(lit_p))
            pc = lit_p[:, con].prod(1)
            losses.append(-torch.log((1 - pa * (1 - pc)).clamp_min(1e-6)))
        return torch.stack(losses, 1).sum(1).mean()

    # ------------------------------------------------------------------ DP critic step
    def _critic_step_dp(self, real, fake, cond, expected_batch):
        params = {k: v.detach() for k, v in self.D.named_parameters()}
        critic, lam = self.D, self.cfg.gp_lambda

        def per_example(p, r, f, c, e):
            def d(x):
                return functional_call(critic, p, (torch.cat([x, c])[None],)).squeeze()
            xh = e * r + (1 - e) * f
            g = grad(d)(xh)
            gp = (torch.sqrt((g ** 2).sum() + 1e-12) - 1) ** 2
            return d(f) - d(r) + lam * gp

        eps = torch.rand(len(real), 1)
        g = vmap(grad(per_example), in_dims=(None, 0, 0, 0, 0))(params, real, fake, cond, eps)
        norms = torch.sqrt(sum((v.reshape(len(real), -1) ** 2).sum(1) for v in g.values()))
        factor = (self.cfg.clip / (norms + 1e-6)).clamp(max=1.0)
        for k, p in self.D.named_parameters():
            s = (g[k] * factor.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
            s = s + torch.randn_like(s) * self.sigma * self.cfg.clip
            p.grad = s / expected_batch
        self.optD.step()

    def _critic_step(self, real, fake, cond):
        self.optD.zero_grad()
        rc, fc = torch.cat([real, cond], 1), torch.cat([fake, cond], 1)
        e = torch.rand(len(real), 1)
        xh = (e * real + (1 - e) * fake).requires_grad_(True)
        out = self.D(torch.cat([xh, cond], 1))
        g = torch.autograd.grad(out.sum(), xh, create_graph=True)[0]
        gp = ((g.norm(2, dim=1) - 1) ** 2).mean()
        loss = self.D(fc).mean() - self.D(rc).mean() + self.cfg.gp_lambda * gp
        loss.backward()
        self.optD.step()

    # ------------------------------------------------------------------ fit
    def fit(self, df_raw: pd.DataFrame):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        data = self.kg.enrich(df_raw) if cfg.kg_context else df_raw[self.kg.raw_columns]
        specs = self.kg.context_specs() if cfg.kg_context else self.kg.raw_specs()
        self.tf = Transformer(specs, mode=cfg.encoding, seed=cfg.seed).fit(data)
        X = self.tf.transform(data, rng)
        N, B = len(X), cfg.batch_size
        q = B / N

        # ----- privacy accounting
        extra = None
        counts = None
        conditional = cfg.conditional != "none"
        if self.dp:
            if cfg.dp_marginals:
                extra = P.rdp_gaussian(cfg.marg_noise)
            self.sigma, self.eps_spent = P.calibrate_sigma(cfg.epsilon, q, cfg.steps, cfg.delta, extra)
        else:
            self.sigma, self.eps_spent = 0.0, float("inf")
        # One Gaussian-mechanism release of the marginals of *all* one-hot spans (categorical columns
        # and KG bins). A record touches every span once => L2 sensitivity sqrt(#spans).
        self.soft_spans = [(s, d) for s, d, a in self.tf.spans if a == "softmax"]
        self.span_marg = None
        if cfg.dp_marginals:
            true = [X[:, s:s + d].sum(0).astype(float) for s, d in self.soft_spans]
            sens = np.sqrt(len(true))
            noisy = [c + rng.normal(0, cfg.marg_noise * sens, len(c)) for c in true] if self.dp else true
            self.span_marg = [np.clip(c, 1e-3, None) / np.clip(c, 1e-3, None).sum() for c in noisy]
            by_start = {s: c for (s, _), c in zip(self.soft_spans, noisy)}
            counts = [by_start[m["start"]] for m in self.tf.cat_meta()]
        self.sampler = CondSampler(self.tf, X, counts if conditional else None)
        cdim = self.sampler.dim if conditional else 0
        self._compile_rules()

        self.G = Generator(cfg.z_dim + cdim, cfg.hidden, self.tf.dim)
        self.D = Critic(self.tf.dim + cdim, cfg.d_hidden)
        self.optG = torch.optim.Adam(self.G.parameters(), lr=cfg.lr, betas=(0.5, 0.9), weight_decay=1e-6)
        self.optD = torch.optim.Adam(self.D.parameters(), lr=cfg.lr, betas=(0.5, 0.9))
        Xt = torch.tensor(X)
        t0 = time.time()
        for step in range(cfg.steps):
            # ---------------- critic
            if cfg.conditional == "record" or (cfg.conditional == "none" and self.dp):
                idx = np.flatnonzero(rng.random(N) < q)           # Poisson sampling
                if len(idx) == 0:
                    continue
            if cfg.conditional == "record":
                c_np, _, _ = self.sampler.from_records(idx, rng)
            elif cfg.conditional == "ctgan":
                c_np, cols, cats = self.sampler.sample(B, rng, "log")
                idx = self.sampler.rows_matching(cols, cats, rng)
            else:
                if not self.dp:
                    idx = rng.integers(N, size=B)
                c_np = np.zeros((len(idx), 0), dtype=np.float32)
            cond = torch.tensor(c_np)
            real = Xt[idx]
            with torch.no_grad():
                self.G.eval() if len(idx) < 2 else self.G.train()
                fake, _ = self._activate(self.G(torch.cat([torch.randn(len(idx), cfg.z_dim), cond], 1)))
            self.G.train()
            if self.dp:
                self.optD.zero_grad()
                self._critic_step_dp(real, fake, cond, B)
            else:
                self._critic_step(real, fake, cond)

            # ---------------- generator
            if conditional:
                c_np, cols, cats = self.sampler.sample(B, rng, "log")
            else:
                c_np, cols, cats = np.zeros((B, 0), dtype=np.float32), None, None
            cond = torch.tensor(c_np)
            raw = self.G(torch.cat([torch.randn(B, cfg.z_dim), cond], 1))
            fake, probs = self._activate(raw)
            lg = -self.D(torch.cat([fake, cond], 1)).mean()
            lc = self._cond_loss(raw, cols, cats) if conditional else torch.zeros(())
            lr_ = self._kipps_rule_loss(probs, cond) if (cfg.kipps_rule_loss and conditional) else torch.zeros(())
            ls = self._semantic_loss(probs) if cfg.semantic_loss else torch.zeros(())
            la = self._anchor_loss(rng) if (cfg.anchor and self.span_marg is not None) else torch.zeros(())
            loss = lg + lc + cfg.rule_lambda * lr_ + cfg.sl_lambda * ls + cfg.anchor_lambda * la
            self.optG.zero_grad()
            loss.backward()
            self.optG.step()
            if step % 100 == 0 or step == cfg.steps - 1:
                rec = dict(step=step, g=float(lg), cond=float(lc), rule=float(lr_), sl=float(ls),
                           anchor=float(la), t=time.time() - t0)
                self.log.append(rec)
                if self.verbose:
                    print(f"[{cfg.name}] step {step:5d}  G={rec['g']:.3f} cond={rec['cond']:.3f} "
                          f"rule={rec['rule']:.3f} sl={rec['sl']:.3f}  ({rec['t']:.0f}s)", flush=True)
        self.train_time = time.time() - t0
        return self

    # ------------------------------------------------------------------ sample
    @torch.no_grad()
    def _sample_once(self, n, rng):
        self.G.eval()
        conditional = self.cfg.conditional != "none"
        if conditional:
            c_np, _, _ = self.sampler.sample(n, rng, "freq")
        else:
            c_np = np.zeros((n, 0), dtype=np.float32)
        raw = self.G(torch.cat([torch.randn(n, self.cfg.z_dim), torch.tensor(c_np)], 1))
        x, _ = self._activate(raw, hard=True)
        ctx = self.tf.inverse(x.numpy())
        return self.kg.restore(ctx, rng) if self.cfg.kg_context else ctx[self.kg.raw_columns]

    def sample(self, n, seed=0, kg_filter=None, max_rounds=10):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        kg_filter = self.cfg.kg_filter if kg_filter is None else kg_filter
        df = self._sample_once(n, rng)
        if not kg_filter:
            return df.reset_index(drop=True)
        keep = []
        for _ in range(max_rounds):
            d = self.kg.derive(df)
            bad = np.zeros(len(d), dtype=bool)
            for r in self.kg.rules:
                bad |= r.violated(d)
            keep.append(df[~bad])
            need = n - sum(len(k) for k in keep)
            if need <= 0:
                break
            df = self._sample_once(max(need * 2, 256), rng)
        out = pd.concat(keep).iloc[:n]
        if len(out) < n:  # fall back to unfiltered rows if the validator rejects too much
            out = pd.concat([out, self._sample_once(n - len(out), rng)])
        return out.reset_index(drop=True)
