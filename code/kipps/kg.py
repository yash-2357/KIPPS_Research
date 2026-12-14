"""Lightweight domain Knowledge Graph (KG) + rule reasoner.

The KG stores facts as (subject, predicate, object) triples, exactly as an RDF/UCO style
knowledge graph would.  On top of the triple store we keep:

* ColumnSpec   - public schema knowledge (domain of each attribute, public bins / ranges)
* Generaliser  - "replace attribute with domain property" (KIPPS phase 1.1/1.2) and the
                 inverse KG-guided sampler that turns a property back into a concrete value
* Rule         - Horn-style domain rule  A_1 ^ ... ^ A_n  ->  C_1 ^ ... ^ C_m  where every
                 literal is a set-membership or range test on one column.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd


class TripleStore:
    def __init__(self):
        self._spo = defaultdict(lambda: defaultdict(set))
        self._pos = defaultdict(lambda: defaultdict(set))
        self.size = 0

    def add(self, s, p, o):
        if o in self._spo[s][p]:
            return
        self._spo[s][p].add(o)
        self._pos[p][o].add(s)
        self.size += 1

    def objects(self, s, p) -> set:
        return set(self._spo[s][p]) if s in self._spo and p in self._spo[s] else set()

    def obj(self, s, p, default=None):
        o = self.objects(s, p)
        return next(iter(o)) if o else default

    def subjects(self, p, o) -> set:
        return set(self._pos[p][o]) if p in self._pos and o in self._pos[p] else set()

    def triples(self):
        for s, preds in self._spo.items():
            for p, objs in preds.items():
                for o in objs:
                    yield s, p, o


@dataclass
class ColumnSpec:
    name: str
    kind: str                                   # 'cat' | 'num'
    categories: Optional[Sequence[str]] = None  # public domain of a categorical attribute
    lo: Optional[float] = None                  # public numeric range
    hi: Optional[float] = None
    bins: Optional[Sequence[tuple]] = None      # public, knowledge-defined bins (lo, hi) inclusive
    integer: bool = False


@dataclass(frozen=True)
class Lit:
    col: str
    op: str                 # 'in' | 'notin' | 'range'
    values: tuple = ()
    lo: float = None
    hi: float = None

    def holds(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.col]
        if self.op == "in":
            return x.astype(str).isin(self.values).to_numpy()
        if self.op == "notin":
            return ~x.astype(str).isin(self.values).to_numpy()
        v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        return (v >= self.lo) & (v <= self.hi)

    def __str__(self):
        if self.op == "range":
            return f"{self.col} in [{self.lo:g},{self.hi:g}]"
        sym = "in" if self.op == "in" else "not in"
        return f"{self.col} {sym} {{{','.join(self.values)}}}"


def IN(col, *values):
    return Lit(col, "in", tuple(str(v) for v in values))


def NOTIN(col, *values):
    return Lit(col, "notin", tuple(str(v) for v in values))


def RANGE(col, lo, hi):
    return Lit(col, "range", (), float(lo), float(hi))


@dataclass
class Rule:
    name: str
    antecedent: tuple
    consequent: tuple
    flag: bool = False      # exposed to the generator as a KIPPS "conditional rule" flag

    def antecedent_holds(self, df):
        m = np.ones(len(df), dtype=bool)
        for lit in self.antecedent:
            m &= lit.holds(df)
        return m

    def consequent_holds(self, df):
        m = np.ones(len(df), dtype=bool)
        for lit in self.consequent:
            m &= lit.holds(df)
        return m

    def violated(self, df):
        return self.antecedent_holds(df) & ~self.consequent_holds(df)

    def __str__(self):
        a = " AND ".join(map(str, self.antecedent)) or "TRUE"
        c = " AND ".join(map(str, self.consequent))
        return f"{a}  =>  {c}"


@dataclass
class Generaliser:
    raw: str
    new: str
    classes: Sequence[str]
    generalise: Callable[[pd.Series], np.ndarray]
    sample: Callable[[np.ndarray, np.random.Generator], np.ndarray]
    replace: bool = True


@dataclass
class KnowledgeGraph:
    name: str
    raw_columns: list = field(default_factory=list)
    specs: dict = field(default_factory=dict)
    generalisers: list = field(default_factory=list)
    rules: list = field(default_factory=list)
    store: TripleStore = field(default_factory=TripleStore)

    @staticmethod
    def flag_col(rule: Rule) -> str:
        return f"r_{rule.name}"

    @property
    def flag_rules(self):
        return [r for r in self.rules if r.flag]

    def raw_specs(self):
        return {c: self.specs[c] for c in self.raw_columns}

    def context_specs(self):
        replaced = {g.raw for g in self.generalisers if g.replace}
        out = {c: self.specs[c] for c in self.raw_columns if c not in replaced}
        for g in self.generalisers:
            out[g.new] = ColumnSpec(g.new, "cat", categories=list(g.classes))
        for r in self.flag_rules:
            out[self.flag_col(r)] = ColumnSpec(self.flag_col(r), "cat", categories=["F", "T"])
        return out

    # --- KIPPS phase 1: add domain context -------------------------------------------------
    def derive(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for g in self.generalisers:
            out[g.new] = np.asarray(g.generalise(out[g.raw]), dtype=object).astype(str)
        return out

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self.derive(df)
        out = out.drop(columns=[g.raw for g in self.generalisers if g.replace])
        for r in self.flag_rules:
            out[self.flag_col(r)] = np.where(r.antecedent_holds(out), "T", "F")
        return out[list(self.context_specs())]

    def restore(self, ctx: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        out = ctx.copy()
        for g in self.generalisers:
            out[g.raw] = g.sample(out[g.new].astype(str).to_numpy(), rng)
        return out[self.raw_columns]

    # --- reasoning used for evaluation -----------------------------------------------------
    def violation_report(self, df_raw: pd.DataFrame):
        d = self.derive(df_raw)
        per_rule, any_v = {}, np.zeros(len(d), dtype=bool)
        for r in self.rules:
            v = r.violated(d)
            per_rule[r.name] = float(v.mean())
            any_v |= v
        return float(any_v.mean()), per_rule
