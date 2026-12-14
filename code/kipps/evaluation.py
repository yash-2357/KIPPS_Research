"""Evaluation suite: fidelity, utility, privacy and knowledge-compliance metrics."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def _prep(df, featurize):
    return featurize(df) if featurize is not None else df.copy()


def _encoder(df, scaler="std"):
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    nums = [c for c in df.columns if c not in cats]
    sc = StandardScaler() if scaler == "std" else MinMaxScaler()
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
                              ("n", sc, nums)])


def identifier_columns(ds):
    """Raw columns without a public domain (e.g. IP addresses): direct identifiers."""
    return [c for c in ds.kg.raw_columns
            if ds.kg.specs[c].kind == "cat" and ds.kg.specs[c].categories is None]


# ============================================================================== utility
CLASSIFIERS = {
    "RF": lambda s: RandomForestClassifier(100, n_jobs=2, random_state=s),
    "KNN": lambda s: KNeighborsClassifier(5),
    "DT": lambda s: DecisionTreeClassifier(random_state=s),
    "SVM": lambda s: SVC(random_state=s),
    "MLP": lambda s: MLPClassifier((100,), max_iter=300, early_stopping=True, random_state=s),
}


def utility(train, test, ds, seed=0, max_train=15000):
    rng = np.random.default_rng(seed)
    if len(train) > max_train:
        train = train.iloc[rng.choice(len(train), max_train, replace=False)]
    drop = [ds.target] + list(ds.ml_drop)
    Xtr, Xte = _prep(train.drop(columns=drop), ds.featurize), _prep(test.drop(columns=drop), ds.featurize)
    ytr, yte = train[ds.target].astype(str).to_numpy(), test[ds.target].astype(str).to_numpy()
    out = {}
    for name, make in CLASSIFIERS.items():
        Xa, ya = Xtr, ytr
        if name == "SVM" and len(Xa) > 5000:
            sel = rng.choice(len(Xa), 5000, replace=False)
            Xa, ya = Xa.iloc[sel], ya[sel]
        clf = make(seed) if len(np.unique(ya)) > 1 else DummyClassifier(strategy="most_frequent")
        pipe = make_pipeline(_encoder(Xtr), clf).fit(Xa, ya)
        p = pipe.predict(Xte)
        out[f"acc_{name}"] = accuracy_score(yte, p)
        out[f"f1_{name}"] = f1_score(yte, p, average="macro")
        if len(np.unique(yte)) == 2:
            pos = sorted(np.unique(yte))[1]
            if len(pipe.classes_) < 2:
                score = np.zeros(len(yte))
            elif hasattr(pipe, "predict_proba") and name != "SVM":
                score = pipe.predict_proba(Xte)[:, list(pipe.classes_).index(pos)]
            else:
                score = pipe.decision_function(Xte)
                score = score if pipe.classes_[1] == pos else -score
            out[f"auc_{name}"] = roc_auc_score(yte == pos, score)
    if "auc_RF" in out:
        out["auc_mean"] = float(np.mean([out[f"auc_{k}"] for k in CLASSIFIERS]))
    out["acc_mean"] = float(np.mean([out[f"acc_{k}"] for k in CLASSIFIERS]))
    out["f1_mean"] = float(np.mean([out[f"f1_{k}"] for k in CLASSIFIERS]))
    return out


# ============================================================================== fidelity
def _fidelity_view(df, ds):
    d = ds.kg.derive(df)
    return d.drop(columns=identifier_columns(ds))


def pmse(real, syn, seed=0, n=10000):
    rng = np.random.default_rng(seed)
    n = min(n, len(real), len(syn))
    r = real.iloc[rng.choice(len(real), n, replace=False)]
    s = syn.iloc[rng.choice(len(syn), n, replace=False)]
    X = pd.concat([r, s], ignore_index=True)
    y = np.r_[np.zeros(n), np.ones(n)]
    Z = _encoder(X).fit_transform(X)
    tree = DecisionTreeClassifier(min_samples_leaf=50, random_state=seed).fit(Z, y)
    p = tree.predict_proba(Z)[:, 1]
    return float(np.mean((p - 0.5) ** 2))


def regression_metrics(real, syn, ds):
    try:
        Xr, yr = ds.regression(real, real)
        Xs, ys = ds.regression(syn, real)
        fr = sm.Logit(yr, sm.add_constant(Xr, has_constant="add")).fit(disp=0, maxiter=200)
        fs = sm.Logit(ys, sm.add_constant(Xs, has_constant="add")).fit(disp=0, maxiter=200)
    except Exception:
        return {"ci_overlap": np.nan, "std_diff": np.nan}
    ci_r, ci_s = fr.conf_int().drop(index="const"), fs.conf_int().drop(index="const")
    ov, sd = [], []
    for k in ci_r.index:
        lo_r, hi_r = ci_r.loc[k]
        lo_s, hi_s = ci_s.loc[k]
        if not np.all(np.isfinite([lo_s, hi_s])) or hi_s <= lo_s:
            ov.append(0.0)
            sd.append(abs(fs.params[k] - fr.params[k]) / fr.bse[k])
            continue
        inter = max(0.0, min(hi_r, hi_s) - max(lo_r, lo_s))
        ov.append(0.5 * (inter / (hi_r - lo_r) + inter / (hi_s - lo_s)))
        sd.append(abs(fs.params[k] - fr.params[k]) / fr.bse[k])
    return {"ci_overlap": float(np.mean(ov)), "std_diff": float(np.median(sd))}


def fidelity(real, syn, ds, seed=0, n_test=5000):
    rv, sv = _fidelity_view(real, ds), _fidelity_view(syn, ds)
    rng = np.random.default_rng(seed)
    rs = rv.iloc[rng.choice(len(rv), min(n_test, len(rv)), replace=False)]
    ss = sv.iloc[rng.choice(len(sv), min(n_test, len(sv)), replace=False)]
    chi_p, tvd, ks_p, ks_s = [], [], [], []
    for c in rv.columns:
        if not pd.api.types.is_numeric_dtype(rv[c]):
            cats = sorted(set(rs[c]) | set(ss[c]))
            a = rs[c].value_counts().reindex(cats, fill_value=0).to_numpy()
            b = ss[c].value_counts().reindex(cats, fill_value=0).to_numpy()
            if len(cats) > 1:
                chi_p.append(stats.chi2_contingency(np.vstack([a, b]) + 0.5)[1])
            tvd.append(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())
        else:
            res = stats.ks_2samp(rs[c].astype(float), ss[c].astype(float))
            ks_p.append(res.pvalue)
            ks_s.append(res.statistic)
    out = {"pmse": pmse(rv, sv, seed), "chi2_p": float(np.mean(chi_p)), "ks_p": float(np.mean(ks_p)),
           "tvd": float(np.mean(tvd)), "ks_stat": float(np.mean(ks_s))}
    # pairwise association (Cramer's V on discretised columns)
    out["assoc_diff"] = association_difference(rs, ss)
    out.update(regression_metrics(real, syn, ds))
    return out


def _discretise(df, ref):
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            out[c] = df[c].astype(str)
        else:
            edges = np.unique(np.quantile(ref[c].astype(float), np.linspace(0, 1, 6)))
            out[c] = np.digitize(df[c].astype(float), edges[1:-1]).astype(str)
    return out


def _cramers_v(a, b):
    t = pd.crosstab(a, b).to_numpy()
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / t.sum() / (min(t.shape) - 1)))


def association_difference(real, syn):
    r, s = _discretise(real, real), _discretise(syn, real)
    cols, diffs = list(r.columns), []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            diffs.append(abs(_cramers_v(r[cols[i]], r[cols[j]]) - _cramers_v(s[cols[i]], s[cols[j]])))
    return float(np.mean(diffs))


# ============================================================================== privacy
def _best_acc(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.max(0.5 * (tpr + 1 - fpr)))


def privacy(train, holdout, syn, ds, seed=0, n_attack=2000, n_ref=4000):
    rng = np.random.default_rng(seed)
    members = train.iloc[rng.choice(len(train), n_attack, replace=False)]
    h = holdout.sample(frac=1, random_state=seed)
    nonmembers, reference = h.iloc[:n_attack], h.iloc[n_attack:n_attack + n_ref]
    s = syn.iloc[rng.choice(len(syn), min(n_ref, len(syn), len(reference)), replace=False)]
    reference = reference.iloc[:len(s)]

    enc = _encoder(_prep(train, ds.featurize), "minmax").fit(_prep(train, ds.featurize))
    E = lambda d: enc.transform(_prep(d, ds.featurize))
    Zs, Zr = E(s), E(reference)
    Zq = E(pd.concat([members, nonmembers]))
    lab = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    nn_s = NearestNeighbors(n_neighbors=5).fit(Zs)
    nn_r = NearestNeighbors(n_neighbors=5).fit(Zr)
    ds_, _ = nn_s.kneighbors(Zq)
    dr_, _ = nn_r.kneighbors(Zq)
    dcr = ds_[:, 0]
    out = {"mia_dcr_auc": roc_auc_score(lab, -dcr), "mia_dcr_acc": _best_acc(lab, -dcr)}
    dens = np.log(dr_[:, -1] + 1e-8) - np.log(ds_[:, -1] + 1e-8)   # DOMIAS-style density ratio
    out["mia_domias_auc"] = roc_auc_score(lab, dens)
    out["mia_domias_acc"] = _best_acc(lab, dens)
    out["dcr_median"] = float(np.median(dcr[: len(members)]))

    # attribute inference: model trained on synthetic data, attack the training records
    qis, sens = ds.aia_qis, ds.aia_sensitive
    ys = syn[sens].astype(str).to_numpy()
    # values that never repeat cannot be inferred; collapse them so the label space stays tractable
    vc = pd.Series(ys).value_counts()
    keep = set(vc.index[:200][vc.iloc[:200] >= 2])
    ys = np.where(pd.Series(ys).isin(keep), ys, "__other__")

    def feat(d):
        d = d.copy()
        if ds.featurize is None:
            return d
        missing = [c for c in identifier_columns(ds) if c not in d]
        for c in missing:
            d[c] = "0.0.0.0"
        f = ds.featurize(d)
        return f.drop(columns=[x for x in f.columns if any(x.startswith(m + "_o") for m in missing)])

    Xs = feat(syn[qis])
    pipe = make_pipeline(_encoder(Xs), RandomForestClassifier(100, n_jobs=2, random_state=seed))
    if len(np.unique(ys)) < 2:
        pipe = make_pipeline(_encoder(Xs), DummyClassifier(strategy="most_frequent"))
    pipe.fit(Xs, ys)
    out["aia_acc_members"] = accuracy_score(members[sens].astype(str), pipe.predict(feat(members[qis])))
    out["aia_acc_nonmembers"] = accuracy_score(nonmembers[sens].astype(str), pipe.predict(feat(nonmembers[qis])))

    # memorisation of records / identifiers
    key = lambda d: pd.util.hash_pandas_object(d[ds.kg.raw_columns].astype(str), index=False)
    out["exact_match_rate"] = float(key(syn).isin(set(key(train))).mean())
    ids = identifier_columns(ds)
    if ids:
        out["identifier_reuse"] = float(np.mean([syn[c].astype(str).isin(set(train[c].astype(str))).mean()
                                                 for c in ids]))
    return out


def compliance(syn, ds):
    cvr, per = ds.kg.violation_report(syn)
    return {"cvr": cvr, **{f"cvr_rule_{k}": v for k, v in per.items()}}


def evaluate(train, test, syn, ds, seed=0):
    out = {}
    out.update(utility(syn, test, ds, seed))
    out.update(fidelity(train, syn, ds, seed))
    out.update(privacy(train, test, syn, ds, seed))
    out.update(compliance(syn, ds))
    return out
