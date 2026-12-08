"""End-term experiments: tuning, model comparison, the summary-size grid, timing and theory.

Protocol (CSE558 end-term guidelines):
* one 80/20 train/test split, made before anything else and never changed;
* the test set is used only for scoring: C, the summary size and every sampling score are chosen
  from the training set;
* at every summary size each method is repeated 5 times with new seeds (sampling, rough models and
  training), and medians are reported with the min and max;
* the same model with the same settings is fitted on the full training set and on every summary,
  with weights whenever rows were drawn with unequal probabilities;
* uniform sampling is run beside every method.
Timings are wall-clock, single-threaded (BLAS and OpenMP limited to one thread before numpy loads).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from src import coreset as cs

SEED = 558
SIZES = (250, 500, 1000, 2000, 4000, 8000, 16000)
REPS = 5
METHODS = ("uniform", "leverage", "coreset", "ours")
METHOD_CODE = {"uniform": 0, "leverage": 1, "coreset": 2, "ours": 3}
N_ROUGH = 5
ROUGH_SIZE = 1000
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
CV_FOLDS = 5


def run_rng(method: str, size_index: int, rep: int) -> np.random.Generator:
    """A new, recorded seed for every (method, size, repetition)."""
    return np.random.default_rng([SEED, METHOD_CODE[method], size_index, rep])


def cv_folds(X, y, groups, seed: int = SEED):
    """Grouped (by host), stratified folds inside the training set, for every tuning step."""
    return list(StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=seed).split(X, y, groups))


# ----------------------------------------------------------------------------- tuning and comparison
def tune_C(X, y, folds, grid=C_GRID) -> tuple[float, pd.DataFrame]:
    rows = []
    for C in grid:
        ll, acc = [], []
        for a, b in folds:
            th = cs.fit(cs.LogRegSpec(C), X[a], y[a])
            p = 1.0 / (1.0 + np.exp(-cs.margins(th, X[b])))
            ll.append(log_loss(y[b], p))
            acc.append(accuracy_score(y[b], p > 0.5))
        rows.append({"C": C, "cv_logloss": np.mean(ll), "cv_logloss_sd": np.std(ll), "cv_accuracy": np.mean(acc)})
    table = pd.DataFrame(rows)
    return float(table.loc[table.cv_logloss.idxmin(), "C"]), table


def test_metrics(yte, prob) -> dict:
    pred = (prob > 0.5).astype(int)
    return {"accuracy": accuracy_score(yte, pred), "f1": f1_score(yte, pred),
            "macro_f1": f1_score(yte, pred, average="macro"), "auc": roc_auc_score(yte, prob),
            "logloss": log_loss(yte, np.clip(prob, 1e-15, 1 - 1e-15))}


def _cv_pick(make, grid, X, y, folds):
    """Pick the setting with the lowest mean validation log-loss over the grouped folds."""
    scores = {}
    for g in grid:
        ll = []
        for a, b in folds:
            mdl = make(g).fit(X[a], y[a])
            ll.append(log_loss(y[b], np.clip(mdl.predict_proba(X[b])[:, 1], 1e-15, 1 - 1e-15)))
        scores[g] = float(np.mean(ll))
    return min(scores, key=scores.get), scores


def compare_models(X, y, Xte, yte, folds, spec: cs.LogRegSpec) -> tuple[pd.DataFrame, dict]:
    """Full-training-set test metrics of our model beside other model families.

    Tree models are tuned on the same grouped folds (training set only); every final fit is timed
    single-threaded so the times compare like with like.
    """
    rows, tuning = [], {}

    def timed_fit(mdl):
        t0 = time.perf_counter()
        mdl.fit(X, y)
        return mdl, time.perf_counter() - t0

    # ours
    t0 = time.perf_counter()
    theta = cs.fit(spec, X, y)
    secs = time.perf_counter() - t0
    rows.append({"model": "Logistic regression (L2)", "setting": f"C = {spec.C:g}",
                 **test_metrics(yte, 1 / (1 + np.exp(-cs.margins(theta, Xte)))), "fit_seconds": secs})
    # majority class
    major = float(y.mean() >= 0.5)
    rows.append({"model": "Majority class", "setting": "always 'not below 4.8'" if major == 0 else "always 'below 4.8'",
                 "accuracy": accuracy_score(yte, np.full(len(yte), major)), "f1": f1_score(yte, np.full(len(yte), major)),
                 "macro_f1": f1_score(yte, np.full(len(yte), major), average="macro"), "auc": 0.5,
                 "logloss": log_loss(yte, np.full(len(yte), y.mean())), "fit_seconds": 0.0})
    # decision tree
    depth, sc = _cv_pick(lambda g: DecisionTreeClassifier(max_depth=g, min_samples_leaf=20, random_state=SEED),
                         (4, 6, 8, 10, 12), X, y, folds)
    tuning["decision_tree_max_depth"] = {"chosen": depth, "cv_logloss": sc}
    mdl, secs = timed_fit(DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=SEED))
    rows.append({"model": "Decision tree", "setting": f"max depth {depth}",
                 **test_metrics(yte, mdl.predict_proba(Xte)[:, 1]), "fit_seconds": secs})
    # gradient boosting
    hgb = lambda g: HistGradientBoostingClassifier(max_leaf_nodes=g, learning_rate=0.1, max_iter=1000,
                                                   early_stopping=True, validation_fraction=0.1,
                                                   n_iter_no_change=20, random_state=SEED)
    leaves, sc = _cv_pick(hgb, (15, 31, 63), X, y, folds)
    tuning["hist_gradient_boosting_max_leaf_nodes"] = {"chosen": leaves, "cv_logloss": sc}
    mdl, secs = timed_fit(hgb(leaves))
    rows.append({"model": "Gradient-boosted trees", "setting": f"{leaves} leaves, {mdl.n_iter_} trees",
                 **test_metrics(yte, mdl.predict_proba(Xte)[:, 1]), "fit_seconds": secs})
    # random forest
    rf = lambda g: RandomForestClassifier(n_estimators=300, min_samples_leaf=g, max_features="sqrt",
                                          random_state=SEED, n_jobs=1)
    leaf, sc = _cv_pick(rf, (1, 5), X, y, folds)
    tuning["random_forest_min_samples_leaf"] = {"chosen": leaf, "cv_logloss": sc}
    mdl, secs = timed_fit(rf(leaf))
    rows.append({"model": "Random forest", "setting": f"300 trees, leaf {leaf}",
                 **test_metrics(yte, mdl.predict_proba(Xte)[:, 1]), "fit_seconds": secs})
    return pd.DataFrame(rows), tuning


# ----------------------------------------------------------------------------- the summary grid
def summarise(method: str, spec: cs.LogRegSpec, X, y, m: int, rng) -> cs.Summary:
    if method == "uniform":
        return cs.uniform(X.shape[0], m, rng)
    if method == "leverage":
        return cs.leverage(X, m, rng, spec.C)
    if method == "coreset":
        return cs.coreset(spec, X, y, m, rng, N_ROUGH, ROUGH_SIZE)
    if method == "ours":
        return cs.sensitivity_pps(spec, X, y, m, rng, N_ROUGH, ROUGH_SIZE)
    raise ValueError(method)


def time_full(spec, X, y, k: int = 5) -> tuple[np.ndarray, list[float]]:
    cs.fit(spec, X, y)                                   # warm-up
    times = []
    for _ in range(k):
        t0 = time.perf_counter()
        theta = cs.fit(spec, X, y)
        times.append(time.perf_counter() - t0)
    return theta, times


def hessian(theta, X, y, C) -> np.ndarray:
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    p = 1.0 / (1.0 + np.exp(-cs.margins(theta, X)))
    H = (Z * (p * (1 - p))[:, None]).T @ Z
    H[np.arange(X.shape[1]), np.arange(X.shape[1])] += 1.0 / C
    return H


def influence_terms(theta, X, y, C) -> np.ndarray:
    """a_i = g_i^T H^-1 g_i, with g_i the gradient of f_i at the optimum (first-order theory)."""
    n, d = X.shape
    Z = np.hstack([X, np.ones((n, 1))])
    p = 1.0 / (1.0 + np.exp(-cs.margins(theta, X)))
    G = (p - y)[:, None] * Z
    G[:, :d] += theta[:-1] / (C * n)
    Hinv = np.linalg.inv(hessian(theta, X, y, C))
    return np.einsum("ij,jk,ik->i", G, Hinv, G)


def predicted_gap(method: str, summary: cs.Summary, a: np.ndarray, opt: float) -> float:
    """First-order prediction of the training gap for one summary's sampling design."""
    n, m = len(a), summary.draws
    if method == "uniform":                              # without replacement: factor (1 - m/n)
        return float(0.5 * (n / m) * (1 - m / n) * n / (n - 1) * a.sum() / opt)
    if method == "ours":                                 # Poisson approximation to PPS
        pi = summary.info["pi"]
        return float(0.5 * np.sum(a * (1 / pi - 1)) / opt)
    p = summary.info["p"]                                # i.i.d. draws
    return float(0.5 * np.sum(a / p) / (m * opt))


def run_grid(spec, X, y, Xte, yte, theta_full, opt, H, a, sizes=SIZES, reps=REPS, methods=METHODS):
    """Every (size, repetition, method); methods interleaved so timing drift affects all alike."""
    n = X.shape[0]
    f_full_train = opt / n
    norm_full = np.linalg.norm(theta_full)
    records, sens_examples = [], {}
    for k, m in enumerate(sizes):
        for r in range(reps):
            for method in methods:
                s = summarise(method, spec, X, y, m, run_rng(method, k, r))
                t0 = time.perf_counter()
                theta = cs.fit(spec, X[s.idx], y[s.idx], s.weights)
                t_train = time.perf_counter() - t0
                prob = 1.0 / (1.0 + np.exp(-cs.margins(theta, Xte)))
                diff = theta - theta_full
                rec = {"method": method, "m": m, "rep": r, "distinct_rows": len(s.idx),
                       "weight_sum": float(s.weights.sum()), "build_seconds": s.build_seconds,
                       "train_seconds": t_train, **test_metrics(yte, prob),
                       "train_gap": cs.objective(theta, X, y, spec.C) / opt - 1.0,
                       "test_gap": abs(cs.mean_f(theta, Xte, yte, spec.C, n) / f_full_train - 1.0),
                       "param_diff": float(np.linalg.norm(diff) / norm_full),
                       "quad_gap": float(0.5 * diff @ H @ diff / opt),
                       "predicted_gap": predicted_gap(method, s, a, opt)}
                if method in ("coreset", "ours"):
                    alphas = s.info["rough_F"] / opt
                    rec.update({"S": s.info["S"], "alpha_max": float(alphas.max()),
                                "alpha_min": float(alphas.min())})
                    if r == 0 and k == 0:
                        sens_examples[method] = s.info["s"]
                records.append(rec)
    return pd.DataFrame(records), sens_examples


def aggregate(runs: pd.DataFrame, cols=("accuracy", "f1", "macro_f1", "auc", "logloss", "train_gap", "test_gap",
                                         "param_diff", "build_seconds", "train_seconds", "distinct_rows",
                                         "predicted_gap", "quad_gap")) -> pd.DataFrame:
    g = runs.groupby(["method", "m"])
    out = {}
    for c in cols:
        out[(c, "median")] = g[c].median()
        out[(c, "min")] = g[c].min()
        out[(c, "max")] = g[c].max()
    runs = runs.assign(total_seconds=runs.build_seconds + runs.train_seconds)
    g = runs.groupby(["method", "m"])
    out[("total_seconds", "median")] = g["total_seconds"].median()
    out[("total_seconds", "min")] = g["total_seconds"].min()
    out[("total_seconds", "max")] = g["total_seconds"].max()
    return pd.DataFrame(out)


def loglog_slope(m, values, m_min: int = 2000) -> dict:
    """Least-squares slope of log(value) on log(m) over sizes >= m_min, with a 95% interval.

    The default starts at 2,000 rows (about 10 per parameter): below that the summary model is far
    from x* and the first-order (quadratic) picture does not hold yet.
    """
    m = np.asarray(m, float)
    v = np.asarray(values, float)
    keep = (m >= m_min) & (v > 0)
    x, z = np.log(m[keep]), np.log(v[keep])
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, z, rcond=None)
    dof = len(x) - 2
    s2 = float(np.sum((z - A @ coef) ** 2) / dof) if dof > 0 else np.nan
    se = float(np.sqrt(s2 / np.sum((x - x.mean()) ** 2))) if dof > 0 else np.nan
    from scipy import stats
    half = float(stats.t.ppf(0.975, dof) * se) if dof > 0 else np.nan
    return {"slope": float(coef[0]), "ci_low": float(coef[0] - half), "ci_high": float(coef[0] + half),
            "sizes_used": int(keep.sum())}


# ----------------------------------------------------------------------------- choosing the summary size
def choose_size(spec, X, y, folds, methods=("ours", "uniform"), sizes=SIZES, tolerance_pp: float = 0.5,
                reps: int = REPS):
    """Pick the summary size on the training set only (grouped folds), never on the test set.

    In each fold the full fold-model and `reps` summaries per (method, size), each with a new seed,
    are fitted on the fold's training part and scored on its validation part. The chosen size is the
    smallest one whose median drop in validation accuracy (over folds and repetitions) is within
    `tolerance_pp` percentage points of the fold model.
    """
    rows = []
    for f, (a, b) in enumerate(folds):
        Xa, ya, Xb, yb = X[a], y[a], X[b], y[b]
        th_full = cs.fit(spec, Xa, ya)
        acc_full = accuracy_score(yb, cs.margins(th_full, Xb) > 0)
        for k, m in enumerate(sizes):
            for method in methods:
                for r in range(reps):
                    rng = np.random.default_rng([SEED, 100 + METHOD_CODE[method], k, f, r])
                    s = summarise(method, spec, Xa, ya, m, rng)
                    th = cs.fit(spec, Xa[s.idx], ya[s.idx], s.weights)
                    acc = accuracy_score(yb, cs.margins(th, Xb) > 0)
                    rows.append({"fold": f, "rep": r, "method": method, "m": m, "val_accuracy": acc,
                                 "fold_full_accuracy": acc_full, "drop_pp": 100 * (acc_full - acc)})
    table = pd.DataFrame(rows)
    med = table.groupby(["method", "m"])["drop_pp"].median().unstack(0)
    chosen = {meth: int(next((m for m in sizes if med.loc[m, meth] <= tolerance_pp), sizes[-1])) for meth in methods}
    return chosen, table, med
