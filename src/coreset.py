"""The model, its exact training objective, and the row-summarising methods for the end-term.

Model: L2-regularised logistic regression, fitted by scikit-learn with one fixed set of settings
(`LogRegSpec`) on the full training set and on every summary. With per-row weights w_i, the
objective it minimises is

    F(P, w, theta) = sum_i w_i * l_i(theta) + ||coef||^2 / (2C),

where l_i is row i's log-loss and the intercept is not penalised. To speak of per-point
losses f_i, the regulariser is shared equally among the n training rows:
f_i = l_i + ||coef||^2 / (2Cn), so that F(P, 1, theta) = sum_i f_i(theta).

Summaries (each returns row positions and weights):
* uniform: m rows without replacement, weight n/m each (the required baseline);
* leverage: m i.i.d. draws with p_i proportional to sqrt(ridge leverage of [X, 1]) + 1/n;
* coreset: the course's sensitivity sampling. Five rough models fitted on small uniform samples,
  s_i = max_t f_i(x_t)/F(x_t) + 1/n, then m i.i.d. draws with p_i = s_i/S.
Draws with replacement carry weight 1/(m p_i) each; repeated rows are merged by adding weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression


# ----------------------------------------------------------------------------- model and objective
@dataclass(frozen=True)
class LogRegSpec:
    """One set of settings for every fit (full data, summaries and rough models)."""
    C: float
    solver: str = "newton-cholesky"
    tol: float = 1e-8
    max_iter: int = 200

    def model(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, solver=self.solver, tol=self.tol, max_iter=self.max_iter)


def fit(spec: LogRegSpec, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Fit and return theta = (coef..., intercept)."""
    clf = spec.model().fit(X, y, sample_weight=w)
    return np.r_[clf.coef_.ravel(), clf.intercept_]


def margins(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ theta[:-1] + theta[-1]


def point_logloss(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(1 + e^z) - y z, the log-loss of each row, computed stably."""
    z = margins(theta, X)
    return np.logaddexp(0.0, z) - y * z


def penalty(theta: np.ndarray, C: float) -> float:
    coef = theta[:-1]
    return float(coef @ coef) / (2.0 * C)


def objective(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float, w: np.ndarray | None = None) -> float:
    """F(P, w, theta) = sum_i w_i l_i + ||coef||^2/(2C)."""
    loss = point_logloss(theta, X, y)
    data = float(loss.sum()) if w is None else float(w @ loss)
    return data + penalty(theta, C)


def point_f(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float, n: int) -> np.ndarray:
    """Per-point loss f_i with the regulariser shared equally among the n training rows."""
    return point_logloss(theta, X, y) + penalty(theta, C) / n


def mean_f(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float, n_train: int) -> float:
    """Average per-point loss on any set of rows (train or test), on the same scale as F/n."""
    return float(point_f(theta, X, y, C, n_train).mean())


def gradient(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float, w: np.ndarray | None = None) -> np.ndarray:
    """Gradient of `objective`, used to check that a fit really reached the optimum."""
    z = margins(theta, X)
    r = 1.0 / (1.0 + np.exp(-z)) - y
    if w is not None:
        r = r * w
    g = np.empty_like(theta)
    g[:-1] = X.T @ r + theta[:-1] / C
    g[-1] = r.sum()
    return g


# ----------------------------------------------------------------------------- summaries
@dataclass
class Summary:
    idx: np.ndarray            # distinct row positions in the training set
    weights: np.ndarray        # weight of each distinct row
    draws: int                 # summary size m (number of draws)
    build_seconds: float       # time to choose the rows and weights
    info: dict = field(default_factory=dict)


def _iid(p: np.ndarray, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """m i.i.d. draws with probabilities p; each draw has weight 1/(m p_i); repeats are merged."""
    draws = rng.choice(len(p), size=m, replace=True, p=p)
    idx, counts = np.unique(draws, return_counts=True)
    return idx, counts / (m * p[idx])


def uniform(n: int, m: int, rng: np.random.Generator) -> Summary:
    t0 = time.perf_counter()
    idx = np.sort(rng.choice(n, size=m, replace=False))
    w = np.full(m, n / m)
    return Summary(idx, w, m, time.perf_counter() - t0)


def leverage_scores(X: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Leverage of each row of Z = [X, 1]: lev_i = z_i^T (Z^T Z)^+ z_i, summing to rank(Z).

    One-hot groups sum to the intercept column, so Z is rank-deficient; a plain QR would then add
    arbitrary directions. The pseudo-inverse through the eigenvectors of Z^T Z with eigenvalue
    above rtol * largest keeps exactly the column space of Z.
    """
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    vals, vecs = np.linalg.eigh(Z.T @ Z)
    keep = vals > rtol * vals.max()
    U = Z @ (vecs[:, keep] / np.sqrt(vals[keep]))
    return np.einsum("ij,ij->i", U, U)


def ridge_leverage_scores(X: np.ndarray, C: float) -> np.ndarray:
    """Ridge leverage of each row of Z = [X, 1]: z_i^T (Z^T Z + D)^-1 z_i, D = 1/C on the coefficients
    (the model's own penalty) and 0 on the intercept. The penalty makes the matrix invertible even
    though the one-hot groups add up to the intercept column."""
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    G = Z.T @ Z
    G[np.arange(X.shape[1]), np.arange(X.shape[1])] += 1.0 / C
    L = np.linalg.cholesky(G)
    U = np.linalg.solve(L, Z.T)                   # column i is u_i, with ||u_i||^2 = z_i^T G^-1 z_i
    return np.einsum("ij,ij->j", U, U)


def leverage(X: np.ndarray, m: int, rng: np.random.Generator, C: float) -> Summary:
    """Root-leverage sampling for logistic regression: s_i = sqrt(ridge leverage_i) + 1/n, as in the
    experiments of Munteanu et al. (2018) and the sensitivity bound of Shit et al. (2025);
    m i.i.d. draws with p_i = s_i / sum(s)."""
    t0 = time.perf_counter()
    lev = ridge_leverage_scores(X, C)
    s = np.sqrt(lev) + 1.0 / len(lev)
    p = s / s.sum()
    idx, w = _iid(p, m, rng)
    return Summary(idx, w, m, time.perf_counter() - t0, {"p": p})


def sensitivities(spec: LogRegSpec, X: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                  n_rough: int = 5, rough_size: int = 1000) -> dict:
    """Course recipe: s_i = max_t [ f_i(x_t) / F(P, x_t) + 1/n ] over n_rough rough models.

    Each rough model is the same logistic regression fitted on its own uniform sample of
    `rough_size` rows (weight n/rough_size, so its regulariser balance matches the full fit).
    """
    n = X.shape[0]
    ratios = np.empty((n_rough, n))
    thetas, F_rough = [], []
    for t in range(n_rough):
        sub = rng.choice(n, size=rough_size, replace=False)
        theta = fit(spec, X[sub], y[sub], np.full(rough_size, n / rough_size))
        f = point_f(theta, X, y, spec.C, n)
        F = f.sum()
        ratios[t] = f / F
        thetas.append(theta)
        F_rough.append(F)
    s = ratios.max(axis=0) + 1.0 / n
    return {"s": s, "S": float(s.sum()), "rough_thetas": thetas, "rough_F": np.array(F_rough)}


def coreset(spec: LogRegSpec, X: np.ndarray, y: np.ndarray, m: int, rng: np.random.Generator,
            n_rough: int = 5, rough_size: int = 1000) -> Summary:
    """The course's coreset: sensitivities, then m i.i.d. draws with p_i = s_i/S."""
    t0 = time.perf_counter()
    sens = sensitivities(spec, X, y, rng, n_rough, rough_size)
    p = sens["s"] / sens["S"]
    idx, w = _iid(p, m, rng)
    build = time.perf_counter() - t0
    return Summary(idx, w, m, build, {**sens, "p": p})


def inclusion_probabilities(p: np.ndarray, m: int) -> np.ndarray:
    """pi_i = min(1, c p_i) with sum(pi) = m: rows whose share would exceed 1 are taken for sure
    and the rest of the budget is spread over the others in proportion to p."""
    pi = m * p
    certain = np.zeros(len(p), dtype=bool)
    while (pi > 1.0).any():
        certain |= pi >= 1.0
        rest = m - certain.sum()
        pi = np.where(certain, 1.0, rest * p / p[~certain].sum())
    return pi


def systematic_pps(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic sampling with inclusion probabilities pi (Madow 1949): exactly sum(pi) distinct rows.

    Rows are put in random order, laid end to end on [0, m) with lengths pi_i, and the points
    u, u+1, ..., u+m-1 (u uniform on [0, 1)) pick the rows they land in. No row is picked twice
    because no length exceeds 1.
    """
    m = int(round(pi.sum()))
    order = rng.permutation(len(pi))
    edges = np.cumsum(pi[order])
    edges *= m / edges[-1]                       # remove rounding drift so the last edge is m
    hits = np.searchsorted(edges, rng.uniform() + np.arange(m), side="right")
    return np.sort(order[np.minimum(hits, len(pi) - 1)])


def sensitivity_pps(spec: LogRegSpec, X: np.ndarray, y: np.ndarray, m: int, rng: np.random.Generator,
                    n_rough: int = 5, rough_size: int = 1000) -> Summary:
    """Our method: the same sensitivities, drawn without replacement (systematic PPS) and weighted
    by 1/pi_i (Horvitz-Thompson), so no part of the budget is spent on repeated rows."""
    t0 = time.perf_counter()
    sens = sensitivities(spec, X, y, rng, n_rough, rough_size)
    pi = inclusion_probabilities(sens["s"] / sens["S"], m)
    idx = systematic_pps(pi, rng)
    w = 1.0 / pi[idx]
    build = time.perf_counter() - t0
    return Summary(idx, w, m, build, {**sens, "pi": pi})
