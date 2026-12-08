import numpy as np
import pandas as pd
import pytest

from src import coreset as cs
from src.endterm_data import split_train_test
from src.scaling import loglog_slope

RNG = np.random.default_rng(0)


def _data(n=3000, d=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    beta = rng.normal(size=d)
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ beta) * 0.7))).astype(float)
    return X, y


def test_objective_is_what_sklearn_minimises():
    X, y = _data()
    spec = cs.LogRegSpec(C=0.05)
    theta = cs.fit(spec, X, y)
    g = cs.gradient(theta, X, y, spec.C)
    assert np.linalg.norm(g) < 1e-4 * cs.objective(theta, X, y, spec.C)
    # with weights: sum_i w_i l_i + ||coef||^2/(2C), C not rescaled by the weights
    w = np.random.default_rng(1).uniform(1, 30, len(y))
    theta_w = cs.fit(spec, X, y, w)
    assert np.linalg.norm(cs.gradient(theta_w, X, y, spec.C, w)) < 1e-4 * cs.objective(theta_w, X, y, spec.C, w)


def test_point_losses_add_up_to_the_objective():
    X, y = _data()
    theta = cs.fit(cs.LogRegSpec(C=0.1), X, y)
    f = cs.point_f(theta, X, y, 0.1, len(y))
    assert np.isclose(f.sum(), cs.objective(theta, X, y, 0.1))


def test_iid_weights_are_unbiased():
    n, m = 500, 200
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(n))
    f = rng.gamma(2.0, size=n)
    est = []
    for _ in range(4000):
        idx, w = cs._iid(p, m, rng)
        est.append(w @ f[idx])
    assert abs(np.mean(est) / f.sum() - 1) < 0.01


def test_uniform_weights_sum_to_n():
    s = cs.uniform(1000, 250, np.random.default_rng(3))
    assert len(np.unique(s.idx)) == 250 and np.isclose(s.weights.sum(), 1000)


def test_inclusion_probabilities_and_systematic_pps():
    n, m = 400, 120
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.full(n, 0.3))            # skewed, so some rows are certain
    pi = cs.inclusion_probabilities(p, m)
    assert np.isclose(pi.sum(), m) and pi.max() <= 1 + 1e-12 and (pi == 1).any()
    free = pi < 1
    assert np.allclose(pi[free] / p[free], (pi[free] / p[free])[0])   # proportional to p
    counts = np.zeros(n)
    reps = 4000
    for _ in range(reps):
        idx = cs.systematic_pps(pi, rng)
        assert len(idx) == m and len(np.unique(idx)) == m
        counts[idx] += 1
    assert np.max(np.abs(counts / reps - pi)) < 0.035


def test_total_sensitivity_is_between_2_and_rough_plus_1():
    X, y = _data()
    sens = cs.sensitivities(cs.LogRegSpec(C=0.1), X, y, np.random.default_rng(5), n_rough=5, rough_size=300)
    assert 2 - 1e-9 <= sens["S"] <= 6 + 1e-9
    assert np.all(sens["s"] >= 1 / len(y))


def test_leverage_scores_match_the_hat_matrix_and_handle_rank_deficiency():
    X, _ = _data(n=200, d=5)
    Z = np.hstack([X, np.ones((200, 1))])
    hat = np.diag(Z @ np.linalg.pinv(Z.T @ Z) @ Z.T)
    assert np.allclose(cs.leverage_scores(X), hat)
    X_dup = np.hstack([X, X[:, :2]])               # two duplicate columns: rank stays 6
    lev = cs.leverage_scores(X_dup)
    assert np.isclose(lev.sum(), 6) and np.allclose(lev, hat)


def test_loglog_slope_recovers_a_power_law():
    m = np.array([1000, 2000, 4000, 8000, 16000])
    out = loglog_slope(m, 3.0 * m ** -1.0)
    assert np.isclose(out["slope"], -1.0)


def test_split_keeps_hosts_on_one_side_and_balances_the_target():
    rng = np.random.default_rng(6)
    hosts = rng.integers(0, 800, 4000)
    pop = pd.DataFrame({"host_id": hosts})
    y = (rng.random(4000) < 0.45).astype(int)
    tr, te = split_train_test(pop, y)
    assert not set(hosts[tr]) & set(hosts[te])
    assert 0.17 < len(te) / 4000 < 0.23
    assert abs(y[tr].mean() - y[te].mean()) < 0.03


def test_ridge_leverage_matches_the_formula_and_is_below_plain_leverage():
    X, _ = _data(n=300, d=6)
    C = 0.5
    Z = np.hstack([X, np.ones((300, 1))])
    D = np.diag(np.r_[np.full(6, 1 / C), 0.0])
    direct = np.einsum("ij,jk,ik->i", Z, np.linalg.inv(Z.T @ Z + D), Z)
    rl = cs.ridge_leverage_scores(X, C)
    assert np.allclose(rl, direct)
    assert np.all(rl <= cs.leverage_scores(X) + 1e-12) and rl.sum() < 7
