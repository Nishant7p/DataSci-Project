"""The end-term outputs must follow the guidelines' protocol (run notebooks/endterm_scalable_training.ipynb first)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "endterm" / "tables"
FIGS = ROOT / "outputs" / "endterm" / "figures"

pytestmark = pytest.mark.skipif(not (TABLES / "endterm_results.json").exists(),
                                reason="run notebooks/endterm_scalable_training.ipynb first")


@pytest.fixture(scope="module")
def res():
    return json.loads((TABLES / "endterm_results.json").read_text())


@pytest.fixture(scope="module")
def runs():
    return pd.read_csv(TABLES / "grid_runs.csv")


def test_one_split_by_host_80_20_stratified():
    a = pd.read_csv(TABLES / "split_assignment.csv.gz")
    hosts = a.groupby("host_id")["split"].nunique()
    assert (hosts == 1).all()                                   # no host on both sides
    share = (a.split == "test").mean()
    assert 0.19 < share < 0.21
    s = json.loads((TABLES / "split.json").read_text())
    assert abs(s["below_bar_share_train"] - s["below_bar_share_test"]) < 0.01


def test_size_after_encoding_clears_the_floor(res):
    f = res["features"]
    assert f["rows_total"] * f["d"] >= 3_000_000
    assert "host_is_superhost" in f["leaky_dropped"] and "review_scores_rating" in f["leaky_dropped"]


def test_five_repetitions_at_every_size_with_uniform_beside_every_method(runs):
    counts = runs.groupby(["method", "m"]).size()
    assert (counts == 5).all()
    sizes = sorted(runs.m.unique())
    assert len(sizes) >= 5
    for meth in runs.method.unique():
        assert sorted(runs[runs.method == meth].m.unique()) == sizes
    assert "uniform" in runs.method.unique()


def test_summaries_are_weighted_and_sized_correctly(runs, res):
    n = res["features"]["n_train"]
    u = runs[runs.method == "uniform"]
    assert np.allclose(u.weight_sum, n) and (u.distinct_rows == u.m).all()
    o = runs[runs.method == "ours"]
    assert (o.distinct_rows == o.m).all()                       # no repeated rows
    iid = runs[runs.method.isin(["coreset", "leverage"])]
    assert (iid.distinct_rows <= iid.m).all()
    # importance weights are unbiased for n: the median run per size is close, every run is in range
    for part in (o, iid):
        med = part.groupby(["method", "m"]).weight_sum.median() / n
        assert np.allclose(med, 1, atol=0.08)
        assert np.allclose(part.weight_sum / n, 1, atol=0.35)


def test_full_model_is_the_optimum(runs, res):
    assert res["full"]["grad_norm_over_opt"] < 1e-6
    assert (runs.train_gap > -1e-9).all()                       # nothing beats opt on the training loss


def test_coreset_quantities_are_in_range(runs):
    c = runs[runs.method.isin(["coreset", "ours"])]
    assert ((c.S >= 2 - 1e-9) & (c.S <= 6 + 1e-9)).all()        # 1 + 1 <= S <= 5 + 1
    assert (c.alpha_min >= 1 - 1e-9).all()                      # a rough model cannot beat opt


def test_all_required_figures_exist():
    for name in ["plot1_test_accuracy", "plot1_test_accuracy_f1", "plot2_time", "coreset_sensitivity_histogram", "plot3_train_gap",
                 "plot4_test_gap", "plot5_param_diff"]:
        assert (FIGS / f"{name}.png").exists() and (FIGS / f"{name}.pdf").exists()
