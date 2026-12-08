import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from abtest.stats import (bootstrap_diff, cuped, holm, mde_proportion, regression_adjusted, srm_test,
                          welch)


def test_srm_flags_a_broken_split():
    ok = srm_test({"a": 1000, "b": 1010}, {"a": 0.5, "b": 0.5})
    bad = srm_test({"a": 1000, "b": 1200}, {"a": 0.5, "b": 0.5})
    assert ok["p_value"] > 0.5
    assert bad["p_value"] < 0.001


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 2.0, 500), rng.normal(0.7, 1.0, 800)
    res = welch(a, b)
    ref = sps.ttest_ind(a, b, equal_var=False)
    assert res["p_value"] == pytest.approx(ref.pvalue, rel=1e-6)
    assert res["ci_low"] < res["diff"] < res["ci_high"]


def test_holm_by_hand():
    # sorted p: 0.01, 0.02, 0.04 -> 0.03, 0.04, 0.04 (monotone)
    np.testing.assert_allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])


def test_mde_shrinks_with_sample_size():
    assert mde_proportion(0.1, 40000) == pytest.approx(mde_proportion(0.1, 10000) / 2)


def test_cuped_keeps_estimate_and_narrows_ci():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(0, 1, 2 * n)
    t = np.r_[np.ones(n), np.zeros(n)].astype(bool)
    y = 2 * x + 0.3 * t + rng.normal(0, 1, 2 * n)
    raw = welch(y[t], y[~t])
    adj = cuped(y[t], y[~t], x[t], x[~t])
    assert adj["diff"] == pytest.approx(0.3, abs=0.08)
    assert (adj["ci_high"] - adj["ci_low"]) < 0.6 * (raw["ci_high"] - raw["ci_low"])
    assert adj["variance_reduction"] > 0.7


def test_regression_adjustment_recovers_effect():
    rng = np.random.default_rng(2)
    n = 6000
    df = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(["a", "b"], n), "t": rng.integers(0, 2, n)})
    df["y"] = 1.5 * df["x"] + 0.5 * (df["g"] == "b") + 0.25 * df["t"] + rng.normal(0, 1, n)
    res = regression_adjusted(df, "y", df["t"] == 1, ["x", "g"])
    assert res["ci_low"] < 0.25 < res["ci_high"]


def test_bootstrap_close_to_welch():
    rng = np.random.default_rng(3)
    a, b = rng.exponential(1.2, 3000), rng.exponential(1.0, 3000)
    lo, hi = bootstrap_diff(a, b, 1000)
    w = welch(a, b)
    assert lo == pytest.approx(w["ci_low"], abs=0.03) and hi == pytest.approx(w["ci_high"], abs=0.03)
