import json

import numpy as np
import pytest

from abtest.data import load
from abtest.fixture import make_fixture
from abtest.uplift import ipw_value, uplift_curve


@pytest.fixture(scope="session")
def results(tmp_path_factory):
    from abtest.run import run
    base = tmp_path_factory.mktemp("run")
    path = base / "fixture.csv"
    make_fixture(24000, seed=0).to_csv(path, index=False)
    run(path, base / "reports")
    return base / "reports"


def test_loader_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    make_fixture(100).drop(columns="spend").to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load(path)


def test_recovers_planted_visit_lift(results):
    res = json.loads((results / "results.json").read_text())
    eff = {(e["arm"], e["metric"]): e for e in res["effects"]}
    mens = eff[("Mens E-Mail", "visit")]
    # the fixture plants +0.08 * (0.5 + mens) => about +0.084 on average
    assert mens["ci_low"] < 0.084 < mens["ci_high"]
    assert res["srm"]["p_value"] > 0.001
    assert res["max_abs_smd"] < 0.1


def test_report_and_figures_written(results):
    assert (results / "report.md").exists()
    assert len(list((results / "figures").glob("*.png"))) == 5


def test_ipw_value_equals_arm_mean_for_fixed_policy():
    rng = np.random.default_rng(0)
    arm = rng.choice(["a", "b", "c"], 30000)
    y = rng.exponential(1.0, 30000) + (arm == "b")
    v = ipw_value(arm, y, np.full(30000, "b", dtype=object), {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}).mean()
    assert v == pytest.approx(y[arm == "b"].mean(), rel=0.03)


def test_uplift_curve_endpoints():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 5000).astype(bool)
    y = rng.normal(size=5000) + 0.5 * t
    c = uplift_curve(y, t, rng.normal(size=5000))
    assert c["incremental_per_customer"].iloc[0] == 0
    # at 100% targeted the curve equals the overall difference in means
    assert c["incremental_per_customer"].iloc[-1] == pytest.approx(y[t].mean() - y[~t].mean(), rel=1e-9)
