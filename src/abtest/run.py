"""Run the whole analysis and write reports/.

    python -m abtest.run --data data/hillstrom.csv
"""
import argparse
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .data import ROOT, load, load_config
from .hte import segment_effects
from .report import write_report
from .stats import (balance_table, bootstrap_diff, cuped, holm, mde_mean, mde_proportion,
                    regression_adjusted, srm_test, welch)
from .uplift import choose_arm, cross_fit_tlearner, evaluate_policies, uplift_curve

SQL_DIR = ROOT / "sql"


def sql_summaries(df: pd.DataFrame) -> dict:
    con = duckdb.connect()
    con.register("customers", df)
    out = {f.stem: con.execute(f.read_text(encoding="utf-8")).df() for f in sorted(SQL_DIR.glob("*.sql"))}
    con.close()
    return out


def run(data_path, report_dir="reports", cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    exp = cfg["experiment"]
    control, treatments, metrics, alpha = exp["control"], exp["treatments"], exp["metrics"], exp["alpha"]
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    df = load(data_path)
    arms = [control, *treatments]
    by_arm = {a: df[df["segment"] == a] for a in arms}
    print(f"{len(df):,} customers: " + ", ".join(f"{a} {len(by_arm[a]):,}" for a in arms))

    summaries = sql_summaries(df)

    # 1. validity ---------------------------------------------------------------------
    srm = srm_test({a: len(by_arm[a]) for a in arms}, exp["allocation"])
    balance = balance_table(df, "segment", exp["covariates"], control)
    print(f"SRM p = {srm['p_value']:.3f}; max |SMD| = {balance['smd'].abs().max():.3f}")

    # 2. sensitivity of the design ----------------------------------------------------------
    n_arm = len(by_arm[control])
    ctrl = by_arm[control]
    mde = []
    for m in metrics:
        if m == "spend":
            abs_mde = mde_mean(ctrl[m].std(), n_arm, alpha, exp["power"])
        else:
            abs_mde = mde_proportion(ctrl[m].mean(), n_arm, alpha, exp["power"])
        mde.append({"metric": m, "control_mean": ctrl[m].mean(), "mde_absolute": abs_mde,
                    "mde_relative": abs_mde / ctrl[m].mean()})

    # 3. effects -----------------------------------------------------------------------
    effects = []
    for arm in treatments:
        for m in metrics:
            res = welch(by_arm[arm][m], ctrl[m], alpha)
            res.update({"arm": arm, "metric": m})
            if m == "spend":
                res["boot_ci_low"], res["boot_ci_high"] = bootstrap_diff(by_arm[arm][m], ctrl[m], 2000, alpha, seed)
            effects.append(res)
    effects = pd.DataFrame(effects)
    effects["p_holm"] = holm(effects["p_value"])

    # 4. variance reduction on the primary metric ---------------------------------------------
    primary, cov = exp["primary_metric"], exp["cuped_covariate"]
    variance = []
    for arm in treatments:
        t, c = by_arm[arm], ctrl
        raw = welch(t[primary], c[primary], alpha)
        cu = cuped(t[primary].to_numpy(), c[primary].to_numpy(), t[cov].to_numpy(), c[cov].to_numpy(), alpha)
        sub = df[df["segment"].isin([arm, control])]
        ra = regression_adjusted(sub, primary, sub["segment"] == arm, exp["covariates"], alpha)
        for name, r in (("unadjusted", raw), (f"CUPED ({cov})", cu), ("regression, all covariates", ra)):
            variance.append({"arm": arm, "method": name, "diff": r["diff"], "ci_low": r["ci_low"],
                             "ci_high": r["ci_high"], "ci_width": r["ci_high"] - r["ci_low"],
                             "p_value": r["p_value"]})
        variance[-2]["corr"] = cu["corr"]
        variance[-2]["variance_reduction"] = cu["variance_reduction"]
    variance = pd.DataFrame(variance)
    for arm in treatments:
        base_w = variance.loc[(variance.arm == arm) & (variance.method == "unadjusted"), "ci_width"].iloc[0]
        variance.loc[variance.arm == arm, "ci_width_vs_unadjusted"] = variance.loc[variance.arm == arm, "ci_width"] / base_w

    # 5. who responds ------------------------------------------------------------------------
    hte = {m: segment_effects(df, cfg["segments"], treatments, control, m) for m in ("visit", "spend")}

    # 6. targeting ---------------------------------------------------------------------------
    up = cfg["uplift"]
    pred = cross_fit_tlearner(df, exp["covariates"], arms, "spend", up["folds"], seed)
    curves = {}
    for arm in treatments:
        mask = df["segment"].isin([arm, control]).to_numpy()
        score = (pred[arm] - pred[control]).to_numpy()[mask]
        curves[arm] = uplift_curve(df["spend"].to_numpy()[mask], (df["segment"] == arm).to_numpy()[mask], score)

    dec = cfg["decision"]
    propensity = {a: exp["allocation"][a] / sum(exp["allocation"].values()) for a in arms}
    n = len(df)

    def policies(margin, cost):
        return {
            "No e-mail": np.full(n, control, dtype=object),
            "Mens e-mail to everyone": np.full(n, treatments[0], dtype=object),
            "Womens e-mail to everyone": np.full(n, treatments[1], dtype=object),
            "Rule: Mens e-mail if bought mens, else Womens": np.where(df["mens"] == 1, treatments[0], treatments[1]),
            "Uplift model (T-learner)": choose_arm(pred, control, margin, cost),
        }

    policy = evaluate_policies(df, policies(dec["gross_margin"], dec["cost_per_email"]), propensity, control,
                               dec["gross_margin"], dec["cost_per_email"], up["bootstrap"], seed)
    model_choice = pd.Series(policies(dec["gross_margin"], dec["cost_per_email"])["Uplift model (T-learner)"])
    model_mix = model_choice.value_counts(normalize=True).to_dict()

    sensitivity = []
    for mg in dec["sensitivity"]["gross_margin"]:
        for cst in dec["sensitivity"]["cost_per_email"]:
            ev = evaluate_policies(df, policies(mg, cst), propensity, control, mg, cst, 200, seed)
            best = ev.sort_values("profit_per_customer", ascending=False).iloc[0]
            row = {"gross_margin": mg, "cost_per_email": cst, "best_policy": best["policy"]}
            row.update({p: v for p, v in zip(ev["policy"], ev["gain_vs_no_email"])})
            sensitivity.append(row)
    sensitivity = pd.DataFrame(sensitivity)

    results = {
        "n": len(df), "arm_sizes": {a: len(by_arm[a]) for a in arms}, "srm": srm,
        "max_abs_smd": float(balance["smd"].abs().max()),
        "mde": mde, "effects": effects.to_dict("records"), "variance_reduction": variance.to_dict("records"),
        "policies": policy.to_dict("records"), "uplift_model_mix": model_mix,
        "share_zero_spend": float((df["spend"] == 0).mean()),
        "git_sha": os.environ.get("GITHUB_SHA", "local")[:7],
    }
    (report_dir / "results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    write_report({
        "cfg": cfg, "df": df, "summaries": summaries, "srm": srm, "balance": balance, "mde": pd.DataFrame(mde),
        "effects": effects, "variance": variance, "hte": hte, "curves": curves, "policy": policy,
        "model_mix": model_mix, "sensitivity": sensitivity, "git_sha": results["git_sha"],
    }, report_dir)
    print(effects[["arm", "metric", "diff", "ci_low", "ci_high", "p_holm"]].to_string(index=False))
    print(policy[["policy", "share_emailed", "gain_vs_no_email", "gain_ci_low", "gain_ci_high"]].to_string(index=False))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hillstrom.csv")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    run(args.data, args.reports)


if __name__ == "__main__":
    main()
