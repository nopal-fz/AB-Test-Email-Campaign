"""reports/report.md and figures from a finished run."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# reference palette, light surface: slot 1 blue, slot 2 orange, slot 3 green; neutral inks
ARM_COLORS = {"Mens E-Mail": "#257de0", "Womens E-Mail": "#f47230"}
POLICY_COLOR = "#257de0"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, xlabel="", ylabel=""):
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _dot_whisker(ax, y, est, lo, hi, color, label=None):
    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
    ax.plot([est], [y], marker="o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=2,
            label=label, linestyle="none")


def plot_effects(effects: pd.DataFrame, path):
    metrics = ["visit", "conversion", "spend"]
    names = {"visit": "Visit rate", "conversion": "Conversion rate", "spend": "Spend per customer"}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, m in enumerate(metrics):
        for j, (arm, color) in enumerate(ARM_COLORS.items()):
            r = effects[(effects.metric == m) & (effects.arm == arm)].iloc[0]
            base = r["mean_control"]
            y = len(metrics) - 1 - i + (0.15 if j == 0 else -0.15)
            _dot_whisker(ax, y, 100 * r["diff"] / base, 100 * r["ci_low"] / base, 100 * r["ci_high"] / base,
                         color, arm if i == 0 else None)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([names[m] for m in metrics[::-1]])
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK)
    ax.set_title("Lift vs no e-mail, with 95% CI", color=INK, loc="left", pad=26)
    _style(ax, "Relative lift (%)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_variance(variance: pd.DataFrame, path):
    methods = list(dict.fromkeys(variance["method"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, (arm, color) in enumerate(ARM_COLORS.items()):
        for i, mth in enumerate(methods):
            r = variance[(variance.arm == arm) & (variance.method == mth)].iloc[0]
            y = len(methods) - 1 - i + (0.15 if j == 0 else -0.15)
            _dot_whisker(ax, y, r["diff"], r["ci_low"], r["ci_high"], color, arm if i == 0 else None)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods[::-1])
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK)
    ax.set_title("Spend effect by estimation method ($ per customer, 95% CI)", color=INK, loc="left", fontsize=10.5, pad=26)
    _style(ax, "Difference in spend per customer ($)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_segments(hte: pd.DataFrame, path, segments: list):
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(segments) + 1.3))
    for i, seg in enumerate(segments):
        for j, (arm, color) in enumerate(ARM_COLORS.items()):
            r = hte[(hte.segment == seg) & (hte.arm == arm)].iloc[0]
            y = len(segments) - 1 - i + (0.15 if j == 0 else -0.15)
            _dot_whisker(ax, y, r["effect"], r["ci_low"], r["ci_high"], color, arm if i == 0 else None)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(segments)))
    ax.set_yticklabels([s.replace("_", " ") for s in segments[::-1]])
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK)
    ax.set_title("Spend effect by segment ($ per customer, 95% CI)", color=INK, loc="left", pad=26)
    _style(ax, "Difference in spend per customer ($)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_uplift(curves: dict, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for arm, c in curves.items():
        color = ARM_COLORS[arm]
        ax.plot(c["share_targeted"] * 100, c["incremental_per_customer"], color=color, linewidth=2, label=arm)
        end = c["incremental_per_customer"].iloc[-1]
        ax.plot([0, 100], [0, end], color=color, linewidth=1, linestyle=":")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Uplift curve: incremental spend if only the top x% get the e-mail", color=INK, loc="left",
                 fontsize=10.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}"))
    _style(ax, "Customers targeted, ranked by predicted uplift (%)", "Incremental spend per customer")
    _save(fig, path)


def plot_policies(policy: pd.DataFrame, path):
    p = policy[policy.policy != "No e-mail"].sort_values("gain_vs_no_email")
    fig, ax = plt.subplots(figsize=(6.4, 0.6 * len(p) + 1.2))
    for i, r in enumerate(p.itertuples()):
        _dot_whisker(ax, i, r.gain_vs_no_email, r.gain_ci_low, r.gain_ci_high, POLICY_COLOR)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(p)))
    ax.set_yticklabels(p["policy"])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax.set_title("Profit gain vs no e-mail, 95% CI", color=INK, loc="left", fontsize=10.5)
    _style(ax, "Profit per customer ($)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def pct(v, digits=1):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}%}"


def usd(v, digits=3):
    return f"${v:,.{digits}f}"


def pval(v):
    return "<0.0001" if v < 1e-4 else f"{v:.4f}"


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(r: dict, report_dir: Path) -> Path:
    fig = report_dir / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    cfg, df = r["cfg"], r["df"]
    exp, dec = cfg["experiment"], cfg["decision"]
    profile_segments = ["bought_mens_only", "bought_womens_only", "bought_both"]
    plot_effects(r["effects"], fig / "effects.png")
    plot_variance(r["variance"], fig / "variance.png")
    plot_segments(r["hte"]["spend"], fig / "segments.png", profile_segments)
    plot_uplift(r["curves"], fig / "uplift.png")
    plot_policies(r["policy"], fig / "policies.png")

    arm_sum = r["summaries"]["arm_summary"].copy()
    arm_sum = pd.DataFrame({
        "arm": arm_sum["arm"], "customers": arm_sum["customers"].map("{:,}".format),
        "visit rate": arm_sum["visit_rate"].map(pct), "conversion rate": arm_sum["conversion_rate"].map(lambda v: pct(v, 2)),
        "spend / customer": arm_sum["spend_per_customer"].map(usd), "spend / buyer": arm_sum["spend_per_buyer"].map(lambda v: usd(v, 2)),
        "pre-period spend (mean)": arm_sum["history_mean"].map(lambda v: usd(v, 2)),
    })
    prof = r["summaries"]["profile_summary"]
    prof = pd.DataFrame({
        "bought last year": prof["purchase_profile"], "arm": prof["arm"], "customers": prof["customers"].map("{:,}".format),
        "visit rate": prof["visit_rate"].map(pct), "conversion rate": prof["conversion_rate"].map(lambda v: pct(v, 2)),
        "spend / customer": prof["spend_per_customer"].map(usd),
    })

    srm = r["srm"]
    srm_tab = pd.DataFrame({"arm": srm["arms"], "observed": [f"{v:,}" for v in srm["observed"]],
                            "expected": [f"{v:,.0f}" for v in srm["expected"]]})
    bal = r["balance"].assign(abs_smd=lambda d: d.smd.abs()).sort_values("abs_smd", ascending=False).head(6)
    bal_tab = pd.DataFrame({"arm": bal["arm"], "covariate": bal["covariate"], "mean in arm": bal["mean_arm"].round(3),
                            "mean in control": bal["mean_control"].round(3), "SMD": bal["smd"].round(4)})

    mde = r["mde"]
    mde_tab = pd.DataFrame({"metric": mde["metric"],
                            "control": [pct(v, 2) if m != "spend" else usd(v) for m, v in zip(mde.metric, mde.control_mean)],
                            "MDE (absolute)": [f"{v * 100:.2f} pts" if m != "spend" else usd(v) for m, v in zip(mde.metric, mde.mde_absolute)],
                            "MDE (relative)": mde["mde_relative"].map(pct)})

    eff = r["effects"]

    def fmt_diff(m, v):
        return f"{v * 100:+.2f} pts" if m != "spend" else f"{'+' if v >= 0 else '-'}${abs(v):.3f}"

    eff_tab = pd.DataFrame({
        "arm": eff["arm"], "metric": eff["metric"],
        "control": [pct(v, 2) if m != "spend" else usd(v) for m, v in zip(eff.metric, eff.mean_control)],
        "treatment": [pct(v, 2) if m != "spend" else usd(v) for m, v in zip(eff.metric, eff.mean_treatment)],
        "difference": [fmt_diff(m, v) for m, v in zip(eff.metric, eff["diff"])],
        "95% CI": [f"{fmt_diff(m, lo)} to {fmt_diff(m, hi)}" for m, lo, hi in zip(eff.metric, eff.ci_low, eff.ci_high)],
        "relative lift": eff["relative_lift"].map(pct),
        "p": eff["p_value"].map(pval), "p (Holm)": eff["p_holm"].map(pval),
    })
    spend_boot = eff[eff.metric == "spend"]
    boot_lines = [f"- {a}: Welch CI {usd(lo)} to {usd(hi)}, bootstrap CI {usd(blo)} to {usd(bhi)}"
                  for a, lo, hi, blo, bhi in zip(spend_boot.arm, spend_boot.ci_low, spend_boot.ci_high,
                                                 spend_boot.boot_ci_low, spend_boot.boot_ci_high)]

    var = r["variance"]
    var_tab = pd.DataFrame({"arm": var["arm"], "method": var["method"], "effect": var["diff"].map(usd),
                            "95% CI": [f"{usd(a)} to {usd(b)}" for a, b in zip(var.ci_low, var.ci_high)],
                            "CI width vs unadjusted": var["ci_width_vs_unadjusted"].map(lambda v: pct(v, 1)),
                            "p": var["p_value"].map(pval)})
    cu = var[var.method.str.startswith("CUPED")]

    def hte_tab(h, metric):
        f = (lambda v: f"{v * 100:+.2f} pts") if metric == "visit" else (lambda v: f"{'+' if v >= 0 else '-'}${abs(v):.3f}")
        return table(pd.DataFrame({"segment": h["segment"].str.replace("_", " "), "arm": h["arm"],
                                   "customers (arm + control)": h["customers"].map("{:,}".format),
                                   "effect": h["effect"].map(f),
                                   "95% CI": [f"{f(a)} to {f(b)}" for a, b in zip(h.ci_low, h.ci_high)],
                                   "interaction p": h["interaction_p"].map(pval)}))

    pol = r["policy"]
    pol_tab = pd.DataFrame({"policy": pol["policy"], "share e-mailed": pol["share_emailed"].map(lambda v: pct(v, 0)),
                            "spend / customer": pol["spend_per_customer"].map(usd),
                            "profit gain / customer vs no e-mail": pol["gain_vs_no_email"].map(usd),
                            "95% CI": [f"{usd(a)} to {usd(b)}" for a, b in zip(pol.gain_ci_low, pol.gain_ci_high)]})
    mix = ", ".join(f"{k} {v:.0%}" for k, v in sorted(r["model_mix"].items(), key=lambda kv: -kv[1]))
    sens = r["sensitivity"].copy()
    sens_tab = sens[["gross_margin", "cost_per_email", "best_policy"]].copy()
    sens_tab["gross_margin"] = sens_tab["gross_margin"].map(lambda v: pct(v, 0))
    sens_tab["cost_per_email"] = sens_tab["cost_per_email"].map(lambda v: usd(v, 2))
    for col in [c for c in sens.columns if c not in ("gross_margin", "cost_per_email", "best_policy", "No e-mail")]:
        sens_tab[col] = sens[col].map(usd)

    lines = [
        "# Experiment report: Hillstrom e-mail test",
        "",
        f"Generated by `python -m abtest.run` (commit `{r['git_sha']}`) on the original MineThatData file "
        f"({len(df):,} customers, checksum verified).",
        "",
        "## 1. Is the experiment valid?",
        "",
        f"Sample ratio mismatch test against the designed 1/3 split: chi-square {srm['chi2']:.2f}, "
        f"p = {srm['p_value']:.3f}.",
        "",
        table(srm_tab),
        "",
        f"Covariate balance (standardized mean difference vs control, all pre-treatment covariates): largest "
        f"|SMD| = {r['balance']['smd'].abs().max():.4f}. The six largest:",
        "",
        table(bal_tab),
        "",
        "## 2. What the arms look like (DuckDB SQL)",
        "",
        table(arm_sum),
        "",
        f"{(df['spend'] == 0).mean():.1%} of customers spent nothing in the two weeks.",
        "",
        "## 3. How small an effect could this test detect?",
        "",
        f"Minimum detectable effect at alpha {exp['alpha']}, power {exp['power']:.0%}, "
        f"{r['srm']['observed'][0]:,} customers per arm:",
        "",
        table(mde_tab),
        "",
        "## 4. Effects of each e-mail vs no e-mail",
        "",
        "Welch t-test per arm and metric; Holm correction across all six tests.",
        "",
        table(eff_tab),
        "",
        "![Effects](figures/effects.png)",
        "",
        "Spend is 99% zeros with a long right tail, so its CI is checked with a percentile bootstrap (2,000 resamples):",
        "",
        *boot_lines,
        "",
        "## 5. Variance reduction on spend",
        "",
        f"CUPED with `{exp['cuped_covariate']}` (pre-period spend): correlation with 2-week spend "
        + ", ".join(f"{a} vs control {c:.3f}" for a, c in zip(cu.arm, cu["corr"])) + "; variance reduction "
        + ", ".join(f"{v:.2%}" for v in cu["variance_reduction"]) + ". "
        "Regression adjustment uses every pre-treatment covariate (Lin 2013, HC2 standard errors).",
        "",
        table(var_tab),
        "",
        "![Variance reduction](figures/variance.png)",
        "",
        "## 6. Who responds: pre-defined segments",
        "",
        "Effects inside each segment; `interaction p` tests whether the effect inside differs from outside. "
        "Segments were fixed in `config.yaml` before the run; treat anything else as exploratory.",
        "",
        "### Spend per customer",
        "",
        hte_tab(r["hte"]["spend"], "spend"),
        "",
        "![Segments](figures/segments.png)",
        "",
        "### Visit rate",
        "",
        hte_tab(r["hte"]["visit"], "visit"),
        "",
        "Raw outcomes by arm and purchase profile:",
        "",
        table(prof),
        "",
        "## 7. Targeting: who should get which e-mail",
        "",
        f"Cross-fitted T-learner ({cfg['uplift']['folds']} folds, one gradient-boosting model per arm predicting spend). "
        "Every prediction comes from models that never saw that customer.",
        "",
        "![Uplift](figures/uplift.png)",
        "",
        f"Policies are valued by inverse propensity weighting on the randomized data, with gross margin "
        f"{dec['gross_margin']:.0%} on spend and ${dec['cost_per_email']:.2f} per e-mail sent. CIs from "
        f"{cfg['uplift']['bootstrap']:,} bootstrap resamples of customers.",
        "",
        table(pol_tab),
        "",
        f"The uplift model sends: {mix}.",
        "",
        "![Policies](figures/policies.png)",
        "",
        "### Sensitivity to the economics",
        "",
        "Profit gain per customer vs no e-mail; the model's choices are recomputed for every combination.",
        "",
        table(sens_tab),
        "",
    ]
    path = report_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
