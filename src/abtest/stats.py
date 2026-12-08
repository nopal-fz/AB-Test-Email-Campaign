"""Experiment statistics, written out so every step can be read and checked."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


# --- is the experiment valid? -------------------------------------------------------

def srm_test(counts: dict, allocation: dict) -> dict:
    """Sample Ratio Mismatch: do the arm sizes match the designed split?
    A tiny p-value (the usual alarm is p < 0.001) means assignment or logging is broken
    and the results should not be trusted until that is explained."""
    arms = list(allocation)
    observed = np.array([counts[a] for a in arms], dtype=float)
    share = np.array([allocation[a] for a in arms], dtype=float)
    expected = observed.sum() * share / share.sum()
    chi2, p = stats.chisquare(observed, expected)
    return {"arms": arms, "observed": observed.astype(int).tolist(), "expected": expected.tolist(),
            "chi2": float(chi2), "p_value": float(p)}


def balance_table(df: pd.DataFrame, arm_col: str, covariates: list, control: str) -> pd.DataFrame:
    """Standardized mean difference of every pre-treatment covariate, each arm vs control.
    Randomization should make |SMD| small; above 0.1 is the usual warning line."""
    X = pd.get_dummies(df[covariates], drop_first=False, dtype=float)
    rows = []
    c = X[df[arm_col] == control]
    for arm in [a for a in df[arm_col].unique() if a != control]:
        t = X[df[arm_col] == arm]
        for col in X.columns:
            pooled_sd = np.sqrt((t[col].var() + c[col].var()) / 2)
            smd = (t[col].mean() - c[col].mean()) / pooled_sd if pooled_sd > 0 else 0.0
            rows.append({"arm": arm, "covariate": col, "mean_arm": t[col].mean(),
                         "mean_control": c[col].mean(), "smd": smd})
    return pd.DataFrame(rows)


# --- how small an effect could this test see? ----------------------------------------

def mde_proportion(p_base: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable absolute difference for a rate, two-sided test, equal arms."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * np.sqrt(2 * p_base * (1 - p_base) / n_per_arm))


def mde_mean(sd: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(2 / n_per_arm))


# --- treatment effects ---------------------------------------------------------------

def welch(y_t, y_c, alpha: float = 0.05) -> dict:
    """Difference in means with Welch's t-test (no equal-variance assumption).
    For a 0/1 metric this is the difference in rates with an unpooled standard error."""
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    m_t, m_c = y_t.mean(), y_c.mean()
    v_t, v_c = y_t.var(ddof=1) / len(y_t), y_c.var(ddof=1) / len(y_c)
    se = np.sqrt(v_t + v_c)
    df = (v_t + v_c) ** 2 / (v_t ** 2 / (len(y_t) - 1) + v_c ** 2 / (len(y_c) - 1))
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    t_stat = (m_t - m_c) / se
    return {"mean_treatment": m_t, "mean_control": m_c, "diff": m_t - m_c,
            "ci_low": m_t - m_c - t_crit * se, "ci_high": m_t - m_c + t_crit * se, "se": se,
            "p_value": float(2 * stats.t.sf(abs(t_stat), df)),
            "relative_lift": (m_t - m_c) / m_c if m_c else np.nan}


def bootstrap_diff(y_t, y_c, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for a difference in means. Used as a check on Welch for
    spend, where 99% of values are zero and a few orders are large."""
    rng = np.random.default_rng(seed)
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(y_t, len(y_t)).mean() - rng.choice(y_c, len(y_c)).mean()
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values: controls the chance of any false positive across
    the whole family of tests, and is never worse than plain Bonferroni."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


# --- variance reduction ----------------------------------------------------------------

def cuped(y_t, y_c, x_t, x_c, alpha: float = 0.05) -> dict:
    """CUPED (Deng et al. 2013): subtract the part of the outcome a pre-period metric
    already predicts. theta = cov(y, x) / var(x) on both arms pooled; because x was fixed
    before randomization the estimate stays unbiased, only its variance shrinks by corr(y, x)^2."""
    y = np.concatenate([y_t, y_c]).astype(float)
    x = np.concatenate([x_t, x_c]).astype(float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    x_mean = x.mean()
    adj_t = np.asarray(y_t, float) - theta * (np.asarray(x_t, float) - x_mean)
    adj_c = np.asarray(y_c, float) - theta * (np.asarray(x_c, float) - x_mean)
    res = welch(adj_t, adj_c, alpha)
    y_adj = np.concatenate([adj_t, adj_c])
    res.update({"theta": float(theta), "corr": float(np.corrcoef(y, x)[0, 1]),
                "variance_reduction": float(1 - y_adj.var() / y.var())})
    return res


def regression_adjusted(df: pd.DataFrame, outcome: str, treat_mask, covariates: list, alpha: float = 0.05) -> dict:
    """Lin (2013) estimator: OLS of y on treatment, centred covariates and their interactions,
    with HC2 robust standard errors. Uses every covariate at once instead of one, as in CUPED."""
    X = pd.get_dummies(df[covariates], drop_first=True, dtype=float)
    X = X - X.mean()
    t = np.asarray(treat_mask, float)
    design = pd.concat([pd.Series(t, index=df.index, name="treat"), X,
                        X.mul(t, axis=0).add_suffix(":treat")], axis=1)
    model = sm.OLS(df[outcome].astype(float), sm.add_constant(design)).fit(cov_type="HC2")
    est, se = model.params["treat"], model.bse["treat"]
    z = stats.norm.ppf(1 - alpha / 2)
    return {"diff": float(est), "se": float(se), "ci_low": float(est - z * se), "ci_high": float(est + z * se),
            "p_value": float(model.pvalues["treat"])}
