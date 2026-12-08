"""Who should get which e-mail? A cross-fitted T-learner and honest policy evaluation.

T-learner: one model per arm predicts spend from pre-treatment covariates. A customer's
predicted uplift for an e-mail is model_email(x) - model_none(x).

Cross-fitting: every prediction for a customer comes from models that never saw that
customer, so evaluating on the same 64,000 people is not evaluating on training data.

Policy value by inverse propensity weighting (IPW): because assignment was random with a
known probability (1/3 per arm), the average outcome a policy *would* produce is
    V(pi) = mean( 1[arm_i == pi(x_i)] * y_i / P(arm_i) )
i.e. the customers whose random arm happens to match what the policy would have chosen
stand in for everyone the policy would have treated that way.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def design_matrix(df: pd.DataFrame, covariates: list) -> pd.DataFrame:
    return pd.get_dummies(df[covariates], drop_first=False, dtype=float)


def cross_fit_tlearner(df: pd.DataFrame, covariates: list, arms: list, outcome: str,
                       folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Out-of-fold prediction of `outcome` under every arm, for every customer."""
    X = design_matrix(df, covariates)
    arm = df["segment"].to_numpy()
    y = df[outcome].to_numpy(float)
    pred = pd.DataFrame(index=df.index, columns=arms, dtype=float)
    kf = KFold(folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(X):
        for a in arms:
            rows = train_idx[arm[train_idx] == a]
            # heavily regularised: spend is 99% zeros, so deep trees would fit noise
            model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                                  min_samples_leaf=400, l2_regularization=1.0,
                                                  random_state=seed)
            model.fit(X.iloc[rows], y[rows])
            pred.iloc[test_idx, pred.columns.get_loc(a)] = model.predict(X.iloc[test_idx])
    return pred


def uplift_curve(y, treated, uplift_score, steps: int = 20) -> pd.DataFrame:
    """Customers sorted by predicted uplift (best first). At each cut, the incremental
    outcome if only that top share got the e-mail, estimated from treated vs control
    customers inside the cut and scaled to the cut's size (a Qini-style curve)."""
    y, treated = np.asarray(y, float), np.asarray(treated, bool)
    order = np.argsort(-np.asarray(uplift_score), kind="stable")
    y, treated = y[order], treated[order]
    n = len(y)
    cum_t, cum_c = np.cumsum(y * treated), np.cumsum(y * ~treated)
    n_t, n_c = np.cumsum(treated), np.cumsum(~treated)
    rows = [{"share_targeted": 0.0, "incremental_per_customer": 0.0}]
    for share in np.linspace(1 / steps, 1, steps):
        k = int(round(share * n)) - 1
        gain = (cum_t[k] / max(n_t[k], 1) - cum_c[k] / max(n_c[k], 1)) * (k + 1)
        rows.append({"share_targeted": share, "incremental_per_customer": gain / n})
    return pd.DataFrame(rows)


def ipw_value(arm: np.ndarray, y: np.ndarray, chosen: np.ndarray, propensity: dict) -> np.ndarray:
    """Per-customer IPW contributions; their mean is the policy's value."""
    p = np.array([propensity[a] for a in arm])
    return (arm == chosen) * y / p


def evaluate_policies(df: pd.DataFrame, policies: dict, propensity: dict, control: str,
                      margin: float, cost: float, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Value of each policy in spend and in profit per customer, with bootstrap CIs on the
    profit gain over sending nothing."""
    arm = df["segment"].to_numpy()
    y = df["spend"].to_numpy(float)
    contrib = {name: ipw_value(arm, y, chosen, propensity) for name, chosen in policies.items()}
    emailed = {name: float(np.mean(chosen != control)) for name, chosen in policies.items()}

    def profit(c, share):
        return margin * c.mean() - cost * share

    base = contrib["No e-mail"]
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for name, c in contrib.items():
        gain = margin * (c - base)
        boots = np.array([gain[i].mean() for i in idx]) - cost * emailed[name]
        rows.append({"policy": name, "share_emailed": emailed[name], "spend_per_customer": c.mean(),
                     "profit_per_customer": profit(c, emailed[name]),
                     "gain_vs_no_email": margin * (c.mean() - base.mean()) - cost * emailed[name],
                     "gain_ci_low": float(np.quantile(boots, 0.025)),
                     "gain_ci_high": float(np.quantile(boots, 0.975))})
    return pd.DataFrame(rows)


def choose_arm(pred: pd.DataFrame, control: str, margin: float, cost: float) -> np.ndarray:
    """Per customer, the arm with the highest predicted profit: margin * spend - cost if e-mailed."""
    net = pred * margin
    for a in pred.columns:
        if a != control:
            net[a] = net[a] - cost
    return net.idxmax(axis=1).to_numpy()
