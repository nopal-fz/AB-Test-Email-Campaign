"""Heterogeneous treatment effects by pre-defined customer segments."""
import pandas as pd
import statsmodels.formula.api as smf

from .stats import welch


def segment_effects(df: pd.DataFrame, segments: list, treatments: list, control: str, metric: str) -> pd.DataFrame:
    """Effect of each e-mail inside each segment, plus a test of whether the effect inside
    the segment differs from the effect outside it (treatment x segment interaction, HC2 SEs)."""
    rows = []
    for seg in segments:
        inside = df.eval(seg["query"]).to_numpy()
        for arm in treatments:
            sub = df[df["segment"].isin([arm, control])]
            ins = inside[df["segment"].isin([arm, control]).to_numpy()]
            t = (sub["segment"] == arm).to_numpy()
            res = welch(sub[metric][t & ins], sub[metric][~t & ins])
            frame = pd.DataFrame({"y": sub[metric].to_numpy(float), "t": t.astype(float), "s": ins.astype(float)})
            fit = smf.ols("y ~ t * s", frame).fit(cov_type="HC2")
            rows.append({"segment": seg["name"], "arm": arm, "customers": int(ins.sum()),
                         "share": float(inside.mean()), "effect": res["diff"], "ci_low": res["ci_low"],
                         "ci_high": res["ci_high"], "p_value": res["p_value"],
                         "interaction_p": float(fit.pvalues["t:s"])})
    return pd.DataFrame(rows)

