"""Synthetic stand-in with the same columns as the real file, for the tests only.

The analysis itself runs on the real data (see the `analysis` workflow). The fixture
plants known effects so the tests can check that the code recovers them.
"""
import numpy as np
import pandas as pd

HISTORY_BUCKETS = [(0, 100), (100, 200), (200, 350), (350, 500), (500, 750), (750, 1000), (1000, 3500)]
BUCKET_NAMES = ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500",
                "5) $500 - $750", "6) $750 - $1,000", "7) $1,000 +"]


def make_fixture(n: int = 30000, seed: int = 0, mens_visit_lift: float = 0.08,
                 womens_visit_lift: float = 0.045) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    history = np.round(np.clip(rng.lognormal(5.2, 0.9, n), 29.99, 3500), 2)
    bucket = np.digitize(history, [b[1] for b in HISTORY_BUCKETS[:-1]])
    mens = rng.binomial(1, 0.55, n)
    womens = np.where(mens == 0, 1, rng.binomial(1, 0.55, n))
    segment = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    recency = rng.integers(1, 13, n)

    base_visit = 0.06 + 0.04 * (recency <= 3) + 0.00004 * history
    lift = np.where(segment == "Mens E-Mail", mens_visit_lift * (0.5 + mens),
                    np.where(segment == "Womens E-Mail", womens_visit_lift * (0.5 + womens), 0.0))
    visit = rng.binomial(1, np.clip(base_visit + lift, 0, 1))
    conversion = visit * rng.binomial(1, 0.07, n)
    spend = np.where(conversion == 1, np.round(rng.gamma(2.0, 0.08 * history + 40), 2), 0.0)

    return pd.DataFrame({
        "recency": recency,
        "history_segment": np.array(BUCKET_NAMES)[bucket],
        "history": history,
        "mens": mens,
        "womens": womens,
        "zip_code": rng.choice(["Surburban", "Urban", "Rural"], n, p=[0.45, 0.4, 0.15]),
        "newbie": rng.binomial(1, 0.5, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n, p=[0.44, 0.44, 0.12]),
        "segment": segment,
        "visit": visit,
        "conversion": conversion,
        "spend": spend,
    })
