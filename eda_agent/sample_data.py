"""Synthetic dataset with a spread of realistic data-quality problems.

Lives inside the package so `eda-agent --demo` works even when installed. Every
planted issue exercises a specific detector so you can see the agent find it:

  * customer_id       -> identifier column (near-unique)
  * revenue           -> heavy right skew (transform candidate)
  * revenue_usd       -> near-perfect correlation with revenue (redundancy)
  * session_count     -> ~20% missing
  * region_code       -> inconsistent labels ('US' vs ' us ') + nulls
  * signup_date       -> dates stored as strings
  * last_purchase_amt -> numbers stored as strings (with 'N/A' sentinels)
  * constant_flag     -> zero-variance column
  * account_closed    -> equals the target (target leakage)
  * churned           -> imbalanced binary target (~7% positive)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_sample(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    revenue = rng.exponential(scale=200, size=n)                 # right-skewed
    revenue_usd = revenue * 1.0 + rng.normal(0, 0.5, n)          # ~duplicate of revenue
    age = rng.normal(40, 12, n).clip(18, 90)

    # ~20% missing session counts
    session = rng.integers(1, 50, n).astype("float64")
    session[rng.random(n) < 0.20] = np.nan

    # inconsistent region labels + missing
    region = rng.choice(["US", " us ", "EU", "APAC", None], size=n,
                        p=[0.4, 0.1, 0.3, 0.1, 0.1])

    signup = pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    signup_str = signup.astype(str)                              # dates as strings

    # numbers stored as strings, with a few non-numeric sentinels
    lpa = (revenue / 3).round(2).astype(str)
    lpa = np.where(rng.random(n) < 0.02, "N/A", lpa)

    plan = rng.choice(["free", "pro", "enterprise"], size=n, p=[0.6, 0.3, 0.1])

    # imbalanced target (~7% churn), loosely driven by age & sessions
    logit = -2.0 + 0.02 * (age - 40) - 0.03 * np.nan_to_num(session, nan=25)
    prob = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < prob).astype(int)

    account_closed = churned.copy()                              # leakage: equals target

    return pd.DataFrame({
        "customer_id": np.arange(100000, 100000 + n),
        "revenue": revenue,
        "revenue_usd": revenue_usd,
        "customer_age": age,
        "session_count": session,
        "region_code": region,
        "signup_date": signup_str,
        "last_purchase_amt": lpa,
        "plan_tier": plan,
        "constant_flag": "active",
        "account_closed": account_closed,
        "churned": churned,
    })
