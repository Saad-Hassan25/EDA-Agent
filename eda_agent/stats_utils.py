"""Shared numeric helpers. Pure, deterministic, no LLM involved.

These are the primitives that make the agent's numbers trustworthy: robust
outlier detection, safe float coercion (JSON can't hold NaN/inf), and coercion
probes for mis-typed columns.
"""

from __future__ import annotations

import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd


def safe_float(x: object) -> Optional[float]:
    """Return a JSON-safe float or None (NaN/inf -> None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if np.isnan(v) or np.isinf(v):
        return None
    return v


def round_opt(x: Optional[float], ndigits: int = 4) -> Optional[float]:
    v = safe_float(x)
    return None if v is None else round(v, ndigits)


def iqr_outliers(x: np.ndarray) -> tuple[int, Optional[float], Optional[float]]:
    """Tukey's fences. Returns (count, lower_fence, upper_fence)."""
    x = x[~np.isnan(x)]
    if x.size < 4:
        return 0, None, None
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0, None, None
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(np.count_nonzero((x < lo) | (x > hi)))
    return count, float(lo), float(hi)


def mad_outliers(x: np.ndarray, thresh: float = 3.5) -> int:
    """Iglewicz-Hoaglin modified z-score (robust; uses the median & MAD).

    More reliable than the classic z-score because the mean and std are
    themselves distorted by outliers.
    """
    x = x[~np.isnan(x)]
    if x.size < 4:
        return 0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        # Fall back to mean absolute deviation if MAD collapses (ties).
        mean_ad = np.mean(np.abs(x - med))
        if mean_ad == 0:
            return 0
        modified_z = (x - med) / (1.253314 * mean_ad)
    else:
        modified_z = 0.6745 * (x - med) / mad
    return int(np.count_nonzero(np.abs(modified_z) > thresh))


def is_integer_valued(s: pd.Series) -> bool:
    """True if every non-null value is a whole number (int dtype or e.g. 3.0)."""
    non_null = s.dropna()
    if non_null.empty:
        return False
    try:
        return bool(np.all(np.mod(non_null.to_numpy(dtype="float64"), 1) == 0))
    except (TypeError, ValueError):
        return False


def numeric_coercion_rate(sample: pd.Series) -> float:
    """Share of sample values that parse as numbers."""
    if sample.empty:
        return 0.0
    coerced = pd.to_numeric(sample, errors="coerce")
    return float(coerced.notna().mean())


_DATEISH = re.compile(r"[-/:]")


def looks_dateish(sample: pd.Series) -> bool:
    """Cheap gate before the expensive to_datetime probe.

    Avoids misreading plain integers ('12345') as dates and dodges the slow
    format-inference path for obviously-non-date columns.
    """
    if sample.empty:
        return False
    s = sample.astype(str)
    has_sep = s.str.contains(_DATEISH, regex=True)
    has_digits = s.str.count(r"\d") >= 4
    return float((has_sep & has_digits).mean()) >= 0.5


def datetime_coercion_rate(sample: pd.Series) -> float:
    """Share of sample values that parse as dates (only if they look date-ish)."""
    if sample.empty or not looks_dateish(sample):
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            coerced = pd.to_datetime(sample, errors="coerce")
        except (ValueError, TypeError):
            return 0.0
    return float(coerced.notna().mean())


def maybe_sample(
    df: pd.DataFrame, over_rows: int, sample_size: int, seed: int
) -> tuple[pd.DataFrame, bool, Optional[str]]:
    """Return (frame, was_sampled, note). Used for expensive whole-column analyses."""
    if len(df) <= over_rows:
        return df, False, None
    sampled = df.sample(n=sample_size, random_state=seed)
    note = (
        f"Dataset has {len(df):,} rows; correlation/outlier analyses were run on a "
        f"random sample of {sample_size:,} rows (seed={seed}). Counts and null rates "
        f"in the profile remain exact over all rows."
    )
    return sampled, True, note
