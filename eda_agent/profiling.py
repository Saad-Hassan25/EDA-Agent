"""Deterministic dataset profiling.

This is the heart of the "numbers come from code, not the model" principle.
Every statistic the agent reasons about is computed here with pandas/numpy/scipy
and is exactly reproducible. The LLM never computes a statistic itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Settings, Thresholds
from .schemas import (
    CategoricalStats,
    ColumnProfile,
    DatasetProfile,
    DatetimeStats,
    NumericStats,
    SemanticType,
)
from .stats_utils import (
    datetime_coercion_rate,
    iqr_outliers,
    is_integer_valued,
    mad_outliers,
    numeric_coercion_rate,
    round_opt,
    safe_float,
)

_BOOL_STRINGS = {
    "true", "false", "yes", "no", "y", "n", "t", "f", "0", "1", "on", "off",
}
_COERCION_SAMPLE = 2000  # values probed when inferring type of object columns


def _safe_nunique(s: pd.Series) -> int:
    """nunique() that survives unhashable cells (lists/dicts/JSON) via stringify."""
    try:
        return int(s.nunique())
    except TypeError:
        return int(s.astype(str).nunique())


def _is_texty(s: pd.Series) -> bool:
    """True for text-like columns: legacy `object` OR pandas 3.0 `str`/`string`.

    pandas 3.0 gives pure-string columns a StringDtype (is_object_dtype == False),
    so we must check both to probe for numbers/dates hiding in string columns.
    """
    return (
        pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
    ) and not pd.api.types.is_numeric_dtype(s)


# --------------------------------------------------------------------------- #
# Semantic type inference
# --------------------------------------------------------------------------- #
def infer_semantic_type(s: pd.Series, n_rows: int, th: Thresholds) -> SemanticType:
    non_null = s.dropna()
    n = len(non_null)
    if n == 0:
        return "empty"
    try:
        nunique = int(non_null.nunique())
    except TypeError:
        # unhashable cells (lists/dicts/JSON blobs) — treat as free text
        return "text"
    if nunique <= 1:
        return "constant"

    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"

    if pd.api.types.is_numeric_dtype(s):
        unique_rate = nunique / max(n_rows, 1)
        if unique_rate >= th.id_unique_rate and is_integer_valued(non_null):
            return "id"
        if nunique == 2:
            return "boolean"
        if nunique <= 20 and is_integer_valued(non_null):
            return "numeric_discrete"
        return "numeric_continuous"

    # object / string columns — probe on a sample for speed
    sample = non_null.sample(min(_COERCION_SAMPLE, n), random_state=0) if n > _COERCION_SAMPLE else non_null

    lowered = sample.astype(str).str.strip().str.lower()
    if nunique <= 3 and bool(lowered.isin(_BOOL_STRINGS).mean() >= 0.95):
        return "boolean"

    if numeric_coercion_rate(sample) >= th.coercible_rate:
        coerced = pd.to_numeric(non_null, errors="coerce").dropna()
        if coerced.nunique() <= 20 and is_integer_valued(coerced):
            return "numeric_discrete"
        return "numeric_continuous"

    if datetime_coercion_rate(sample) >= th.coercible_rate:
        return "datetime"

    unique_rate = nunique / max(n_rows, 1)
    if unique_rate >= th.id_unique_rate:
        return "id"
    avg_len = float(sample.astype(str).str.len().mean())
    if nunique > th.high_cardinality_abs and avg_len > 30:
        return "text"
    return "categorical"


# --------------------------------------------------------------------------- #
# Column-level statistics
# --------------------------------------------------------------------------- #
def _numeric_stats(values: pd.Series, th: Thresholds) -> NumericStats:
    """Compute numeric stats from an already-numeric series."""
    arr = values.to_numpy(dtype="float64")
    finite = arr[np.isfinite(arr)]
    n_finite = finite.size
    q1 = q3 = med = None
    if n_finite:
        q1, med, q3 = (float(v) for v in np.percentile(finite, [25, 50, 75]))

    n_out_iqr, _, _ = iqr_outliers(arr)
    n_out_mad = mad_outliers(arr)
    denom = max(int(np.isfinite(arr).sum()), 1)
    outlier_rate = max(n_out_iqr, n_out_mad) / denom

    return NumericStats(
        mean=round_opt(np.nanmean(arr)) if n_finite else None,
        std=round_opt(np.nanstd(arr, ddof=1)) if n_finite > 1 else None,
        minimum=round_opt(finite.min()) if n_finite else None,
        q1=round_opt(q1),
        median=round_opt(med),
        q3=round_opt(q3),
        maximum=round_opt(finite.max()) if n_finite else None,
        skew=round_opt(values.skew()),
        kurtosis=round_opt(values.kurt()),
        n_zeros=int((finite == 0).sum()),
        n_negative=int((finite < 0).sum()),
        n_infinite=int(np.isinf(arr).sum()),
        outlier_count_iqr=n_out_iqr,
        outlier_count_mad=n_out_mad,
        outlier_rate=round(outlier_rate, 4),
    )


def _categorical_stats(non_null: pd.Series, th: Thresholds, top_k: int) -> CategoricalStats:
    counts = non_null.astype(str).value_counts()
    top = counts.head(top_k)
    n = int(counts.sum())
    rare = int((counts / n < th.rare_category_rate).sum())
    imbalance = (
        float(counts.iloc[0] / counts.iloc[-1]) if len(counts) > 1 and counts.iloc[-1] else None
    )

    # Detect labels that differ only by case/whitespace, e.g. "US" vs " us "
    normalized = counts.index.to_series().astype(str).str.strip().str.lower()
    has_inconsistent = bool(normalized.nunique() < len(counts))

    return CategoricalStats(
        top_values={str(k): int(v) for k, v in top.items()},
        n_rare_categories=rare,
        imbalance_ratio=round(imbalance, 2) if imbalance is not None else None,
        has_inconsistent_labels=has_inconsistent,
    )


def _datetime_stats(non_null: pd.Series) -> DatetimeStats:
    dt = pd.to_datetime(non_null, errors="coerce").dropna()
    if dt.empty:
        return DatetimeStats()
    dt_sorted = dt.sort_values()
    rng = (dt_sorted.iloc[-1] - dt_sorted.iloc[0])
    range_days = float(rng.total_seconds() / 86400) if pd.notna(rng) else None
    # crude gap count: unique daily buckets missing within the span
    n_gaps = None
    try:
        days = pd.date_range(dt_sorted.iloc[0].normalize(), dt_sorted.iloc[-1].normalize(), freq="D")
        present = set(dt_sorted.dt.normalize().unique())
        n_gaps = int(sum(d not in present for d in days))
    except (ValueError, OverflowError):
        n_gaps = None
    return DatetimeStats(
        minimum=str(dt_sorted.iloc[0]),
        maximum=str(dt_sorted.iloc[-1]),
        range_days=round(range_days, 2) if range_days is not None else None,
        is_monotonic=bool(non_null.reset_index(drop=True).pipe(pd.to_datetime, errors="coerce").is_monotonic_increasing),
        n_gaps=n_gaps,
    )


def profile_column(
    s: pd.Series, n_rows: int, settings: Settings
) -> ColumnProfile:
    th = settings.thresholds
    non_null = s.dropna()
    count = int(non_null.shape[0])
    null_count = int(n_rows - count)
    n_unique = _safe_nunique(non_null) if count else 0

    semantic = infer_semantic_type(s, n_rows, th)

    # sample values for the LLM to eyeball formats (respecting privacy mode)
    sample_values: list[str] = []
    if not settings.privacy_mode and count:
        try:
            head = non_null.drop_duplicates().head(settings.max_sample_values)
        except TypeError:  # unhashable cells
            head = non_null.head(settings.max_sample_values)
        sample_values = [str(v)[:80] for v in head.tolist()]

    profile = ColumnProfile(
        name=str(s.name),
        dtype=str(s.dtype),
        semantic_type=semantic,
        count=count,
        null_count=null_count,
        null_rate=round(null_count / max(n_rows, 1), 4),
        n_unique=n_unique,
        unique_rate=round(n_unique / max(n_rows, 1), 4),
        memory_bytes=int(s.memory_usage(deep=True, index=False)),
        sample_values=sample_values,
    )
    if count == 0:
        return profile

    # text-like columns (object OR pandas-3 str): probe for numbers/dates in disguise
    if _is_texty(s):
        type_sample = non_null.sample(min(1000, count), random_state=0) if count > 1000 else non_null
        profile.pct_numeric_coercible = round(numeric_coercion_rate(type_sample), 3)
        profile.pct_datetime_coercible = round(datetime_coercion_rate(type_sample), 3)
        # mixed Python types only occur in true `object` columns
        if pd.api.types.is_object_dtype(s):
            profile.has_mixed_types = bool(type_sample.map(type).nunique() > 1)

    # numeric stats (native numeric OR text column that is numeric-coercible)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        profile.numeric = _numeric_stats(non_null.astype("float64"), th)
    elif semantic in ("numeric_continuous", "numeric_discrete", "id") and _is_texty(s):
        coerced = pd.to_numeric(non_null, errors="coerce")
        if coerced.notna().any():
            profile.numeric = _numeric_stats(coerced, th)

    # categorical / boolean stats
    if semantic in ("categorical", "boolean", "constant") or (
        semantic == "text" and n_unique <= th.high_cardinality_abs
    ):
        profile.categorical = _categorical_stats(non_null, th, settings.max_top_categories)

    # datetime stats
    if semantic == "datetime":
        profile.datetime = _datetime_stats(non_null)

    return profile


# --------------------------------------------------------------------------- #
# Dataset-level profile
# --------------------------------------------------------------------------- #
def profile_dataset(df: pd.DataFrame, settings: Settings) -> DatasetProfile:
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])

    # duplicates can be expensive on wide/huge frames; guard with try
    try:
        n_dupes = int(df.duplicated().sum())
    except (TypeError, ValueError):
        n_dupes = 0  # unhashable cells (lists/dicts) -> skip

    n_constant = 0
    n_fully_null = 0
    columns: list[ColumnProfile] = []
    for col in df.columns:
        cp = profile_column(df[col], n_rows, settings)
        if cp.semantic_type == "constant":
            n_constant += 1
        if cp.semantic_type == "empty":
            n_fully_null += 1
        columns.append(cp)

    memory_mb = float(df.memory_usage(deep=True).sum() / 1e6)

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        memory_mb=round(memory_mb, 2),
        n_duplicate_rows=n_dupes,
        duplicate_row_rate=round(n_dupes / max(n_rows, 1), 4),
        n_constant_columns=n_constant,
        n_fully_null_columns=n_fully_null,
        columns=columns,
    )
