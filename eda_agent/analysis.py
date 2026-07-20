"""Deeper, cross-column analyses and the deterministic issue detector.

Split from profiling because these operate across columns (correlations,
multicollinearity, missingness co-occurrence, target relationships). All numbers
are exact/reproducible; the LLM only interprets them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .config import Settings, Thresholds
from .profiling import profile_dataset
from .schemas import (
    AnalysisResult,
    CorrelationAnalysis,
    CorrelationPair,
    DatasetProfile,
    Issue,
    MissingnessAnalysis,
    MulticollinearityFlag,
    NumericStats,
    TargetAnalysis,
)
from .stats_utils import is_integer_valued, maybe_sample, round_opt

_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}


# --------------------------------------------------------------------------- #
# Numeric frame construction (coerces object-numeric columns)
# --------------------------------------------------------------------------- #
def _numeric_frame(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for cp in profile.columns:
        if cp.name not in df.columns:
            continue
        if cp.semantic_type not in ("numeric_continuous", "numeric_discrete", "boolean"):
            continue
        s = df[cp.name]
        if pd.api.types.is_bool_dtype(s):
            data[cp.name] = s.astype("float64")
        elif pd.api.types.is_numeric_dtype(s):
            data[cp.name] = s.astype("float64")
        else:
            coerced = pd.to_numeric(s, errors="coerce")
            if coerced.notna().mean() >= 0.5:
                data[cp.name] = coerced.astype("float64")
    return pd.DataFrame(data)


# --------------------------------------------------------------------------- #
# Correlations & multicollinearity
# --------------------------------------------------------------------------- #
def compute_vif(numeric_df: pd.DataFrame) -> dict[str, float]:
    """VIF via the diagonal of the inverse correlation matrix (no statsmodels)."""
    df2 = numeric_df.dropna()
    if df2.shape[1] < 2 or df2.shape[0] < df2.shape[1] + 2:
        return {}
    # drop zero-variance columns (undefined correlation)
    df2 = df2.loc[:, df2.std(numeric_only=True) > 0]
    if df2.shape[1] < 2:
        return {}
    corr = df2.corr(method="pearson").to_numpy()
    try:
        inv = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(corr)
    vif = np.diag(inv)
    out = {}
    for col, v in zip(df2.columns, vif):
        v = float(v)
        if np.isfinite(v) and v >= 1.0:
            # Perfect/near-perfect collinearity sends VIF toward infinity and the
            # exact value is numerically meaningless — clip to a readable sentinel.
            out[col] = round(min(v, 1000.0), 2)
    return out


def analyze_correlations(
    df: pd.DataFrame, profile: DatasetProfile, settings: Settings
) -> CorrelationAnalysis:
    th = settings.thresholds
    num = _numeric_frame(df, profile)
    if num.shape[1] < 2:
        return CorrelationAnalysis(method_note="Fewer than two numeric columns; correlation skipped.")

    pearson = num.corr(method="pearson", numeric_only=True)
    spearman = num.corr(method="spearman", numeric_only=True)

    pairs: list[CorrelationPair] = []
    for a, b in itertools.combinations(pearson.columns, 2):
        pr = pearson.loc[a, b]
        sp = spearman.loc[a, b] if b in spearman.columns and a in spearman.index else None
        if pd.isna(pr):
            continue
        if abs(pr) >= th.corr_report:
            pairs.append(
                CorrelationPair(a=a, b=b, pearson=round_opt(pr), spearman=round_opt(sp))
            )
    pairs.sort(key=lambda p: abs(p.pearson or 0), reverse=True)

    redundant = [p for p in pairs if abs(p.pearson or 0) >= th.corr_high]

    vif = compute_vif(num)
    high_vif = [
        MulticollinearityFlag(column=c, vif=v)
        for c, v in sorted(vif.items(), key=lambda kv: kv[1], reverse=True)
        if v >= th.vif_high
    ]

    return CorrelationAnalysis(
        method_note=(
            "Pearson (linear) and Spearman (monotonic) over numeric columns. "
            "VIF from the inverse correlation matrix."
        ),
        top_pairs=pairs[:25],
        redundant_pairs=redundant,
        high_vif=high_vif,
    )


# --------------------------------------------------------------------------- #
# Missingness patterns
# --------------------------------------------------------------------------- #
def analyze_missingness(
    df: pd.DataFrame, profile: DatasetProfile, settings: Settings
) -> MissingnessAnalysis:
    miss = {cp.name: cp.null_rate for cp in profile.columns if cp.null_rate > 0}
    cols = [c for c in miss if c in df.columns]
    pairs: list[CorrelationPair] = []
    note = ""
    if len(cols) >= 2:
        mask = df[cols].isna().astype("int8")
        mask = mask.loc[:, mask.nunique() > 1]  # drop all-missing / all-present
        if mask.shape[1] >= 2:
            cm = mask.corr(method="spearman")
            for a, b in itertools.combinations(cm.columns, 2):
                r = cm.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.5:
                    pairs.append(CorrelationPair(a=a, b=b, spearman=round_opt(r)))
            pairs.sort(key=lambda p: abs(p.spearman or 0), reverse=True)
            if pairs:
                note = (
                    "Columns that go missing together suggest structural (not random) "
                    "missingness (MAR/MNAR) — imputation should account for this."
                )
    return MissingnessAnalysis(
        columns_with_missing={k: round(v, 4) for k, v in sorted(miss.items(), key=lambda kv: kv[1], reverse=True)},
        co_missing_pairs=pairs[:15],
        note=note,
    )


# --------------------------------------------------------------------------- #
# Target-aware analysis
# --------------------------------------------------------------------------- #
def _correlation_ratio(cats: pd.Series, values: pd.Series) -> float | None:
    d = pd.DataFrame({"c": cats.values, "v": values.values}).dropna()
    if d.empty or d["c"].nunique() < 2:
        return None
    grand = d["v"].mean()
    ss_total = float(((d["v"] - grand) ** 2).sum())
    if ss_total == 0:
        return 0.0
    ss_between = float(sum(len(g) * (g["v"].mean() - grand) ** 2 for _, g in d.groupby("c")))
    return float(np.sqrt(max(ss_between, 0.0) / ss_total))


def _cramers_v(x: pd.Series, y: pd.Series) -> float | None:
    d = pd.DataFrame({"x": x.values, "y": y.values}).dropna()
    if d.empty:
        return None
    ct = pd.crosstab(d["x"], d["y"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    r, k = ct.shape
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(rcorr - 1, kcorr - 1)
    if denom <= 0:
        return None
    return float(np.sqrt(phi2corr / denom))


def _classify_task(profile: DatasetProfile, target: str, df: pd.DataFrame) -> str:
    tcp = next((c for c in profile.columns if c.name == target), None)
    if tcp is None:
        return "unknown"
    if tcp.semantic_type in ("boolean", "categorical"):
        return "classification"
    if tcp.semantic_type in ("numeric_discrete",):
        return "classification"
    if tcp.semantic_type == "numeric_continuous":
        # integer with few levels -> labels; otherwise continuous
        y = pd.to_numeric(df[target], errors="coerce").dropna()
        if y.nunique() <= 20 and is_integer_valued(y):
            return "classification"
        return "regression"
    return "unknown"


def analyze_target(
    df: pd.DataFrame, target: str, profile: DatasetProfile, settings: Settings
) -> TargetAnalysis:
    th = settings.thresholds
    task = _classify_task(profile, target, df)
    y = df[target]
    features = [c for c in df.columns if c != target]
    num_frame = _numeric_frame(df, profile)

    assoc: list[CorrelationPair] = []
    leakage: list[str] = []
    note = ""

    if task == "classification":
        vc = y.astype(str).value_counts()
        n = int(vc.sum())
        class_dist = {str(k): int(v) for k, v in vc.head(20).items()}
        minority = float(vc.min() / n) if n else None
        # associations: numeric features via correlation ratio; low-card cats via Cramér's V
        for f in features:
            fcp = next((c for c in profile.columns if c.name == f), None)
            if fcp is None:
                continue
            val = None
            if f in num_frame.columns:
                val = _correlation_ratio(y, num_frame[f])
            elif fcp.semantic_type in ("categorical", "boolean") and fcp.n_unique <= 50:
                val = _cramers_v(df[f], y)
            if val is not None:
                assoc.append(CorrelationPair(a=target, b=f, pearson=round(val, 4)))
                if val >= th.leakage_corr:
                    leakage.append(f)
        assoc.sort(key=lambda p: p.pearson or 0, reverse=True)
        note = (
            "Association strength in [0,1]: correlation ratio (η) for numeric features, "
            "Cramér's V for categorical features. High values may indicate leakage."
        )
        return TargetAnalysis(
            target=target,
            task_type="classification",
            class_distribution=class_dist,
            minority_class_rate=round(minority, 4) if minority is not None else None,
            n_classes=int(vc.shape[0]),
            feature_associations=assoc[:20],
            leakage_suspects=leakage,
            note=note,
        )

    if task == "regression":
        yv = pd.to_numeric(y, errors="coerce")
        for f in features:
            if f in num_frame.columns:
                pr = num_frame[f].corr(yv, method="pearson")
                sp = num_frame[f].corr(yv, method="spearman")
                if pd.notna(pr):
                    assoc.append(CorrelationPair(a=target, b=f, pearson=round_opt(pr), spearman=round_opt(sp)))
                    if abs(pr) >= th.leakage_corr:
                        leakage.append(f)
        assoc.sort(key=lambda p: abs(p.pearson or 0), reverse=True)
        tsummary = NumericStats(
            mean=round_opt(yv.mean()), std=round_opt(yv.std()),
            minimum=round_opt(yv.min()), maximum=round_opt(yv.max()),
            median=round_opt(yv.median()), skew=round_opt(yv.skew()),
            kurtosis=round_opt(yv.kurt()),
        )
        note = "Pearson/Spearman of numeric features vs. the target."
        return TargetAnalysis(
            target=target, task_type="regression",
            target_skew=round_opt(yv.skew()), target_summary=tsummary,
            feature_associations=assoc[:20], leakage_suspects=leakage, note=note,
        )

    return TargetAnalysis(
        target=target, task_type="unknown",
        note=f"Could not infer task type for target '{target}'. Treated as neither classification nor regression.",
    )


# --------------------------------------------------------------------------- #
# Deterministic issue detection
# --------------------------------------------------------------------------- #
def detect_issues(profile: DatasetProfile, settings: Settings) -> list[Issue]:
    th = settings.thresholds
    issues: list[Issue] = []

    # dataset-level
    if profile.duplicate_row_rate > th.duplicate_rows_medium:
        sev = "high" if profile.duplicate_row_rate > 0.05 else "medium"
        issues.append(Issue(
            category="duplicates", severity=sev,
            detail=f"{profile.n_duplicate_rows:,} duplicate rows ({profile.duplicate_row_rate:.1%}).",
            metric=profile.duplicate_row_rate,
            recommendation="Investigate the source; drop exact duplicates unless they are legitimately repeated events.",
        ))

    for cp in profile.columns:
        col = cp.name

        if cp.semantic_type == "empty":
            issues.append(Issue(column=col, category="constant", severity="high",
                detail="Column is entirely null.", metric=1.0,
                recommendation="Drop this column; it carries no information."))
            continue

        if cp.semantic_type == "constant":
            issues.append(Issue(column=col, category="constant", severity="medium",
                detail="Column has a single constant value.",
                recommendation="Drop before modeling; zero variance means zero predictive signal."))

        # missingness
        if cp.null_rate >= th.null_rate_high:
            issues.append(Issue(column=col, category="missingness", severity="high",
                detail=f"{cp.null_rate:.0%} of values are missing.", metric=cp.null_rate,
                recommendation="Assess whether the column is usable; if kept, impute deliberately and add a missingness indicator."))
        elif cp.null_rate >= th.null_rate_medium:
            issues.append(Issue(column=col, category="missingness", severity="medium",
                detail=f"{cp.null_rate:.0%} of values are missing.", metric=cp.null_rate,
                recommendation="Impute (median/mode or model-based) and consider a missingness flag."))

        # dtype smells: text columns that are really numbers/dates. pct_*_coercible
        # is only populated for text-like columns, so a non-None value already
        # means "stored as text" (works for both `object` and pandas-3 `str`).
        if cp.pct_numeric_coercible is not None and cp.pct_numeric_coercible >= th.coercible_rate and cp.semantic_type != "id":
            issues.append(Issue(column=col, category="dtype", severity="medium",
                detail=f"Numeric values stored as strings ({cp.pct_numeric_coercible:.0%} parse as numbers).",
                recommendation="Cast to a numeric dtype after handling any non-numeric sentinels."))
        elif cp.pct_datetime_coercible is not None and cp.pct_datetime_coercible >= th.coercible_rate:
            issues.append(Issue(column=col, category="dtype", severity="medium",
                detail=f"Dates stored as strings ({cp.pct_datetime_coercible:.0%} parse as dates).",
                recommendation="Parse to datetime to enable temporal features and correct sorting."))

        if cp.has_mixed_types:
            issues.append(Issue(column=col, category="mixed_types", severity="medium",
                detail="Column mixes multiple Python types (e.g. numbers and strings).",
                recommendation="Standardize the type; mixed types usually signal a data-entry or parsing problem."))

        # numeric distribution issues — skip binary/id columns where skew and
        # "outliers" are not meaningful concepts.
        if cp.numeric is not None and cp.semantic_type not in ("boolean", "id"):
            sk = abs(cp.numeric.skew) if cp.numeric.skew is not None else 0.0
            if sk >= th.skew_high:
                issues.append(Issue(column=col, category="skew", severity="high",
                    detail=f"Extreme right/left skew (|skew|={sk:.1f}).", metric=sk,
                    recommendation="Apply a log1p / Box-Cox transform for linear models; tree models are unaffected."))
            elif sk >= th.skew_medium:
                issues.append(Issue(column=col, category="skew", severity="low",
                    detail=f"Moderate skew (|skew|={sk:.1f}).", metric=sk,
                    recommendation="Consider a transform if using linear/distance-based models."))

            if cp.numeric.kurtosis is not None and cp.numeric.kurtosis >= th.kurtosis_high:
                issues.append(Issue(column=col, category="kurtosis", severity="low",
                    detail=f"Very heavy tails (excess kurtosis={cp.numeric.kurtosis:.1f}).", metric=cp.numeric.kurtosis,
                    recommendation="Expect frequent extreme values; robust scaling or winsorizing may help."))

            orate = cp.numeric.outlier_rate
            if orate >= th.outlier_rate_high:
                issues.append(Issue(column=col, category="outliers", severity="medium",
                    detail=f"{orate:.0%} of values flagged as outliers (IQR/MAD).", metric=orate,
                    recommendation="Confirm they are errors vs. genuine extremes before removing; consider winsorizing."))
            elif orate >= th.outlier_rate_medium:
                issues.append(Issue(column=col, category="outliers", severity="low",
                    detail=f"{orate:.1%} of values flagged as outliers (IQR/MAD).", metric=orate,
                    recommendation="Inspect the extreme values; usually fine to keep for tree models."))

        # categorical issues
        if cp.categorical is not None:
            if cp.categorical.has_inconsistent_labels:
                issues.append(Issue(column=col, category="inconsistent_labels", severity="medium",
                    detail="Category labels differ only by case/whitespace (e.g. 'US' vs ' us ').",
                    recommendation="Normalize casing/whitespace before encoding to avoid duplicate levels."))
            if cp.categorical.n_rare_categories > 0 and cp.semantic_type == "categorical":
                issues.append(Issue(column=col, category="cardinality", severity="low",
                    detail=f"{cp.categorical.n_rare_categories} rare categories (each <{th.rare_category_rate:.0%} of rows).",
                    recommendation="Group rare levels into an 'other' bucket to stabilize encoding."))

        # cardinality
        if cp.semantic_type == "categorical" and (
            cp.n_unique >= th.high_cardinality_abs or cp.unique_rate >= th.high_cardinality_rate
        ):
            issues.append(Issue(column=col, category="cardinality", severity="medium",
                detail=f"High-cardinality categorical ({cp.n_unique:,} levels).", metric=float(cp.n_unique),
                recommendation="Avoid one-hot; use target/frequency encoding or hashing, or reduce levels."))

        if cp.semantic_type == "id":
            issues.append(Issue(column=col, category="cardinality", severity="low",
                detail="Looks like an identifier (near-unique per row).",
                recommendation="Exclude from modeling as a feature; keep only as a key/join column."))

    issues.sort(key=lambda i: (_SEVERITY_RANK[i.severity], i.category))
    return issues


def _correlation_issues(corr: CorrelationAnalysis, settings: Settings) -> list[Issue]:
    issues: list[Issue] = []
    for p in corr.redundant_pairs:
        issues.append(Issue(column=f"{p.a} ~ {p.b}", category="correlation", severity="medium",
            detail=f"Highly correlated pair (Pearson={p.pearson}).", metric=abs(p.pearson or 0),
            recommendation="Redundant information; consider dropping one or combining them."))
    for f in corr.high_vif:
        vif_str = "≥1000 (near-perfect collinearity)" if f.vif >= 1000 else f"{f.vif}"
        issues.append(Issue(column=f.column, category="multicollinearity", severity="medium",
            detail=f"High multicollinearity (VIF={vif_str}).", metric=f.vif,
            recommendation="Coefficients will be unstable in linear models; drop, combine, or regularize."))
    return issues


def _target_issues(ta: TargetAnalysis, settings: Settings) -> list[Issue]:
    th = settings.thresholds
    issues: list[Issue] = []
    for f in ta.leakage_suspects:
        issues.append(Issue(column=f, category="leakage", severity="critical",
            detail=f"Feature is almost perfectly associated with target '{ta.target}'.",
            recommendation="Likely target leakage — verify it is available at prediction time; if not, remove it."))
    if ta.task_type == "classification" and ta.minority_class_rate is not None:
        if ta.minority_class_rate < th.imbalance_severe:
            issues.append(Issue(column=ta.target, category="imbalance", severity="high",
                detail=f"Severe class imbalance (minority class = {ta.minority_class_rate:.2%}).",
                metric=ta.minority_class_rate,
                recommendation="Use stratified splits, class weights or resampling, and PR-AUC over accuracy."))
        elif ta.minority_class_rate < th.imbalance_moderate:
            issues.append(Issue(column=ta.target, category="imbalance", severity="medium",
                detail=f"Class imbalance (minority class = {ta.minority_class_rate:.2%}).",
                metric=ta.minority_class_rate,
                recommendation="Prefer stratified splits and class weights; watch precision/recall trade-offs."))
    if ta.task_type == "regression" and ta.target_skew is not None and abs(ta.target_skew) >= th.skew_high:
        issues.append(Issue(column=ta.target, category="skew", severity="medium",
            detail=f"Target is highly skewed (skew={ta.target_skew:.1f}).", metric=abs(ta.target_skew),
            recommendation="Consider modeling log1p(target) and back-transforming predictions."))
    return issues


# --------------------------------------------------------------------------- #
# Orchestrator: full deterministic analysis
# --------------------------------------------------------------------------- #
def run_analysis(
    df: pd.DataFrame,
    settings: Settings,
    target: str | None = None,
    description: str = "",
) -> AnalysisResult:
    """Compute the complete deterministic analysis (usable with or without an LLM)."""
    profile = profile_dataset(df, settings)

    work_df, sampled, note = maybe_sample(
        df, settings.sample_over_rows, settings.sample_size, settings.random_seed
    )
    profile.sampled = sampled
    profile.sample_note = note

    issues = detect_issues(profile, settings)
    correlations = analyze_correlations(work_df, profile, settings)
    issues += _correlation_issues(correlations, settings)
    missingness = analyze_missingness(work_df, profile, settings)

    target_analysis = None
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
        target_analysis = analyze_target(work_df, target, profile, settings)
        issues += _target_issues(target_analysis, settings)

    issues.sort(key=lambda i: (_SEVERITY_RANK[i.severity], i.category, i.column or ""))

    return AnalysisResult(
        dataset_description=description or "(no description provided)",
        profile=profile,
        issues=issues,
        correlations=correlations,
        missingness=missingness,
        target_analysis=target_analysis,
    )
