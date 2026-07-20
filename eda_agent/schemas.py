"""Typed, validated data structures for the whole pipeline.

Everything the deterministic layer computes and everything the LLM returns is a
Pydantic model. Benefits:
  * the numbers the LLM sees are serialized consistently,
  * the LLM's report is validated (it must fill the required fields),
  * the whole run can be dumped to JSON for downstream automation.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


Severity = Literal["critical", "high", "medium", "low"]

SemanticType = Literal[
    "numeric_continuous",
    "numeric_discrete",
    "categorical",
    "boolean",
    "datetime",
    "text",
    "id",
    "constant",
    "empty",
    "unknown",
]


# --------------------------------------------------------------------------- #
# Per-column profile
# --------------------------------------------------------------------------- #
class NumericStats(BaseModel):
    mean: Optional[float] = None
    std: Optional[float] = None
    minimum: Optional[float] = None
    q1: Optional[float] = None
    median: Optional[float] = None
    q3: Optional[float] = None
    maximum: Optional[float] = None
    skew: Optional[float] = None
    kurtosis: Optional[float] = None  # excess kurtosis
    n_zeros: int = 0
    n_negative: int = 0
    n_infinite: int = 0
    outlier_count_iqr: int = 0
    outlier_count_mad: int = 0
    outlier_rate: float = 0.0  # max of the two methods, over non-null


class CategoricalStats(BaseModel):
    top_values: dict[str, int] = Field(default_factory=dict)
    n_rare_categories: int = 0
    imbalance_ratio: Optional[float] = None  # most common / least common count
    has_inconsistent_labels: bool = False    # e.g. "US" vs " us " vs "Us"


class DatetimeStats(BaseModel):
    minimum: Optional[str] = None
    maximum: Optional[str] = None
    range_days: Optional[float] = None
    is_monotonic: Optional[bool] = None
    n_gaps: Optional[int] = None


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic_type: SemanticType
    count: int                 # non-null count
    null_count: int
    null_rate: float
    n_unique: int
    unique_rate: float         # n_unique / total rows
    memory_bytes: int = 0
    sample_values: list[str] = Field(default_factory=list)

    numeric: Optional[NumericStats] = None
    categorical: Optional[CategoricalStats] = None
    datetime: Optional[DatetimeStats] = None

    # For object columns masquerading as something else
    pct_numeric_coercible: Optional[float] = None
    pct_datetime_coercible: Optional[float] = None
    has_mixed_types: bool = False


class DatasetProfile(BaseModel):
    n_rows: int
    n_cols: int
    memory_mb: float
    n_duplicate_rows: int
    duplicate_row_rate: float
    n_constant_columns: int
    n_fully_null_columns: int
    sampled: bool = False       # were expensive analyses run on a sample?
    sample_note: Optional[str] = None
    columns: list[ColumnProfile] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Deeper analyses
# --------------------------------------------------------------------------- #
class CorrelationPair(BaseModel):
    a: str
    b: str
    pearson: Optional[float] = None
    spearman: Optional[float] = None


class MulticollinearityFlag(BaseModel):
    column: str
    vif: float


class CorrelationAnalysis(BaseModel):
    method_note: str = ""
    top_pairs: list[CorrelationPair] = Field(default_factory=list)
    redundant_pairs: list[CorrelationPair] = Field(default_factory=list)  # |r|>=corr_high
    high_vif: list[MulticollinearityFlag] = Field(default_factory=list)


class MissingnessAnalysis(BaseModel):
    columns_with_missing: dict[str, float] = Field(default_factory=dict)
    co_missing_pairs: list[CorrelationPair] = Field(default_factory=list)  # spearman on null masks
    note: str = ""


class TargetAnalysis(BaseModel):
    target: str
    task_type: Literal["classification", "regression", "unknown"]
    # classification
    class_distribution: Optional[dict[str, int]] = None
    minority_class_rate: Optional[float] = None
    n_classes: Optional[int] = None
    # regression
    target_skew: Optional[float] = None
    target_summary: Optional[NumericStats] = None
    # both
    feature_associations: list[CorrelationPair] = Field(default_factory=list)
    leakage_suspects: list[str] = Field(default_factory=list)
    note: str = ""


class Issue(BaseModel):
    """A deterministically detected data-quality / modeling concern."""

    column: Optional[str] = None
    category: str  # missingness | outliers | skew | kurtosis | dtype | cardinality |
    #                duplicates | constant | correlation | multicollinearity |
    #                leakage | imbalance | inconsistent_labels | mixed_types
    severity: Severity
    detail: str
    metric: Optional[float] = None
    recommendation: Optional[str] = None


class AnalysisResult(BaseModel):
    """Everything the deterministic layer knows. Passed to the LLM and the report."""

    dataset_description: str
    profile: DatasetProfile
    issues: list[Issue] = Field(default_factory=list)
    correlations: Optional[CorrelationAnalysis] = None
    missingness: Optional[MissingnessAnalysis] = None
    target_analysis: Optional[TargetAnalysis] = None


# --------------------------------------------------------------------------- #
# LLM-produced narrative report (the agent's synthesis)
# --------------------------------------------------------------------------- #
class ReportFinding(BaseModel):
    title: str
    severity: Severity
    columns: list[str] = Field(default_factory=list)
    what: str = Field(description="What the issue is, grounded in the statistics.")
    why_it_matters: str = Field(description="Impact on analysis or modeling.")
    recommendation: str = Field(description="Specific, actionable next step.")


class NarrativeReport(BaseModel):
    executive_summary: str = Field(
        description="3-5 sentences a stakeholder can read. Lead with the verdict."
    )
    modeling_readiness: Literal["ready", "minor_fixes", "significant_work", "not_ready"]
    dataset_overview: str
    key_findings: list[ReportFinding] = Field(
        description="Prioritized, most important first. Ground every claim in the stats."
    )
    recommended_next_steps: list[str] = Field(
        description="Ordered, concrete actions. 3-7 items."
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Things a human must decide or that the data cannot answer.",
    )
    not_checked: list[str] = Field(
        default_factory=list,
        description="Honest list of analyses NOT performed (limits of this run).",
    )
