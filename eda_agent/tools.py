"""Tools the ReAct agent can call to investigate the dataset.

Two kinds of tools:
  * views into the already-computed deterministic analysis (cheap lookups), and
  * on-demand computations the agent requests when it wants to drill deeper
    (outlier examples, crosstabs, grouped statistics, real sample values).

Every tool returns a compact, JSON-serializable dict. The agent decides which to
call; the numbers always come from these functions, never from the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import Settings
from .schemas import AnalysisResult
from .stats_utils import iqr_outliers, mad_outliers, maybe_sample


@dataclass
class ToolContext:
    df: pd.DataFrame
    settings: Settings
    analysis: AnalysisResult

    def frame(self) -> pd.DataFrame:
        """Sampled frame for heavy on-demand computations (deterministic seed)."""
        work, _, _ = maybe_sample(
            self.df,
            self.settings.sample_over_rows,
            self.settings.sample_size,
            self.settings.random_seed,
        )
        return work


def _err(msg: str) -> dict[str, Any]:
    return {"error": msg}


def _known_columns(ctx: ToolContext) -> list[str]:
    return [c.name for c in ctx.analysis.profile.columns]


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #
def get_column_detail(ctx: ToolContext, column: str) -> dict[str, Any]:
    cp = next((c for c in ctx.analysis.profile.columns if c.name == column), None)
    if cp is None:
        return _err(f"Unknown column '{column}'. Known: {_known_columns(ctx)}")
    related = [i.model_dump(exclude_none=True) for i in ctx.analysis.issues
               if i.column == column]
    return {"profile": cp.model_dump(exclude_none=True), "issues": related}


def list_issues(ctx: ToolContext, severity: str | None = None) -> dict[str, Any]:
    issues = ctx.analysis.issues
    if severity:
        issues = [i for i in issues if i.severity == severity]
    return {"count": len(issues),
            "issues": [i.model_dump(exclude_none=True) for i in issues]}


def get_correlations(ctx: ToolContext, min_abs: float = 0.5) -> dict[str, Any]:
    ca = ctx.analysis.correlations
    if ca is None:
        return {"note": "No correlation analysis available."}
    pairs = [p.model_dump(exclude_none=True) for p in ca.top_pairs
             if abs(p.pearson or 0) >= min_abs]
    return {"method_note": ca.method_note, "pairs": pairs,
            "high_vif": [f.model_dump() for f in ca.high_vif]}


def get_missingness(ctx: ToolContext) -> dict[str, Any]:
    ma = ctx.analysis.missingness
    return ma.model_dump(exclude_none=True) if ma else {"note": "No missingness analysis."}


def get_target_analysis(ctx: ToolContext) -> dict[str, Any]:
    ta = ctx.analysis.target_analysis
    if ta is None:
        return {"note": "No target column was specified for this run."}
    return ta.model_dump(exclude_none=True)


def detect_outliers(ctx: ToolContext, column: str, max_examples: int = 10) -> dict[str, Any]:
    if column not in ctx.df.columns:
        return _err(f"Unknown column '{column}'. Known: {_known_columns(ctx)}")
    s = pd.to_numeric(ctx.df[column], errors="coerce").dropna()
    if s.empty:
        return _err(f"Column '{column}' has no numeric values.")
    arr = s.to_numpy(dtype="float64")
    n_iqr, lo, hi = iqr_outliers(arr)
    n_mad = mad_outliers(arr)
    examples: list[float] = []
    if lo is not None and hi is not None:
        mask = (arr < lo) | (arr > hi)
        extreme = np.sort(np.abs(arr[mask] - np.median(arr)))[::-1]
        vals = arr[mask]
        order = np.argsort(np.abs(vals - np.median(arr)))[::-1]
        examples = [round(float(v), 4) for v in vals[order][:max_examples]]
    return {
        "column": column, "n_values": int(arr.size),
        "iqr_fences": [round(lo, 4) if lo is not None else None,
                       round(hi, 4) if hi is not None else None],
        "n_outliers_iqr": n_iqr, "n_outliers_mad": n_mad,
        "outlier_rate": round(max(n_iqr, n_mad) / arr.size, 4),
        "example_outliers": examples,
    }


def sample_column_values(ctx: ToolContext, column: str, n: int = 10) -> dict[str, Any]:
    if ctx.settings.privacy_mode:
        return _err("privacy_mode is on; raw value sampling is disabled.")
    if column not in ctx.df.columns:
        return _err(f"Unknown column '{column}'. Known: {_known_columns(ctx)}")
    n = max(1, min(int(n), ctx.settings.max_sample_values))
    non_null = ctx.df[column].dropna()
    if non_null.empty:
        return {"column": column, "values": [], "note": "Column is entirely null."}
    vals = non_null.sample(min(n, len(non_null)), random_state=ctx.settings.random_seed)
    return {"column": column, "values": [str(v)[:100] for v in vals.tolist()]}


def crosstab(ctx: ToolContext, column_a: str, column_b: str, top: int = 8) -> dict[str, Any]:
    for c in (column_a, column_b):
        if c not in ctx.df.columns:
            return _err(f"Unknown column '{c}'. Known: {_known_columns(ctx)}")
    df = ctx.frame()
    a, b = df[column_a].astype(str), df[column_b].astype(str)
    top_a = a.value_counts().head(top).index
    top_b = b.value_counts().head(top).index
    ct = pd.crosstab(a[a.isin(top_a)], b[b.isin(top_b)], normalize="index")
    ct = (ct * 100).round(1)
    return {"column_a": column_a, "column_b": column_b,
            "row_normalized_pct": {str(idx): row.to_dict() for idx, row in ct.iterrows()},
            "note": f"Row-normalized % over the top {top} levels of each column."}


def group_stats(ctx: ToolContext, value_column: str, group_column: str, top: int = 10) -> dict[str, Any]:
    for c in (value_column, group_column):
        if c not in ctx.df.columns:
            return _err(f"Unknown column '{c}'. Known: {_known_columns(ctx)}")
    df = ctx.frame()
    v = pd.to_numeric(df[value_column], errors="coerce")
    if v.notna().sum() == 0:
        return _err(f"'{value_column}' is not numeric; group_stats needs a numeric value column.")
    g = pd.DataFrame({"g": df[group_column].astype(str), "v": v}).dropna()
    agg = g.groupby("g")["v"].agg(["count", "mean", "median", "std"]).round(4)
    agg = agg.sort_values("count", ascending=False).head(top)
    return {"value_column": value_column, "group_column": group_column,
            "groups": {str(idx): row.to_dict() for idx, row in agg.iterrows()}}


# --------------------------------------------------------------------------- #
# Tool registry (name -> callable)
# --------------------------------------------------------------------------- #
REGISTRY: dict[str, Callable[..., dict]] = {
    "get_column_detail": get_column_detail,
    "list_issues": list_issues,
    "get_correlations": get_correlations,
    "get_missingness": get_missingness,
    "get_target_analysis": get_target_analysis,
    "detect_outliers": detect_outliers,
    "sample_column_values": sample_column_values,
    "crosstab": crosstab,
    "group_stats": group_stats,
}


def dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    fn = REGISTRY.get(name)
    if fn is None:
        return _err(f"Unknown tool '{name}'.")
    try:
        return fn(ctx, **args)
    except TypeError as exc:
        return _err(f"Bad arguments for '{name}': {exc}")
    except Exception as exc:  # keep the loop alive; report the failure to the model
        return _err(f"Tool '{name}' failed: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# OpenAI/OpenRouter tool schemas
# --------------------------------------------------------------------------- #
def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


INVESTIGATION_TOOLS: list[dict] = [
    _fn("get_column_detail", "Full profile and detected issues for one column.",
        {"column": {"type": "string", "description": "Column name."}}, ["column"]),
    _fn("list_issues", "List deterministically detected issues, optionally filtered by severity.",
        {"severity": {"type": "string", "enum": ["critical", "high", "medium", "low"],
                      "description": "Optional severity filter."}}, []),
    _fn("get_correlations", "Correlated numeric pairs and high-VIF columns.",
        {"min_abs": {"type": "number", "description": "Minimum |Pearson r| to include (default 0.5)."}}, []),
    _fn("get_missingness", "Missingness rates and columns that go missing together.", {}, []),
    _fn("get_target_analysis", "Target task type, class balance/skew, feature associations, leakage suspects.", {}, []),
    _fn("detect_outliers", "IQR/MAD outlier counts, fences, and example extreme values for a numeric column.",
        {"column": {"type": "string"},
         "max_examples": {"type": "integer", "description": "Max example outlier values (default 10)."}},
        ["column"]),
    _fn("sample_column_values", "A few real example values from a column (to inspect formats/encoding).",
        {"column": {"type": "string"}, "n": {"type": "integer", "description": "How many (capped)."}},
        ["column"]),
    _fn("crosstab", "Row-normalized crosstab (%) between two categorical columns (top levels).",
        {"column_a": {"type": "string"}, "column_b": {"type": "string"},
         "top": {"type": "integer", "description": "Top N levels per column (default 8)."}},
        ["column_a", "column_b"]),
    _fn("group_stats", "count/mean/median/std of a numeric column grouped by a categorical column.",
        {"value_column": {"type": "string"}, "group_column": {"type": "string"},
         "top": {"type": "integer", "description": "Top N groups by size (default 10)."}},
        ["value_column", "group_column"]),
]


# The single terminating tool. Its arguments mirror NarrativeReport so we can
# validate them with Pydantic. Hand-written (no $ref) for cross-provider safety.
_FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "columns": {"type": "array", "items": {"type": "string"}},
        "what": {"type": "string", "description": "The issue, grounded in specific statistics."},
        "why_it_matters": {"type": "string", "description": "Impact on analysis/modeling."},
        "recommendation": {"type": "string", "description": "Specific, actionable next step."},
    },
    "required": ["title", "severity", "what", "why_it_matters", "recommendation"],
    "additionalProperties": False,
}

SUBMIT_REPORT_TOOL = _fn(
    "submit_report",
    "Submit the final EDA report. Call this exactly once when your investigation "
    "is complete. Every claim must be grounded in statistics you obtained from the "
    "other tools — do not invent numbers.",
    {
        "executive_summary": {"type": "string",
            "description": "3-5 sentences leading with the verdict for a stakeholder."},
        "modeling_readiness": {"type": "string",
            "enum": ["ready", "minor_fixes", "significant_work", "not_ready"]},
        "dataset_overview": {"type": "string"},
        "key_findings": {"type": "array", "items": _FINDING_SCHEMA,
            "description": "Prioritized, most important first."},
        "recommended_next_steps": {"type": "array", "items": {"type": "string"},
            "description": "Ordered, concrete actions (3-7)."},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "not_checked": {"type": "array", "items": {"type": "string"},
            "description": "Analyses NOT performed (honest limitations)."},
    },
    ["executive_summary", "modeling_readiness", "dataset_overview",
     "key_findings", "recommended_next_steps"],
)


def all_tools() -> list[dict]:
    return INVESTIGATION_TOOLS + [SUBMIT_REPORT_TOOL]
