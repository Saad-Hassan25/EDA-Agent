"""The EDA agent: a ReAct loop over the investigation tools.

Flow:
  1. Compute the full deterministic analysis (numbers are exact & reproducible).
  2. Hand the LLM a *compact* summary and let it decide what to drill into by
     calling tools (get_column_detail, detect_outliers, crosstab, ...).
  3. The loop ends when the model calls `submit_report`; we validate its output
     with Pydantic and, if invalid, hand the error back so it can correct.

If the LLM is disabled or unavailable, a rule-based narrative is produced instead
so the pipeline always yields a complete report.
"""

from __future__ import annotations

import json

import pandas as pd

from .analysis import run_analysis
from .config import Settings
from .llm import LLMClient, LLMError
from .schemas import AnalysisResult, NarrativeReport, ReportFinding
from .tools import ToolContext, all_tools, dispatch

_SYSTEM_PROMPT = """You are a principal data scientist performing exploratory data \
analysis before any modeling. You are rigorous, skeptical, and practical.

All statistics have already been computed deterministically and are available \
through tools. You must NEVER invent or estimate a number — obtain every figure \
by calling a tool. Your job is judgment: decide what matters, investigate the \
suspicious parts, and separate real problems from noise.

Method:
- Start from the summary you are given. Form hypotheses about likely issues \
(leakage, imbalance, skew, redundancy, mis-typed columns, structural missingness).
- Use the tools to confirm or dismiss them. Drill into the highest-impact columns; \
do not enumerate every column. Prefer a few decisive checks over many shallow ones.
- Weigh issues by their effect on downstream analysis/modeling, not by count.
- When done, call submit_report exactly once. Ground every claim in figures you \
retrieved. Be direct and prioritize actionability over completeness."""


# --------------------------------------------------------------------------- #
# Compact summary for the LLM (token-efficient; detail is available via tools)
# --------------------------------------------------------------------------- #
def compact_summary(analysis: AnalysisResult) -> dict:
    p = analysis.profile
    cols = []
    for c in p.columns:
        entry = {
            "name": c.name, "type": c.semantic_type, "dtype": c.dtype,
            "null_rate": c.null_rate, "n_unique": c.n_unique,
        }
        if c.numeric:
            entry["num"] = {
                "mean": c.numeric.mean, "std": c.numeric.std,
                "min": c.numeric.minimum, "max": c.numeric.maximum,
                "skew": c.numeric.skew, "outlier_rate": c.numeric.outlier_rate,
            }
        if c.sample_values:
            entry["examples"] = c.sample_values[:5]
        cols.append(entry)

    counts: dict[str, int] = {}
    for i in analysis.issues:
        counts[i.severity] = counts.get(i.severity, 0) + 1

    summary = {
        "dataset": {
            "rows": p.n_rows, "cols": p.n_cols, "memory_mb": p.memory_mb,
            "duplicate_rows": p.n_duplicate_rows,
            "duplicate_rate": p.duplicate_row_rate,
            "constant_columns": p.n_constant_columns,
            "fully_null_columns": p.n_fully_null_columns,
            "sampled": p.sampled,
        },
        "issue_counts": counts,
        "top_issues": [
            f"[{i.severity}] {i.column or 'dataset'}: {i.category} — {i.detail}"
            for i in analysis.issues[:15]
        ],
        "columns": cols,
    }
    if analysis.correlations and analysis.correlations.top_pairs:
        summary["top_correlations"] = [
            {"pair": f"{c.a}~{c.b}", "pearson": c.pearson}
            for c in analysis.correlations.top_pairs[:8]
        ]
    if analysis.correlations and analysis.correlations.high_vif:
        summary["high_vif"] = [
            {"column": f.column, "vif": f.vif} for f in analysis.correlations.high_vif
        ]
    if analysis.target_analysis:
        ta = analysis.target_analysis
        summary["target"] = {
            "target": ta.target, "task_type": ta.task_type,
            "minority_class_rate": ta.minority_class_rate,
            "n_classes": ta.n_classes, "target_skew": ta.target_skew,
            "leakage_suspects": ta.leakage_suspects,
            "top_associations": [
                {"feature": a.b, "assoc": a.pearson} for a in ta.feature_associations[:8]
            ],
        }
    return summary


# --------------------------------------------------------------------------- #
# Rule-based fallback narrative (no LLM)
# --------------------------------------------------------------------------- #
def deterministic_narrative(analysis: AnalysisResult) -> NarrativeReport:
    p = analysis.profile
    issues = analysis.issues
    n_crit = sum(i.severity == "critical" for i in issues)
    n_high = sum(i.severity == "high" for i in issues)
    n_med = sum(i.severity == "medium" for i in issues)

    if n_crit:
        readiness = "not_ready"
    elif n_high >= 3:
        readiness = "significant_work"
    elif n_high or n_med:
        readiness = "minor_fixes"
    else:
        readiness = "ready"

    type_counts: dict[str, int] = {}
    for c in p.columns:
        type_counts[c.semantic_type] = type_counts.get(c.semantic_type, 0) + 1
    type_str = ", ".join(f"{v} {k}" for k, v in sorted(type_counts.items()))

    findings: list[ReportFinding] = []
    for i in issues:
        if i.severity in ("critical", "high", "medium") and len(findings) < 10:
            findings.append(ReportFinding(
                title=f"{i.category.replace('_', ' ').title()}"
                      + (f" — {i.column}" if i.column else ""),
                severity=i.severity,
                columns=[i.column] if i.column else [],
                what=i.detail,
                why_it_matters="Affects data quality and/or model validity (see recommendation).",
                recommendation=i.recommendation or "Review and remediate.",
            ))

    # Pull recommendations by descending severity until we have a useful list.
    steps: list[str] = []
    seen: set[str] = set()
    for tier in ("critical", "high", "medium"):
        for i in issues:
            if i.severity == tier and i.recommendation and i.recommendation not in seen:
                seen.add(i.recommendation)
                steps.append(i.recommendation)
                if len(steps) >= 7:
                    break
        if len(steps) >= 7:
            break
    if not steps:
        steps = ["No blocking issues detected; proceed to feature engineering and a baseline model."]

    summary = (
        f"Dataset has {p.n_rows:,} rows x {p.n_cols} columns. "
        f"Detected {n_crit} critical, {n_high} high, and {n_med} medium issues. "
        f"Modeling readiness: {readiness.replace('_', ' ')}."
    )
    return NarrativeReport(
        executive_summary=summary,
        modeling_readiness=readiness,
        dataset_overview=(
            f"{p.n_rows:,} rows, {p.n_cols} columns ({type_str}). "
            f"{p.n_duplicate_rows:,} duplicate rows; {p.n_constant_columns} constant, "
            f"{p.n_fully_null_columns} fully-null columns."
        ),
        key_findings=findings,
        recommended_next_steps=steps,
        open_questions=[],
        not_checked=[
            "Narrative generated by rules (no LLM). Statistical analysis is complete.",
            "No causal analysis, feature-interaction search, or automated modeling was performed.",
        ],
    )


# --------------------------------------------------------------------------- #
# ReAct loop
# --------------------------------------------------------------------------- #
def _assistant_to_dict(msg) -> dict:
    d: dict = {"role": "assistant", "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        d["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ]
    return d


def _run_react(analysis: AnalysisResult, ctx: ToolContext, settings: Settings) -> NarrativeReport:
    client = LLMClient(settings)
    tools = all_tools()
    messages: list[dict] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content":
            f"Dataset description: {analysis.dataset_description}\n\n"
            f"Compact profile summary (call tools for detail):\n"
            f"{json.dumps(compact_summary(analysis), default=str)}\n\n"
            f"Investigate the important issues, then call submit_report."},
    ]

    for step in range(settings.max_steps):
        force_last = step == settings.max_steps - 1
        msg = client.chat(
            messages, tools=tools,
            tool_choice=({"type": "function", "function": {"name": "submit_report"}}
                         if force_last else "auto"),
        )
        messages.append(_assistant_to_dict(msg))

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # Model answered in prose; steer it to finalize.
            messages.append({"role": "user",
                             "content": "Finalize now by calling submit_report."})
            continue

        report: NarrativeReport | None = None
        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                result = {"error": f"Invalid JSON arguments: {exc}"}
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "name": name, "content": json.dumps(result)})
                continue

            if name == "submit_report":
                try:
                    report = NarrativeReport.model_validate(args)
                    result = {"status": "accepted"}
                except Exception as exc:  # validation error -> let the model fix it
                    report = None
                    result = {"error": f"Report failed validation: {exc}"}
            else:
                result = dispatch(name, args, ctx)

            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "name": name, "content": json.dumps(result, default=str)})

        if report is not None:
            return report

    # Exhausted steps without a valid report — fall back to the rule-based one.
    return deterministic_narrative(analysis)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_eda(
    df: pd.DataFrame,
    settings: Settings,
    target: str | None = None,
    description: str = "",
) -> tuple[AnalysisResult, NarrativeReport, str]:
    """Run the full pipeline. Returns (analysis, narrative, narrative_source)."""
    analysis = run_analysis(df, settings, target=target, description=description)

    if not settings.use_llm:
        return analysis, deterministic_narrative(analysis), "deterministic (--no-llm)"

    ctx = ToolContext(df=df, settings=settings, analysis=analysis)
    try:
        narrative = _run_react(analysis, ctx, settings)
        return analysis, narrative, f"LLM ({settings.model})"
    except LLMError as exc:
        # Never fail the run for an LLM problem — degrade gracefully.
        narrative = deterministic_narrative(analysis)
        narrative.not_checked.insert(0, f"LLM narrative unavailable: {exc}")
        return analysis, narrative, f"deterministic (LLM error: {exc})"
