"""Render the analysis + narrative into a Markdown report and a JSON artifact.

The Markdown is for humans; the JSON is the full structured result for downstream
automation (dashboards, CI data-quality gates, diffing profiles over time).
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings
from .schemas import AnalysisResult, NarrativeReport
from .visualize import Chart

_READINESS_BADGE = {
    "ready": "🟢 Ready",
    "minor_fixes": "🟡 Minor fixes needed",
    "significant_work": "🟠 Significant work needed",
    "not_ready": "🔴 Not ready",
}
_SEV_EMOJI = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def render_markdown(
    analysis: AnalysisResult,
    narrative: NarrativeReport,
    charts: list[Chart],
    source: str,
    generated_at: str = "",
) -> str:
    p = analysis.profile
    L: list[str] = []
    L.append("# Exploratory Data Analysis Report")
    L.append("")
    L.append(f"**Dataset:** {analysis.dataset_description}  ")
    if generated_at:
        L.append(f"**Generated:** {generated_at}  ")
    L.append(f"**Narrative source:** {source}  ")
    L.append(f"**Modeling readiness:** {_READINESS_BADGE.get(narrative.modeling_readiness, narrative.modeling_readiness)}")
    L.append("")
    if p.sampled and p.sample_note:
        L.append(f"> ⚠️ {p.sample_note}")
        L.append("")

    # Executive summary
    L.append("## Executive summary")
    L.append("")
    L.append(narrative.executive_summary)
    L.append("")

    # Dataset overview
    L.append("## Dataset overview")
    L.append("")
    L.append(narrative.dataset_overview)
    L.append("")
    L.append(f"- **Rows × columns:** {p.n_rows:,} × {p.n_cols}")
    L.append(f"- **Memory:** {p.memory_mb:.2f} MB")
    L.append(f"- **Duplicate rows:** {p.n_duplicate_rows:,} ({p.duplicate_row_rate:.2%})")
    L.append(f"- **Constant columns:** {p.n_constant_columns}  |  **Fully-null columns:** {p.n_fully_null_columns}")
    L.append("")

    # Charts
    if charts:
        L.append("## Visualizations")
        L.append("")
        for c in charts:
            L.append(f"### {c.title}")
            L.append("")
            L.append(f"![{c.title}]({c.rel_path})")
            if c.caption:
                L.append("")
                L.append(f"*{c.caption}*")
            L.append("")

    # Key findings
    L.append("## Key findings")
    L.append("")
    if narrative.key_findings:
        for i, f in enumerate(narrative.key_findings, 1):
            cols = f" _(columns: {', '.join(f.columns)})_" if f.columns else ""
            L.append(f"### {i}. {_SEV_EMOJI.get(f.severity, '')} {f.title}{cols}")
            L.append("")
            L.append(f"- **What:** {f.what}")
            L.append(f"- **Why it matters:** {f.why_it_matters}")
            L.append(f"- **Recommendation:** {f.recommendation}")
            L.append("")
    else:
        L.append("_No prioritized findings were produced._")
        L.append("")

    # Recommended next steps
    L.append("## Recommended next steps")
    L.append("")
    for i, step in enumerate(narrative.recommended_next_steps, 1):
        L.append(f"{i}. {step}")
    L.append("")

    if narrative.open_questions:
        L.append("## Open questions for a human")
        L.append("")
        for q in narrative.open_questions:
            L.append(f"- {q}")
        L.append("")

    # Deterministic issue table
    L.append("## All detected issues (deterministic)")
    L.append("")
    if analysis.issues:
        L.append("| Severity | Column | Category | Detail | Recommendation |")
        L.append("|---|---|---|---|---|")
        for iss in analysis.issues:
            L.append(
                f"| {_SEV_EMOJI.get(iss.severity,'')} {iss.severity} | "
                f"{iss.column or '—'} | {iss.category} | {iss.detail} | "
                f"{iss.recommendation or ''} |"
            )
        L.append("")
    else:
        L.append("_No issues detected by the deterministic checks._")
        L.append("")

    # Correlations
    ca = analysis.correlations
    if ca and (ca.top_pairs or ca.high_vif):
        L.append("## Correlations & multicollinearity")
        L.append("")
        L.append(f"_{ca.method_note}_")
        L.append("")
        if ca.top_pairs:
            L.append("| Column A | Column B | Pearson | Spearman |")
            L.append("|---|---|---|---|")
            for pr in ca.top_pairs[:20]:
                L.append(f"| {pr.a} | {pr.b} | {_fmt(pr.pearson)} | {_fmt(pr.spearman)} |")
            L.append("")
        if ca.high_vif:
            L.append("**High multicollinearity (VIF):** " +
                     ", ".join(
                         f"{f.column} (VIF={'≥1000' if f.vif >= 1000 else f.vif})"
                         for f in ca.high_vif
                     ))
            L.append("")

    # Target analysis
    ta = analysis.target_analysis
    if ta:
        L.append("## Target analysis")
        L.append("")
        L.append(f"- **Target:** `{ta.target}`  |  **Task:** {ta.task_type}")
        if ta.task_type == "classification":
            L.append(f"- **Classes:** {ta.n_classes}  |  **Minority class rate:** {_fmt(ta.minority_class_rate)}")
            if ta.class_distribution:
                dist = ", ".join(f"{k}={v:,}" for k, v in ta.class_distribution.items())
                L.append(f"- **Distribution:** {dist}")
        elif ta.task_type == "regression":
            L.append(f"- **Target skew:** {_fmt(ta.target_skew)}")
        if ta.leakage_suspects:
            L.append(f"- **⚠️ Leakage suspects:** {', '.join(ta.leakage_suspects)}")
        if ta.feature_associations:
            L.append("")
            L.append("| Feature | Association with target |")
            L.append("|---|---|")
            for a in ta.feature_associations[:15]:
                L.append(f"| {a.b} | {_fmt(a.pearson)} |")
        if ta.note:
            L.append("")
            L.append(f"_{ta.note}_")
        L.append("")

    # Column profile appendix
    L.append("## Appendix: column profile")
    L.append("")
    L.append("| Column | Type | dtype | Null % | Unique | Mean | Std | Skew | Outlier % |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in p.columns:
        num = c.numeric
        L.append(
            f"| {c.name} | {c.semantic_type} | {c.dtype} | {c.null_rate:.1%} | "
            f"{c.n_unique:,} | {_fmt(num.mean) if num else ''} | "
            f"{_fmt(num.std) if num else ''} | {_fmt(num.skew) if num else ''} | "
            f"{f'{num.outlier_rate:.1%}' if num else ''} |"
        )
    L.append("")

    # Not checked
    if narrative.not_checked:
        L.append("## Limitations (not checked)")
        L.append("")
        for n in narrative.not_checked:
            L.append(f"- {n}")
        L.append("")

    L.append("---")
    L.append("*Generated by the EDA Agent. Statistics are computed deterministically; "
             "the narrative is produced by an LLM reasoning over those statistics.*")
    return "\n".join(L)


def write_outputs(
    analysis: AnalysisResult,
    narrative: NarrativeReport,
    charts: list[Chart],
    settings: Settings,
    output_dir: Path,
    source: str,
    generated_at: str = "",
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    md = render_markdown(analysis, narrative, charts, source, generated_at)
    md_path = output_dir / "report.md"
    md_path.write_text(md, encoding="utf-8")

    payload = {
        "meta": {
            "dataset_description": analysis.dataset_description,
            "generated_at": generated_at,
            "narrative_source": source,
            "settings": settings.to_dict(),
        },
        "analysis": analysis.model_dump(exclude_none=True),
        "narrative": narrative.model_dump(exclude_none=True),
        "charts": [{"title": c.title, "path": c.rel_path, "caption": c.caption} for c in charts],
    }
    json_path = output_dir / "report.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    return {"markdown": str(md_path), "json": str(json_path)}
