"""Automated Exploratory Data Analysis agent.

A principled, agentic EDA pipeline:
  * deterministic profiling & statistics (pandas/numpy/scipy) — the numbers,
  * a ReAct agent over those statistics (OpenRouter) — the judgment,
  * a structured Markdown + JSON report with charts — the output.

Public API:
    from eda_agent import run_eda, Settings
    analysis, narrative, source = run_eda(df, Settings.from_env(), target="y")
"""

from __future__ import annotations

from .agent import run_eda
from .analysis import run_analysis
from .config import Settings, Thresholds
from .schemas import AnalysisResult, NarrativeReport

__all__ = [
    "run_eda",
    "run_analysis",
    "Settings",
    "Thresholds",
    "AnalysisResult",
    "NarrativeReport",
]

__version__ = "0.2.0"
