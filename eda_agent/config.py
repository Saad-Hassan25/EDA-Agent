"""Central configuration for the EDA agent.

Design principle: every threshold that decides "is this a problem?" lives here,
documented and tunable, instead of being scattered as magic numbers. A principal
data scientist should be able to read this file and understand exactly what the
agent considers an issue and why.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Minimal .env loader (no hard dependency on python-dotenv)
# --------------------------------------------------------------------------- #
def load_dotenv(path: str | os.PathLike[str] = ".env") -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (no overwrite).

    Kept dependency-free on purpose. If python-dotenv is installed it will work
    too, but we don't require it.
    """
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


# --------------------------------------------------------------------------- #
# Statistical thresholds — the "editorial policy" of the agent
# --------------------------------------------------------------------------- #
@dataclass
class Thresholds:
    # Missingness (fraction of rows null)
    null_rate_high: float = 0.20      # >20% missing -> high severity
    null_rate_medium: float = 0.05    # >5%  missing -> medium severity

    # Skew (absolute value of Fisher-Pearson skewness)
    skew_high: float = 5.0            # extreme; transform strongly advised
    skew_medium: float = 1.0          # moderate; worth a look for linear models

    # Kurtosis (excess kurtosis; heavy tails)
    kurtosis_high: float = 10.0

    # Outliers (share of non-null values flagged)
    outlier_rate_high: float = 0.10   # >10% flagged is a lot
    outlier_rate_medium: float = 0.01

    # Cardinality
    id_unique_rate: float = 0.98      # ~unique per row -> likely an identifier
    high_cardinality_abs: int = 50    # categorical with many levels
    high_cardinality_rate: float = 0.5  # levels / rows
    rare_category_rate: float = 0.01  # a level covering <1% of rows is "rare"

    # Correlation / multicollinearity
    corr_high: float = 0.90           # |r| above this -> redundancy warning
    corr_report: float = 0.50         # pairs worth mentioning in the report
    vif_high: float = 10.0            # classic multicollinearity rule of thumb

    # Target leakage (feature almost perfectly predicts target)
    leakage_corr: float = 0.98
    leakage_auc: float = 0.995

    # Class imbalance (minority class share for classification target)
    imbalance_severe: float = 0.01    # <1% minority -> severe
    imbalance_moderate: float = 0.10  # <10% minority -> moderate

    # Object columns that are really numbers/dates in disguise
    coercible_rate: float = 0.90      # >=90% of values parse -> mis-typed column

    # Duplicate rows
    duplicate_rows_medium: float = 0.001  # any duplicates worth noting


@dataclass
class Settings:
    """Runtime settings: I/O, sampling, privacy, and the LLM connection."""

    # --- OpenRouter (OpenAI-compatible endpoint) ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Any tool-calling-capable model on OpenRouter. Overridable via env.
    # Default is deliberately NOT an OpenAI model.
    model: str = "anthropic/claude-sonnet-4"
    temperature: float = 0.1          # low: consistent, structured reasoning
    max_tokens: int = 4096
    request_timeout: float = 120.0
    # Optional attribution headers OpenRouter uses for its leaderboards.
    site_url: str = ""
    app_name: str = "eda-agent"

    # --- Agent loop ---
    max_steps: int = 12               # max tool-calling rounds before forcing report
    use_llm: bool = True              # False -> deterministic-only report

    # --- Sampling / performance ---
    # For datasets larger than this many rows, expensive per-value analyses run on
    # a random sample (the report says so). Profiling counts stay exact.
    sample_over_rows: int = 200_000
    sample_size: int = 100_000
    random_seed: int = 42

    # --- Privacy / payload budget sent to the LLM ---
    privacy_mode: bool = False        # True -> never send raw values/samples to LLM
    max_sample_values: int = 10       # cap on example values per column in payload
    max_top_categories: int = 10      # cap on category frequency lists

    # --- Visualization ---
    make_charts: bool = True
    max_dist_charts: int = 12         # cap number of distribution charts
    chart_dpi: int = 110

    # --- Output ---
    output_dir: str = "eda_output"

    thresholds: Thresholds = field(default_factory=Thresholds)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls, **overrides: Any) -> "Settings":
        """Build settings from environment variables, then apply overrides."""
        load_dotenv()
        s = cls(
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            model=os.getenv("OPENROUTER_MODEL", cls.model),
            site_url=os.getenv("OPENROUTER_SITE_URL", ""),
            app_name=os.getenv("OPENROUTER_APP_NAME", "eda-agent"),
        )
        for key, value in overrides.items():
            if value is None:
                continue
            if not hasattr(s, key):
                raise AttributeError(f"Unknown setting: {key}")
            setattr(s, key, value)
        return s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("openrouter_api_key", None)  # never serialize secrets
        return d
