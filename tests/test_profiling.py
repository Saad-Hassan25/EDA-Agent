"""Tests for the deterministic layer (no LLM required).

Runnable two ways:
    python -m pytest tests/            # if pytest is installed
    python tests/test_profiling.py     # plain-Python fallback runner
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eda_agent.analysis import run_analysis
from eda_agent.config import Settings
from eda_agent.profiling import infer_semantic_type, profile_dataset

SETTINGS = Settings(use_llm=False, make_charts=False)
TH = SETTINGS.thresholds


def _prof(df):
    return {c.name: c for c in profile_dataset(df, SETTINGS).columns}


def test_semantic_types():
    df = pd.DataFrame({
        "id": np.arange(1000),
        "cont": np.random.default_rng(0).normal(size=1000),
        "cat": ["a", "b", "c"] * 333 + ["a"],
        "flag": [True, False] * 500,
        "num_str": [str(i) for i in range(1000)],
        "date_str": pd.date_range("2020-01-01", periods=1000).astype(str),
        "const": ["x"] * 1000,
        "empty": [None] * 1000,
    })
    p = _prof(df)
    assert p["id"].semantic_type == "id"
    assert p["cont"].semantic_type == "numeric_continuous"
    assert p["cat"].semantic_type == "categorical"
    assert p["flag"].semantic_type == "boolean"
    assert p["num_str"].semantic_type in ("numeric_continuous", "id")  # near-unique ints
    assert p["date_str"].semantic_type == "datetime"
    assert p["const"].semantic_type == "constant"
    assert p["empty"].semantic_type == "empty"


def test_null_rate_and_skew():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "skewed": rng.exponential(scale=100, size=2000),
        "hasnull": np.where(rng.random(2000) < 0.3, np.nan, 1.0),
    })
    p = _prof(df)
    assert abs(p["hasnull"].null_rate - 0.3) < 0.05
    assert p["skewed"].numeric.skew > 1.0  # exponential is right-skewed


def test_numeric_string_coercion_flagged():
    df = pd.DataFrame({"amount": [f"{i}.5" for i in range(500)]})
    res = run_analysis(df, SETTINGS)
    cats = {i.category for i in res.issues}
    assert "dtype" in cats


def test_correlation_redundancy():
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    df = pd.DataFrame({"x": x, "x_copy": x * 2 + rng.normal(0, 0.001, 2000),
                       "y": rng.normal(size=2000)})
    res = run_analysis(df, SETTINGS)
    assert res.correlations is not None
    assert any(abs(p.pearson or 0) >= TH.corr_high for p in res.correlations.redundant_pairs)


def test_target_leakage_and_imbalance():
    rng = np.random.default_rng(3)
    n = 4000
    target = (rng.random(n) < 0.05).astype(int)  # ~5% positive -> imbalanced
    df = pd.DataFrame({
        "feat": rng.normal(size=n),
        "leak": target.copy(),            # identical to target
        "y": target,
    })
    res = run_analysis(df, SETTINGS, target="y")
    assert res.target_analysis.task_type == "classification"
    assert "leak" in res.target_analysis.leakage_suspects
    cats = {(i.category, i.severity) for i in res.issues}
    assert ("leakage", "critical") in cats
    assert any(c == "imbalance" for c, _ in cats)


def test_inconsistent_labels():
    df = pd.DataFrame({"region": (["US", " us ", "EU"] * 400)})
    p = _prof(df)
    assert p["region"].categorical.has_inconsistent_labels


def _run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {t.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
