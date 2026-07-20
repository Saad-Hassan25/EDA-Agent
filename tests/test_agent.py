"""ReAct-loop plumbing tests with a stubbed LLM client (no network / API key).

Verifies: tool calls are dispatched and fed back, submit_report is validated into
a NarrativeReport, and an invalid report triggers a correction round.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eda_agent.agent as agent_mod
from eda_agent.analysis import run_analysis
from eda_agent.config import Settings
from eda_agent.schemas import NarrativeReport
from eda_agent.tools import ToolContext
from eda_agent.sample_data import make_sample

SETTINGS = Settings(use_llm=True, make_charts=False, max_steps=8)

VALID_REPORT = {
    "executive_summary": "Leakage present; not ready for modeling.",
    "modeling_readiness": "not_ready",
    "dataset_overview": "6000 rows, 12 columns.",
    "key_findings": [{
        "title": "Target leakage",
        "severity": "critical",
        "columns": ["account_closed"],
        "what": "account_closed equals the target.",
        "why_it_matters": "Model would cheat.",
        "recommendation": "Remove account_closed.",
    }],
    "recommended_next_steps": ["Remove account_closed", "Cast last_purchase_amt to numeric"],
    "open_questions": [],
    "not_checked": ["modeling"],
}


def _tc(cid, name, args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _make_ctx():
    df = make_sample(n=1500)
    analysis = run_analysis(df, SETTINGS, target="churned", description="demo")
    return df, analysis, ToolContext(df=df, settings=SETTINGS, analysis=analysis)


def test_react_loop_happy_path(monkeypatch):
    df, analysis, ctx = _make_ctx()

    class Fake:
        def __init__(self, settings):
            self.i = 0

        def chat(self, messages, tools=None, tool_choice="auto", max_retries=4):
            self.i += 1
            if self.i == 1:
                return _msg(tool_calls=[_tc("1", "get_column_detail", {"column": "revenue"})])
            if self.i == 2:
                return _msg(tool_calls=[_tc("2", "detect_outliers", {"column": "revenue"})])
            if self.i == 3:
                return _msg(tool_calls=[_tc("3", "get_target_analysis", {})])
            return _msg(tool_calls=[_tc("4", "submit_report", VALID_REPORT)])

    monkeypatch.setattr(agent_mod, "LLMClient", Fake)
    report = agent_mod._run_react(analysis, ctx, SETTINGS)
    assert isinstance(report, NarrativeReport)
    assert report.modeling_readiness == "not_ready"
    assert report.key_findings[0].severity == "critical"


def test_react_loop_invalid_then_valid(monkeypatch):
    df, analysis, ctx = _make_ctx()
    bad = dict(VALID_REPORT)
    bad.pop("modeling_readiness")  # required field missing -> validation error

    class Fake:
        def __init__(self, settings):
            self.i = 0

        def chat(self, messages, tools=None, tool_choice="auto", max_retries=4):
            self.i += 1
            if self.i == 1:
                return _msg(tool_calls=[_tc("1", "submit_report", bad)])
            # after the validation error is fed back, submit a valid report
            return _msg(tool_calls=[_tc("2", "submit_report", VALID_REPORT)])

    monkeypatch.setattr(agent_mod, "LLMClient", Fake)
    report = agent_mod._run_react(analysis, ctx, SETTINGS)
    assert isinstance(report, NarrativeReport)
    assert report.executive_summary


def test_run_eda_with_stubbed_llm(monkeypatch):
    df = make_sample(n=1500)

    class Fake:
        def __init__(self, settings):
            pass

        def chat(self, messages, tools=None, tool_choice="auto", max_retries=4):
            return _msg(tool_calls=[_tc("1", "submit_report", VALID_REPORT)])

    monkeypatch.setattr(agent_mod, "LLMClient", Fake)
    analysis, narrative, source = agent_mod.run_eda(
        df, SETTINGS, target="churned", description="demo")
    assert isinstance(narrative, NarrativeReport)
    assert "LLM" in source


# ---- plain-python fallback runner (monkeypatch shim) --------------------- #
class _MP:
    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, val):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def undo(self):
        for obj, name, val in reversed(self._undo):
            setattr(obj, name, val)


def _run_all():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failures = 0
    for name, t in tests:
        mp = _MP()
        try:
            t(mp)
            print(f"PASS {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        finally:
            mp.undo()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
