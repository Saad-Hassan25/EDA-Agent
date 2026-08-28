<!-- Project cover -->
<p align="center">
  <img src="./project-cover.svg" alt="Automated EDA Agent cover" width="100%" />
</p>

> **Python / OpenRouter** — An agentic exploratory-data-analysis workflow with deterministic statistics and model-assisted interpretation.

## Project snapshot

- Profiles datasets, spots quality risks, explores suspicious columns, and produces a reproducible report.
- Includes a root-level <a href="./project-cover.svg">project-cover.svg</a>, a scalable project cover graphic for this repository.

---

# Automated EDA Agent

An **agentic** exploratory-data-analysis pipeline that does what a principal data
scientist does on day one with a new dataset: profile it, find the problems that
will bite you later, prioritize them by impact, and write up the findings — then
get out of the way so a human can decide.

It is powered by **OpenRouter** (any tool-calling model) and built on one core
principle:

> **Numbers come from code, judgment comes from the model.**
> Every statistic is computed deterministically with pandas/numpy/scipy and is
> exactly reproducible. The LLM never computes a number — it reasons over the
> numbers, decides what matters, and writes the report.

## Why this over the prototype

The original prototype computed a handful of per-column stats and made a single
LLM call. This version is a real pipeline:

| Capability | Prototype | This agent |
|---|---|---|
| Statistical layer | null rate, skew, dtype | + kurtosis, robust outliers (IQR **and** MAD), zeros/negatives, cardinality, duplicates, constants, mixed types, memory |
| Semantic typing | dtype only | infers id / categorical / numeric / boolean / datetime / text, and numbers/dates hiding in string columns |
| Cross-column | none | Pearson **and** Spearman correlations, redundancy, VIF multicollinearity, **co-missingness** patterns |
| Target-aware | none | task-type inference, class imbalance, feature associations (η / Cramér's V / point-biserial), **target-leakage detection** |
| Agent | 1 fixed LLM call | true **ReAct loop** — the model drills into suspicious columns via tools before reporting |
| Output | Markdown string | validated Markdown **+ JSON** + charts (missingness, correlation heatmap, distributions, target) |
| Robustness | none | multi-format loading, sampling for large data, graceful degradation, **works fully without an LLM** |
| Provider | OpenAI hardcoded | **OpenRouter** (model-agnostic) |

## Install

```bash
git clone https://github.com/<your-org>/eda-agent.git
cd eda-agent

# Option A — install as a package (adds the `eda-agent` command)
pip install -e .                        # or: pip install -e ".[parquet,excel,dev]"

# Option B — just the dependencies
pip install -r requirements.txt

cp .env.example .env                     # then add your OPENROUTER_API_KEY
```

## Quick start

Once installed, use the `eda-agent` command (or `python -m eda_agent` without
installing):

```bash
# Built-in synthetic dataset with planted issues (great first run)
eda-agent --demo

# Your data, supervised (target-aware)
eda-agent data.csv --target churned --description "Customer churn data"

# No API key / offline — full deterministic report, no LLM narrative
eda-agent data.csv --no-llm
```

Outputs land in `eda_output/`: `report.md`, `report.json`, and `charts/`.

## Project layout

```
eda-agent/                 # this repo
├── eda_agent/             # the importable package
│   ├── config.py          # thresholds + OpenRouter settings
│   ├── profiling.py       # semantic types + per-column stats
│   ├── analysis.py        # correlations/VIF, missingness, target/leakage, issues
│   ├── agent.py           # the ReAct loop (+ deterministic fallback)
│   ├── llm.py             # OpenRouter client
│   ├── tools.py           # the agent's investigation tools
│   ├── visualize.py       # matplotlib charts
│   ├── report.py          # Markdown + JSON assembly
│   ├── cli.py             # `eda-agent` entry point
│   └── sample_data.py     # synthetic demo dataset (used by --demo)
├── examples/              # standalone usage examples
├── tests/                 # deterministic + stubbed-ReAct tests
├── Agent 1.md             # original design doc / prototype
├── pyproject.toml         # packaging + `eda-agent` console script
├── requirements.txt
└── .env.example
```

### As a library

```python
import pandas as pd
from eda_agent import run_eda, Settings

df = pd.read_csv("data.csv")
analysis, narrative, source = run_eda(df, Settings.from_env(), target="churned")
print(narrative.executive_summary)
for f in narrative.key_findings:
    print(f.severity, f.title, "->", f.recommendation)
```

## How the agent works

```
                deterministic (exact, reproducible)          agentic (judgment)
 data ─► profile_dataset ─► run_analysis ──────► compact summary ─► ReAct loop ─► submit_report
          per-column        correlations/VIF                         │  tools: get_column_detail,
          stats             missingness                              │  detect_outliers, crosstab,
                            target/leakage                           │  group_stats, get_correlations…
                            issue detection                          ▼
                                   └──────────────────────────► report.md + report.json + charts
```

1. **Profile & analyze** — all statistics and a first pass of issue detection run
   in Python. This alone produces a complete report (`--no-llm`).
2. **Investigate** — the LLM gets a compact summary and calls tools to drill into
   the columns that look risky. It cannot fabricate numbers; it can only read what
   the tools return.
3. **Report** — the loop ends when the model calls `submit_report`, whose output
   is validated against a Pydantic schema (invalid → the model is asked to fix it).

## Configuration

Thresholds that define "what counts as a problem" live in
[eda_agent/config.py](eda_agent/config.py) (`Thresholds`) — documented and tunable.
Runtime/LLM settings (`Settings`) read from environment / `.env`:

| Env var | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | — | required for LLM runs |
| `OPENROUTER_MODEL` | `anthropic/claude-sonnet-4` | any tool-calling model on OpenRouter |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | override for proxies |

Key CLI flags: `--target`, `--no-llm`, `--no-charts`, `--privacy` (never send raw
values to the LLM), `--model`, `--max-steps`, `--output`.

## What it deliberately does **not** do

Honest limits (also listed in every report): it does not build models, run causal
analysis, or search feature interactions. It flags candidates for human review —
it does not decide to drop your data.

## Tests

```bash
python -m pytest tests/            # if pytest is installed
# or, with no test dependencies:
python tests/test_profiling.py
python tests/test_agent.py
```
