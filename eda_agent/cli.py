"""Command-line interface.

    python -m eda_agent data.csv --target churn --description "Customer churn data"
    python -m eda_agent data.parquet --no-llm            # deterministic only
    python -m eda_agent --demo                            # run on a built-in sample

Configuration precedence: CLI flags > environment / .env > defaults.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from .agent import run_eda
from .config import Settings
from .loader import load_dataset
from .report import write_outputs
from .visualize import generate_charts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eda_agent",
        description="Automated Exploratory Data Analysis agent (OpenRouter-backed).",
    )
    ap.add_argument("data", nargs="?", help="Path to a dataset (.csv/.parquet/.json/.xlsx/...).")
    ap.add_argument("--demo", action="store_true", help="Run on a built-in synthetic dataset.")
    ap.add_argument("--target", help="Optional target column for supervised analysis.")
    ap.add_argument("--description", default="", help="Short description of the dataset.")
    ap.add_argument("--output", help="Output directory (default: eda_output).")
    ap.add_argument("--model", help="OpenRouter model id (overrides OPENROUTER_MODEL).")
    ap.add_argument("--max-steps", type=int, help="Max agent tool-calling rounds.")
    ap.add_argument("--no-llm", action="store_true", help="Deterministic report only (no API calls).")
    ap.add_argument("--no-charts", action="store_true", help="Skip chart generation.")
    ap.add_argument("--privacy", action="store_true",
                    help="Privacy mode: never send raw values/samples to the LLM.")
    ap.add_argument("--sample-rows", type=int,
                    help="If a preview of the data is wanted, cap rows read (advanced).")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.data and not args.demo:
        build_parser().print_help()
        print("\nNothing to do. Provide a data file or use --demo.", file=sys.stderr)
        return 2

    settings = Settings.from_env(
        model=args.model,
        max_steps=args.max_steps,
        use_llm=not args.no_llm,
        make_charts=not args.no_charts,
        privacy_mode=args.privacy or None,
        output_dir=args.output,
    )

    # Load data
    if args.demo:
        from .sample_data import make_sample
        df = make_sample()
        description = args.description or "Synthetic retail transactions with data-quality issues (demo)."
        target = args.target or "churned"
    else:
        try:
            df = load_dataset(args.data)
        except Exception as exc:
            print(f"Failed to load '{args.data}': {exc}", file=sys.stderr)
            return 1
        description = args.description or f"Dataset loaded from {Path(args.data).name}"
        target = args.target

    if df.empty:
        print("Loaded dataset is empty.", file=sys.stderr)
        return 1

    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns.", file=sys.stderr)
    if settings.use_llm:
        print(f"Running agentic EDA via OpenRouter model '{settings.model}'...", file=sys.stderr)
    else:
        print("Running deterministic EDA (--no-llm)...", file=sys.stderr)

    # Run the pipeline
    try:
        analysis, narrative, source = run_eda(
            df, settings, target=target, description=description
        )
    except ValueError as exc:  # e.g. bad target column
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(settings.output_dir)
    charts = generate_charts(df, analysis, settings, output_dir)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    paths = write_outputs(analysis, narrative, charts, settings, output_dir,
                          source, generated_at)

    n_iss = len(analysis.issues)
    print(f"\nDone. Narrative source: {source}", file=sys.stderr)
    print(f"  {n_iss} issues detected | {len(charts)} charts | readiness: "
          f"{narrative.modeling_readiness}", file=sys.stderr)
    print(f"  Markdown: {paths['markdown']}", file=sys.stderr)
    print(f"  JSON:     {paths['json']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
