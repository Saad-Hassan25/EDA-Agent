"""Robust dataset loading from common formats.

Loading is where real EDA pipelines die (bad encodings, wrong separators,
missing optional deps). We fail loudly with actionable messages instead of a
raw stack trace.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _missing_dep(fmt: str, pkg: str) -> ImportError:
    return ImportError(
        f"Reading {fmt} files needs the optional package '{pkg}'. "
        f"Install it with: pip install {pkg}"
    )


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a DataFrame from CSV/TSV/Parquet/JSON/Excel/Feather by extension."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")

    suffix = p.suffix.lower()
    try:
        if suffix in {".csv", ".txt"}:
            return _read_csv(p, sep=",")
        if suffix in {".tsv", ".tab"}:
            return _read_csv(p, sep="\t")
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(p)
        if suffix in {".json",}:
            return pd.read_json(p)
        if suffix in {".jsonl", ".ndjson"}:
            return pd.read_json(p, lines=True)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(p)
        if suffix in {".feather",}:
            return pd.read_feather(p)
    except ImportError as exc:
        # pandas raises ImportError for missing pyarrow/openpyxl
        name = str(exc).lower()
        if "pyarrow" in name or "fastparquet" in name:
            raise _missing_dep("Parquet/Feather", "pyarrow") from exc
        if "openpyxl" in name or "xlrd" in name:
            raise _missing_dep("Excel", "openpyxl") from exc
        raise

    raise ValueError(
        f"Unsupported file type '{suffix}'. Supported: "
        ".csv .tsv .parquet .json .jsonl .xlsx .feather"
    )


def _read_csv(p: Path, sep: str) -> pd.DataFrame:
    """CSV read with an encoding fallback for the common Windows case."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(p, sep=sep, encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: let pandas raise its own informative error on utf-8.
    return pd.read_csv(p, sep=sep)
