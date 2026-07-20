"""Write the built-in synthetic demo dataset to a CSV.

The data generator itself lives in the package (`eda_agent.sample_data`) so that
`eda-agent --demo` works after a pip install. This script is just a convenience
example of producing a file you can then feed to the agent:

    python examples/generate_sample.py
    python -m eda_agent sample_data.csv --target churned
"""

from __future__ import annotations

from eda_agent.sample_data import make_sample

if __name__ == "__main__":
    df = make_sample()
    out = "sample_data.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df):,} rows).")
