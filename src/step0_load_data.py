"""Step 0: read the raw CSV once and save a typed parquet copy.

Nothing is filtered or dropped here. Output: data/processed/bond_returns.parquet
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bond_returns.csv"
OUT = ROOT / "data/processed/bond_returns.parquet"


def main():
    df = pd.read_csv(
        RAW,
        dtype={"cusip": "string", "rating_group": "category"},
        parse_dates=["date"],
    )
    # permno is an integer ID stored as float because of missing values
    df["permno"] = df["permno"].astype("Int64")
    df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
    df.to_parquet(OUT, index=False)
    print(f"rows={len(df):,} cols={df.shape[1]} -> {OUT}")
    print(df.dtypes)


if __name__ == "__main__":
    main()
