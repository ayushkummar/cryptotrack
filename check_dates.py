
from pathlib import Path
import pandas as pd

print("=" * 50)
print("RAW MARKET DATA")
print("=" * 50)

symbols = {"BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"}

for file in sorted(Path("data/raw").glob("*.csv")):
    if file.stem in symbols:
        df = pd.read_csv(file)

        if "timestamp" in df.columns:
            print(
                f"{file.stem}: Latest date = "
                f"{df['timestamp'].max()} | Rows = {len(df)}"
            )
        else:
            print(f"{file.name}: timestamp column not found")

print("\n" + "=" * 50)
print("PROCESSED FEATURE DATA")
print("=" * 50)

for file in sorted(Path("data/processed").glob("*_features.parquet")):
    df = pd.read_parquet(file)

    if "timestamp" in df.columns and not df.empty:
        print(
            f"{file.stem}: "
            f"{df['timestamp'].min()} -> {df['timestamp'].max()} "
            f"| Rows = {len(df)}"
        )
    else:
        print(f"{file.name}: Empty data or timestamp column missing")
