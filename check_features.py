import pandas as pd
from pathlib import Path

folder = Path("data/processed")

for file in sorted(folder.glob("*_features.parquet")):
    df = pd.read_parquet(file)

    print("=" * 50)
    print(file.name)
    print("Latest:", df["timestamp"].max())
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    if "target_1d" in df.columns:
        print("Latest target_1d:", df["target_1d"].iloc[-1])
        print("Latest future_return_1d:", df["future_return_1d"].iloc[-1])
