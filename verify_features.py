import pandas as pd

assets = ["BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"]

for asset in assets:
    df = pd.read_parquet(
        f"data/processed/{asset}_features.parquet"
    )

    print(f"\n{asset}")
    print("Latest date:", df["timestamp"].max())
    print("Total rows:", len(df))
    print("Unknown 1-day targets:", df["target_1d"].isna().sum())

    print(df[[
        "timestamp",
        "target_1d",
        "target_3d",
        "target_5d"
    ]].tail(3).to_string(index=False))
