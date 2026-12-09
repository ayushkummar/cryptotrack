import pandas as pd

raw = pd.read_csv("data/raw/BTC.csv")
features = pd.read_parquet("data/processed/BTC_features.parquet")

raw["timestamp"] = pd.to_datetime(raw["timestamp"])
features["timestamp"] = pd.to_datetime(features["timestamp"])

print("Latest raw BTC dates:")
print(raw[["timestamp", "close"]].tail(8).to_string(index=False))

print("\nLatest processed BTC dates:")
print(features[["timestamp", "future_return_1d",
                "future_return_3d", "future_return_5d"]].tail(8).to_string(index=False))

print("\nMissing values in latest raw rows:")
print(raw.tail(8).isna().sum().to_string())

print("\nMissing values in latest processed rows:")
print(features.tail(8).isna().sum().to_string())
