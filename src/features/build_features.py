from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
# This file is src/features/build_features.py.
# parents[2] resolves to the project root, regardless of
# the directory from which the script is launched.

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
TRENDS_DIR = RAW_DIR / "google_trends"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TWITTER_PATH = PROCESSED_DIR / "twitter_daily_sentiment.parquet"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"]

MARKET_FEATURES = [
    "return_1d",
    "return_3d",
    "return_7d",
    "volatility_7d",
    "volatility_14d",
    "volatility_30d",
    "sma_ratio_7",
    "sma_ratio_30",
    "volume_change",
    "rsi_14",
    "macd",
    "macd_signal",
]

TRENDS_FEATURES = [
    "google_trends",
    "google_trends_change",
    "google_trends_3m_avg",
]

TWITTER_FEATURES = [
    "tweet_count",
    "positive_count",
    "negative_count",
    "neutral_count",
    "positive_ratio",
    "negative_ratio",
    "neutral_ratio",
    "sentiment_mean",
    "sentiment_std",
    "sentiment_weighted",
    "B_sentiment",
    "B_star_sentiment",
    "B_double_star_sentiment",
    "engagement_mean",
    "engagement_total",
    "twitter_available",
    "twitter_sentiment_7d_avg",
    "twitter_sentiment_7d_change",
    "tweet_count_7d_avg",
]

MODEL_INPUT_FEATURES = MARKET_FEATURES + TRENDS_FEATURES + [
    "tweet_count",
    "positive_ratio",
    "negative_ratio",
    "neutral_ratio",
    "sentiment_mean",
    "sentiment_std",
    "sentiment_weighted",
    "B_sentiment",
    "B_star_sentiment",
    "B_double_star_sentiment",
    "engagement_mean",
    "engagement_total",
    "twitter_available",
    "twitter_sentiment_7d_avg",
    "twitter_sentiment_7d_change",
    "tweet_count_7d_avg",
]

TWITTER_RAW_COLUMNS = [
    "tweet_count",
    "positive_count",
    "negative_count",
    "neutral_count",
    "positive_ratio",
    "negative_ratio",
    "neutral_ratio",
    "sentiment_mean",
    "sentiment_std",
    "sentiment_weighted",
    "B_sentiment",
    "B_star_sentiment",
    "B_double_star_sentiment",
    "engagement_mean",
    "engagement_total",
]


# ---------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------

def validate_timestamp_column(df, source_name):
    if "timestamp" not in df.columns:
        raise ValueError(
            f"{source_name} must contain a 'timestamp' column."
        )

    df = df.copy()
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    df = df.dropna(subset=["timestamp"])
    return df


# ---------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------

def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(
        window=period,
        min_periods=period
    ).mean()

    avg_loss = loss.rolling(
        window=period,
        min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # Handle flat and consistently rising windows explicitly.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

    return rsi


def calculate_features(df):
    df = df.copy()

    df["return_1d"] = df["close"].pct_change(1)
    df["return_3d"] = df["close"].pct_change(3)
    df["return_7d"] = df["close"].pct_change(7)

    df["volatility_7d"] = df["return_1d"].rolling(7).std()
    df["volatility_14d"] = df["return_1d"].rolling(14).std()
    df["volatility_30d"] = df["return_1d"].rolling(30).std()

    df["sma_7"] = df["close"].rolling(7).mean()
    df["sma_30"] = df["close"].rolling(30).mean()

    df["sma_ratio_7"] = df["close"] / df["sma_7"]
    df["sma_ratio_30"] = df["close"] / df["sma_30"]

    df["volume_change"] = df["volume"].pct_change()
    df["rsi_14"] = calculate_rsi(df["close"])

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()

    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()

    return df


# ---------------------------------------------------------
# Google Trends
# ---------------------------------------------------------

def load_google_trends(asset):
    path = TRENDS_DIR / f"{asset}_trends.csv"

    if not path.exists():
        print(f"WARNING: Trends file not found: {path}")
        return None

    trends = pd.read_csv(path)
    trends = validate_timestamp_column(
        trends, f"Google Trends file for {asset}"
    )

    if "google_trends" not in trends.columns:
        raise ValueError(
            f"{path} must contain a 'google_trends' column."
        )

    trends["google_trends"] = pd.to_numeric(
        trends["google_trends"], errors="coerce"
    )

    trends = trends[
        trends["timestamp"] >= pd.Timestamp("2021-01-01")
    ].copy()

    trends = (
        trends.sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )

    trends["google_trends_change"] = (
        trends["google_trends"].pct_change()
    )

    # Retain the original project's three-observation rolling mean.
    trends["google_trends_3m_avg"] = (
        trends["google_trends"].rolling(3, min_periods=1).mean()
    )

    trends["google_trends_available"] = (
        trends["google_trends"].notna().astype(int)
    )

    return trends


def merge_trends(market_df, trends_df):
    market_df = market_df.sort_values("timestamp").copy()

    if trends_df is None or trends_df.empty:
        print("WARNING: Google Trends unavailable; using zero values.")
        market_df["google_trends"] = 0.0
        market_df["google_trends_change"] = 0.0
        market_df["google_trends_3m_avg"] = 0.0
        market_df["google_trends_available"] = 0
        return market_df

    trends_df = trends_df.sort_values("timestamp").copy()

    merged = pd.merge_asof(
        market_df,
        trends_df[
            [
                "timestamp",
                "google_trends",
                "google_trends_change",
                "google_trends_3m_avg",
                "google_trends_available",
            ]
        ],
        on="timestamp",
        direction="backward",
    )

    # Do not interpret unavailable source observations as genuine values.
    merged["google_trends_available"] = (
        merged["google_trends_available"].fillna(0).astype(int)
    )

    for column in TRENDS_FEATURES:
        merged[column] = merged[column].fillna(0.0)

    return merged


# ---------------------------------------------------------
# Twitter sentiment
# ---------------------------------------------------------

def add_empty_twitter_features(market_df):
    market_df = market_df.copy()

    for column in TWITTER_RAW_COLUMNS:
        market_df[column] = 0.0

    market_df["twitter_available"] = 0
    return market_df


def load_twitter():
    if not TWITTER_PATH.exists():
        print(
            "WARNING: Twitter sentiment file not found: "
            f"{TWITTER_PATH}"
        )
        return None

    twitter = pd.read_parquet(TWITTER_PATH)
    twitter = validate_timestamp_column(
        twitter, "Twitter sentiment file"
    )

    required = {"asset"}
    missing = required.difference(twitter.columns)
    if missing:
        raise ValueError(
            "Twitter sentiment file is missing columns: "
            f"{sorted(missing)}"
        )

    twitter = twitter[
        twitter["timestamp"] >= pd.Timestamp("2021-01-01")
    ].copy()

    twitter = twitter[twitter["asset"].isin(ASSETS)].copy()

    for column in TWITTER_RAW_COLUMNS:
        if column not in twitter.columns:
            twitter[column] = 0.0

        twitter[column] = pd.to_numeric(
            twitter[column], errors="coerce"
        )

    twitter = twitter.sort_values(
        ["asset", "timestamp"]
    )

    return twitter


def merge_twitter(market_df, twitter_df, asset):
    if twitter_df is None:
        print(f"WARNING: Twitter unavailable for {asset}.")
        return add_empty_twitter_features(market_df)

    asset_twitter = twitter_df[
        twitter_df["asset"] == asset
    ].copy()

    if asset_twitter.empty:
        print(f"WARNING: No Twitter observations for {asset}.")
        return add_empty_twitter_features(market_df)

    # Aggregate duplicate asset/date rows safely.
    asset_twitter = (
        asset_twitter
        .groupby("timestamp", as_index=False)[TWITTER_RAW_COLUMNS]
        .mean()
    )

    # A marker distinguishes a missing date from a real zero-tweet date.
    asset_twitter["twitter_available"] = 1

    market_df = market_df.copy()

    market_df = market_df.merge(
        asset_twitter,
        on="timestamp",
        how="left",
        suffixes=("", "_twitter"),
    )

    market_df["twitter_available"] = (
        market_df["twitter_available"].fillna(0).astype(int)
    )

    for column in TWITTER_RAW_COLUMNS:
        if column not in market_df.columns:
            market_df[column] = 0.0
        else:
            market_df[column] = market_df[column].fillna(0.0)

    return market_df


def add_twitter_rolling_features(df):
    df = df.copy()

    # The market data is daily. A seven-row rolling window therefore
    # represents seven consecutive daily observations after date cleanup.
    df["twitter_sentiment_7d_avg"] = (
        df["sentiment_weighted"]
        .rolling(7, min_periods=1)
        .mean()
    )

    df["twitter_sentiment_7d_change"] = (
        df["sentiment_weighted"]
        - df["sentiment_weighted"].shift(7)
    )

    df["tweet_count_7d_avg"] = (
        df["tweet_count"]
        .rolling(7, min_periods=1)
        .mean()
    )

    # The first seven-day change is unavailable; use zero while retaining
    # twitter_available as the source-coverage indicator.
    df["twitter_sentiment_7d_change"] = (
        df["twitter_sentiment_7d_change"].fillna(0.0)
    )

    return df


# ---------------------------------------------------------
# Targets
# ---------------------------------------------------------

def create_targets(df):
    df = df.copy()

    df["future_return_1d"] = (
        df["close"].shift(-1) / df["close"] - 1
    )

    df["future_return_3d"] = (
        df["close"].shift(-3) / df["close"] - 1
    )

    df["future_return_5d"] = (
        df["close"].shift(-5) / df["close"] - 1
    )

    # Unknown future returns remain NaN. They must never become DOWN labels.
    df["target_1d"] = (
        (df["future_return_1d"] > 0)
        .where(df["future_return_1d"].notna())
        .astype(float)
    )

    df["target_3d"] = (
        (df["future_return_3d"] > 0)
        .where(df["future_return_3d"].notna())
        .astype(float)
    )

    df["target_5d"] = (
        (df["future_return_5d"] > 0)
        .where(df["future_return_5d"].notna())
        .astype(float)
    )

    return df


# ---------------------------------------------------------
# Process one asset
# ---------------------------------------------------------

def process_asset(asset, twitter_df=None):
    market_path = RAW_DIR / f"{asset}.csv"

    if not market_path.exists():
        print(f"WARNING: Market file not found: {market_path}")
        return

    print(f"\nProcessing {asset}...")

    df = pd.read_csv(market_path)
    df = validate_timestamp_column(
        df, f"Market data file for {asset}"
    )

    required_market_columns = [
        "open", "high", "low", "close", "volume"
    ]
    missing = [
        column for column in required_market_columns
        if column not in df.columns
    ]
    if missing:
        raise ValueError(
            f"{market_path} is missing columns: {missing}"
        )

    for column in required_market_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = (
        df.sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )

    df = df[
        df["timestamp"] >= pd.Timestamp("2021-01-01")
    ].copy()

    # Market features
    df = calculate_features(df)

    # Google Trends: backward as-of merge avoids future-data leakage.
    trends = load_google_trends(asset)
    df = merge_trends(df, trends)

    # Twitter sentiment
    df = merge_twitter(df, twitter_df, asset)

    # Rolling Twitter features
    df = add_twitter_rolling_features(df)

    # Labels
    df = create_targets(df)

    # Validate required model input columns.
    missing_feature_columns = [
        column for column in MODEL_INPUT_FEATURES
        if column not in df.columns
    ]
    if missing_feature_columns:
        raise ValueError(
            f"{asset}: missing model input columns: "
            f"{missing_feature_columns}"
        )

    # Remove infinities only from model inputs.
    df[MODEL_INPUT_FEATURES] = df[
        MODEL_INPUT_FEATURES
    ].replace([np.inf, -np.inf], np.nan)

    # IMPORTANT: drop rows only for missing input features.
    # Do not drop rows because future targets are unknown.
    rows_before = len(df)
    df = df.dropna(
        subset=MODEL_INPUT_FEATURES
    ).reset_index(drop=True)
    rows_removed = rows_before - len(df)

    output_path = PROCESSED_DIR / f"{asset}_features.parquet"
    df.to_parquet(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Rows removed for missing input features: {rows_removed:,}")

    print("\nDate coverage:")
    if not df.empty:
        print(f"First feature date: {df['timestamp'].min().date()}")
        print(f"Latest feature date: {df['timestamp'].max().date()}")

    print("\nTarget availability:")
    for target in ["target_1d", "target_3d", "target_5d"]:
        known = int(df[target].notna().sum())
        unknown = int(df[target].isna().sum())
        print(f"{target}: {known:,} known, {unknown:,} unknown")

    print("\nTwitter coverage:")
    coverage = df["twitter_available"].mean() * 100
    print(f"Twitter coverage: {coverage:.2f}%")

    if "google_trends_available" in df.columns:
        trends_coverage = (
            df["google_trends_available"].mean() * 100
        )
        print(f"Google Trends coverage: {trends_coverage:.2f}%")

    print("\nLatest feature rows:")
    display_columns = [
        "timestamp",
        "close",
        "google_trends",
        "sentiment_mean",
        "tweet_count",
        "twitter_available",
        "target_1d",
        "target_3d",
        "target_5d",
    ]
    display_columns = [
        column for column in display_columns
        if column in df.columns
    ]
    print(df[display_columns].tail(7).to_string(index=False))


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":
    print("Loading Twitter data...")
    twitter_data = load_twitter()

    for asset_name in ASSETS:
        process_asset(asset_name, twitter_data)

    print("\nFeature generation complete.")
