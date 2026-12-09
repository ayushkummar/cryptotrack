from pathlib import Path

import numpy as np
import pandas as pd

from src.models.walk_forward_svm import (
    fit_calibrated_model,
    predict_probability,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "experiments"

OUT.mkdir(exist_ok=True)


# ============================================================
# FEATURE GROUPS
# ============================================================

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


# ============================================================
# EXPERIMENTS
# ============================================================

EXPERIMENTS = {

    "market_only":
        MARKET_FEATURES,

    "market_trends":
        MARKET_FEATURES
        + TRENDS_FEATURES,

    "market_twitter":
        MARKET_FEATURES
        + TWITTER_FEATURES,

    "market_twitter_trends":
        MARKET_FEATURES
        + TWITTER_FEATURES
        + TRENDS_FEATURES,
}


# ============================================================
# SETTINGS
# ============================================================

# Based on our current research results.
LIVE_EXPERIMENT = "market_trends"

MIN_TRAIN_SIZE = 500


# ============================================================
# PREDICT ONE ASSET
# ============================================================

def predict_asset(symbol, features):

    path = PROCESSED / f"{symbol}_features.parquet"

    if not path.exists():

        print(
            f"SKIPPING {symbol}: "
            f"{path.name} not found"
        )

        return None

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = pd.read_parquet(path)

    # --------------------------------------------------------
    # Check features
    # --------------------------------------------------------

    missing = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing:

        print(
            f"SKIPPING {symbol}: "
            f"missing features: {missing}"
        )

        return None

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    df = (
        df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Clean infinite values
    # --------------------------------------------------------

    df[features] = df[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Historical training data
    #
    # IMPORTANT:
    # We only use observations for which the
    # target_1d is already known.
    # --------------------------------------------------------

    train_df = df[
        df["target_1d"].notna()
    ].copy()

    train_df = train_df.dropna(
        subset=features + ["target_1d"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Make sure enough training data exists
    # --------------------------------------------------------

    if len(train_df) < MIN_TRAIN_SIZE:

        print(
            f"SKIPPING {symbol}: "
            f"only {len(train_df)} training rows"
        )

        return None

    # --------------------------------------------------------
    # Rename target to the internal name expected by
    # fit_calibrated_model()
    # --------------------------------------------------------

    train_df = train_df.rename(
        columns={
            "target_1d": "target"
        }
    )

    # --------------------------------------------------------
    # Make sure target is binary
    # --------------------------------------------------------

    train_df["target"] = (
        train_df["target"]
        .astype(int)
    )

    if train_df["target"].nunique() < 2:

        print(
            f"SKIPPING {symbol}: "
            "training data contains only one class"
        )

        return None

    # --------------------------------------------------------
    # Latest feature row
    #
    # This row is NOT used for training.
    #
    # Example:
    #
    # Oct 7 features
    #       ↓
    # predict Oct 8
    #
    # --------------------------------------------------------

    latest = df.iloc[-1].copy()

    prediction_date = pd.to_datetime(
        latest["timestamp"]
    )

    # --------------------------------------------------------
    # Latest row must have all features
    # --------------------------------------------------------

    latest_features = latest[features]

    if latest_features.isna().any():

        missing_latest = [
            feature
            for feature in features
            if pd.isna(latest[feature])
        ]

        print(
            f"SKIPPING {symbol}: "
            f"latest row has missing features: "
            f"{missing_latest}"
        )

        return None

    # --------------------------------------------------------
    # Prepare latest feature DataFrame
    # --------------------------------------------------------

    X_latest = pd.DataFrame(
        [latest_features.values],
        columns=features
    )

    # --------------------------------------------------------
    # Fit chronological SVM + probability calibration
    #
    # The calibration function internally uses the last
    # chronological portion of train_df for calibration.
    # --------------------------------------------------------

    svm, calibrator = fit_calibrated_model(
        train_df=train_df,
        feature_cols=features,
        target_col="target",
        C=1.0,
        gamma="scale",
        calibration_fraction=0.20,
    )

    # --------------------------------------------------------
    # Generate calibrated probability
    # --------------------------------------------------------

    probability_up = predict_probability(
        svm,
        calibrator,
        X_latest
    )[0]

    probability_up = float(
        np.clip(
            probability_up,
            0.0,
            1.0
        )
    )

    probability_down = (
        1.0 - probability_up
    )

    # --------------------------------------------------------
    # Binary prediction
    # --------------------------------------------------------

    prediction = int(
        probability_up >= 0.50
    )

    direction = (
        "UP"
        if prediction == 1
        else "DOWN"
    )

    confidence = max(
        probability_up,
        probability_down
    )

    # --------------------------------------------------------
    # Determine whether latest target is known
    # --------------------------------------------------------

    latest_target_known = pd.notna(
        df.iloc[-1]["target_1d"]
    )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    return {
        "asset": symbol,
        "prediction_date": prediction_date,
        "probability_up": probability_up,
        "probability_down": probability_down,
        "prediction": prediction,
        "direction": direction,
        "confidence": confidence,
        "training_rows": len(train_df),
        "latest_target_known": latest_target_known,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print(
        "CRYPTOTRACK — LATEST NEXT-DAY PREDICTION"
    )
    print("=" * 70)

    print(
        f"\nExperiment: {LIVE_EXPERIMENT}"
    )

    features = EXPERIMENTS[
        LIVE_EXPERIMENT
    ]

    results = []

    assets = [
        "BTC",
        "ETH",
        "XRP",
        "ADA",
        "DOGE",
        "DOT",
        "LTC",
    ]

    # --------------------------------------------------------
    # Predict every asset
    # --------------------------------------------------------

    for symbol in assets:

        print(
            "\n"
            + "-" * 60
        )

        print(
            f"Predicting {symbol}..."
        )

        try:

            result = predict_asset(
                symbol,
                features
            )

        except Exception as e:

            print(
                f"ERROR for {symbol}: "
                f"{type(e).__name__}: {e}"
            )

            continue

        if result is None:
            continue

        results.append(result)

        print(
            f"Feature date: "
            f"{result['prediction_date'].strftime('%Y-%m-%d')}"
        )

        print(
            f"P(UP): "
            f"{result['probability_up']:.4f}"
        )

        print(
            f"P(DOWN): "
            f"{result['probability_down']:.4f}"
        )

        print(
            f"Direction: "
            f"{result['direction']}"
        )

        print(
            f"Confidence: "
            f"{result['confidence']:.4f}"
        )

        print(
            f"Training rows: "
            f"{result['training_rows']}"
        )

        print(
            f"Latest target known: "
            f"{result['latest_target_known']}"
        )

    # --------------------------------------------------------
    # No results
    # --------------------------------------------------------

    if not results:

        print(
            "\nNo predictions were generated."
        )

        return

    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        OUT /
        "latest_predictions.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(
        "LATEST PREDICTIONS"
    )
    print("=" * 70)

    display_columns = [
        "asset",
        "prediction_date",
        "probability_up",
        "probability_down",
        "direction",
        "confidence",
        "training_rows",
        "latest_target_known",
    ]

    print(
        results_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        output_file
    )

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    print(
        "\nThe probabilities represent the model's "
        "estimated probability that the next daily "
        "return will be positive."
    )

    print(
        "\nThe latest feature row is excluded from "
        "training and is used only for prediction."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()