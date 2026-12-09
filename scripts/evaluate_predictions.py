from pathlib import Path
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "cryptotrack.db"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "experiments"
ASSETS = ["BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"]


def safe_div(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def calculate_metrics(group):
    actual = group["actual_up"].astype(int).to_numpy()
    predicted = group["predicted_up"].astype(int).to_numpy()
    probability = group["probability_up"].astype(float).to_numpy()

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, len(group))
    brier = float(np.mean((probability - actual) ** 2))

    return {
        "observations": int(len(group)),
        "accuracy": accuracy,
        "precision_up": precision,
        "recall_up": recall,
        "f1_up": f1,
        "brier_score": brier,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}. Run the daily pipeline first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "predictions" not in tables:
            raise RuntimeError("The database does not contain a predictions table.")

        predictions = pd.read_sql_query("""
            SELECT id AS prediction_id, asset, prediction_date, horizon,
                   experiment, probability_up, direction
            FROM predictions
            WHERE horizon = '1d'
            ORDER BY prediction_date, asset
        """, conn)

    if predictions.empty:
        print("No stored 1-day predictions found. Nothing to evaluate.")
        return

    predictions["prediction_date"] = pd.to_datetime(
        predictions["prediction_date"], errors="coerce"
    ).dt.normalize()
    predictions["predicted_up"] = (
        predictions["direction"].astype(str).str.upper().eq("UP").astype(int)
    )

    actual_frames = []
    for asset in ASSETS:
        path = PROCESSED_DIR / f"{asset}_features.parquet"
        if not path.exists():
            print(f"WARNING: Missing feature file for {asset}: {path}")
            continue

        features = pd.read_parquet(path)
        needed = {"timestamp", "target_1d"}
        if not needed.issubset(features.columns):
            raise ValueError(
                f"{path} must contain columns {sorted(needed)}"
            )

        frame = features[["timestamp", "target_1d"]].copy()
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], errors="coerce"
        ).dt.normalize()
        frame["asset"] = asset
        if "future_return_1d" in features.columns:
            frame["actual_return_1d"] = pd.to_numeric(
                features["future_return_1d"], errors="coerce"
            )
        else:
            frame["actual_return_1d"] = np.nan

        frame["target_1d"] = pd.to_numeric(
            frame["target_1d"], errors="coerce"
        )
        actual_frames.append(frame)

    if not actual_frames:
        raise RuntimeError("No processed feature files were available.")

    actuals = pd.concat(actual_frames, ignore_index=True)
    actuals = actuals.dropna(subset=["timestamp", "target_1d"])
    actuals["actual_up"] = actuals["target_1d"].astype(int)

    merged = predictions.merge(
        actuals[["asset", "timestamp", "actual_up", "actual_return_1d"]],
        left_on=["asset", "prediction_date"],
        right_on=["asset", "timestamp"],
        how="inner",
    )

    if merged.empty:
        print(
            "No predictions have a known next-day outcome yet. "
            "This is normal for predictions made on the latest market date."
        )
        return

    merged["is_correct"] = (
        merged["predicted_up"] == merged["actual_up"]
    ).astype(int)
    merged["brier_loss"] = (
        merged["probability_up"].astype(float) - merged["actual_up"]
    ) ** 2
    merged["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    detail_columns = [
        "prediction_id", "asset", "prediction_date", "horizon", "experiment",
        "probability_up", "direction", "actual_up", "actual_return_1d",
        "is_correct", "brier_loss", "evaluated_at_utc"
    ]
    details = merged[detail_columns].copy()
    details["prediction_date"] = details["prediction_date"].dt.strftime("%Y-%m-%d")
    details.to_csv(OUTPUT_DIR / "prediction_evaluation_details.csv", index=False)

    summary_rows = []
    for asset, group in merged.groupby("asset"):
        summary_rows.append({"scope": asset, **calculate_metrics(group)})
    summary_rows.append({"scope": "OVERALL", **calculate_metrics(merged)})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "prediction_evaluation_summary.csv", index=False)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_evaluations (
                prediction_id INTEGER PRIMARY KEY,
                actual_up INTEGER NOT NULL,
                actual_return_1d REAL,
                is_correct INTEGER NOT NULL,
                brier_loss REAL NOT NULL,
                evaluated_at_utc TEXT NOT NULL,
                FOREIGN KEY(prediction_id) REFERENCES predictions(id)
            )
        """)
        rows = [
            (
                int(row.prediction_id),
                int(row.actual_up),
                None if pd.isna(row.actual_return_1d) else float(row.actual_return_1d),
                int(row.is_correct),
                float(row.brier_loss),
                str(row.evaluated_at_utc),
            )
            for row in merged.itertuples(index=False)
        ]
        conn.executemany("""
            INSERT INTO prediction_evaluations (
                prediction_id, actual_up, actual_return_1d,
                is_correct, brier_loss, evaluated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(prediction_id) DO UPDATE SET
                actual_up=excluded.actual_up,
                actual_return_1d=excluded.actual_return_1d,
                is_correct=excluded.is_correct,
                brier_loss=excluded.brier_loss,
                evaluated_at_utc=excluded.evaluated_at_utc
        """, rows)
        conn.commit()
        evaluated_count = conn.execute(
            "SELECT COUNT(*) FROM prediction_evaluations"
        ).fetchone()[0]

    print(f"Evaluated {len(merged)} matured predictions.")
    print(f"Total evaluated prediction records in database: {evaluated_count}")
    print("\nPerformance summary:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved details: {OUTPUT_DIR / 'prediction_evaluation_details.csv'}")
    print(f"Saved summary: {OUTPUT_DIR / 'prediction_evaluation_summary.csv'}")


if __name__ == "__main__":
    main()
