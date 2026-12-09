from pathlib import Path
import logging
import sqlite3
from datetime import datetime, timezone

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "experiments" / "latest_predictions.csv"
DB_PATH = ROOT / "data" / "cryptotrack.db"

EXPECTED_ASSETS = {"BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"}
HORIZON = "1d"


def initialize_database(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset TEXT NOT NULL,
            prediction_date TEXT NOT NULL,
            horizon TEXT NOT NULL,
            experiment TEXT NOT NULL,
            probability_up REAL NOT NULL,
            probability_down REAL NOT NULL,
            direction TEXT NOT NULL,
            confidence REAL NOT NULL,
            training_rows INTEGER NOT NULL,
            latest_target_known INTEGER NOT NULL,
            generated_at_utc TEXT NOT NULL,
            source_data_date TEXT,
            UNIQUE(asset, prediction_date, horizon, experiment)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_predictions_asset_date
        ON predictions(asset, prediction_date)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_type TEXT NOT NULL,
            started_at_utc TEXT NOT NULL,
            completed_at_utc TEXT NOT NULL,
            status TEXT NOT NULL,
            records_written INTEGER NOT NULL DEFAULT 0,
            details TEXT
        )
    """)
    conn.commit()


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found: {CSV_PATH}. Run predict_latest.py first."
        )

    df = pd.read_csv(CSV_PATH)
    required = {
        "asset", "prediction_date", "probability_up", "probability_down",
        "direction", "confidence", "training_rows", "latest_target_known"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Prediction CSV is missing required columns: {missing}")

    if "experiment" not in df.columns:
        # Current predict_latest.py prints the selected experiment in its output,
        # but its CSV schema may not include it. Keep the known configured model
        # name explicit rather than silently guessing from a filename.
        experiment = "market_trends"
        df["experiment"] = experiment

    df["asset"] = df["asset"].astype(str).str.upper().str.strip()
    if set(df["asset"]) != EXPECTED_ASSETS:
        raise ValueError(
            "Expected exactly seven assets "
            f"{sorted(EXPECTED_ASSETS)}, got {sorted(set(df['asset']))}"
        )
    if df["asset"].duplicated().any():
        raise ValueError("Prediction CSV contains duplicate asset rows")

    for col in ["probability_up", "probability_down", "confidence"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not df[col].between(0.0, 1.0).all():
            raise ValueError(f"{col} contains values outside [0, 1]")

    if not ((df["probability_up"] + df["probability_down"] - 1.0).abs() <= 1e-5).all():
        raise ValueError("UP and DOWN probabilities do not sum to 1")

    df["training_rows"] = pd.to_numeric(df["training_rows"], errors="raise").astype(int)
    df["latest_target_known"] = (
        df["latest_target_known"].astype(str).str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0})
    )
    if df["latest_target_known"].isna().any():
        raise ValueError("latest_target_known contains invalid boolean values")

    df["prediction_date"] = pd.to_datetime(
        df["prediction_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    if not df["direction"].isin(["UP", "DOWN"]).all():
        raise ValueError("direction must contain only UP or DOWN")

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    source_data_date = df["prediction_date"].max()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for row in df.to_dict(orient="records"):
        rows.append((
            row["asset"],
            row["prediction_date"],
            HORIZON,
            str(row["experiment"]),
            float(row["probability_up"]),
            float(row["probability_down"]),
            str(row["direction"]),
            float(row["confidence"]),
            int(row["training_rows"]),
            int(row["latest_target_known"]),
            generated_at,
            source_data_date,
        ))

    with sqlite3.connect(DB_PATH) as conn:
        initialize_database(conn)
        conn.executemany("""
            INSERT INTO predictions (
                asset, prediction_date, horizon, experiment,
                probability_up, probability_down, direction, confidence,
                training_rows, latest_target_known, generated_at_utc,
                source_data_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(asset, prediction_date, horizon, experiment)
            DO UPDATE SET
                probability_up = excluded.probability_up,
                probability_down = excluded.probability_down,
                direction = excluded.direction,
                confidence = excluded.confidence,
                training_rows = excluded.training_rows,
                latest_target_known = excluded.latest_target_known,
                generated_at_utc = excluded.generated_at_utc,
                source_data_date = excluded.source_data_date
        """, rows)
        conn.commit()

        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        latest = conn.execute(
            "SELECT MAX(prediction_date) FROM predictions"
        ).fetchone()[0]

    logging.info("Saved/upserted %s prediction records into %s", len(rows), DB_PATH)
    logging.info("Database now contains %s records; latest prediction date=%s", total, latest)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
