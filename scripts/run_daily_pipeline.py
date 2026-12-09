from pathlib import Path
import logging
import subprocess
import sys
from datetime import datetime

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "pipeline.log"

ASSETS = ["BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def run_stage(label: str, script: Path):
    if not script.exists():
        raise FileNotFoundError(f"{label} script not found: {script}")

    logging.info("=" * 68)
    logging.info("START: %s", label)
    logging.info("Script: %s", script)

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )

    if result.stdout:
        for line in result.stdout.splitlines():
            logging.info("[%s] %s", label, line)

    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}. See {LOG_FILE}"
        )

    logging.info("SUCCESS: %s", label)


def validate_outputs():
    logging.info("=" * 68)
    logging.info("START: output validation")

    problems = []
    raw_latest = {}
    processed_latest = {}

    for asset in ASSETS:
        raw_file = RAW_DIR / f"{asset}.csv"
        feature_file = PROCESSED_DIR / f"{asset}_features.parquet"

        if not raw_file.exists():
            problems.append(f"{asset}: raw CSV missing")
            continue
        if not feature_file.exists():
            problems.append(f"{asset}: processed parquet missing")
            continue

        raw = pd.read_csv(raw_file, usecols=["timestamp"])
        raw_dates = pd.to_datetime(raw["timestamp"], errors="coerce").dropna()
        if raw_dates.empty:
            problems.append(f"{asset}: raw CSV has no valid timestamps")
            continue
        raw_latest[asset] = raw_dates.max().normalize()

        try:
            features = pd.read_parquet(feature_file)
        except Exception as exc:
            problems.append(f"{asset}: cannot read parquet ({exc})")
            continue

        if "timestamp" not in features.columns:
            problems.append(f"{asset}: processed file has no timestamp column")
            continue
        if "target_1d" not in features.columns:
            problems.append(f"{asset}: processed file has no target_1d column")
            continue

        feature_dates = pd.to_datetime(features["timestamp"], errors="coerce").dropna()
        if feature_dates.empty:
            problems.append(f"{asset}: processed file has no valid timestamps")
            continue

        processed_latest[asset] = feature_dates.max().normalize()
        if processed_latest[asset] != raw_latest[asset]:
            problems.append(
                f"{asset}: processed latest date {processed_latest[asset].date()} "
                f"does not match raw latest date {raw_latest[asset].date()}"
            )

        logging.info(
            "%s: raw latest=%s | processed latest=%s | feature rows=%s",
            asset, raw_latest[asset].date(), processed_latest[asset].date(), len(features)
        )

    if problems:
        raise RuntimeError("Validation failed:\n- " + "\n- ".join(problems))
    if len(processed_latest) != len(ASSETS):
        raise RuntimeError("Not all seven assets passed validation")

    common_dates = {date.date() for date in processed_latest.values()}
    if len(common_dates) == 1:
        logging.info("All seven assets have the same latest feature date: %s", next(iter(common_dates)))
    else:
        logging.warning("Latest feature dates differ across assets: %s", sorted(map(str, common_dates)))

    logging.info("SUCCESS: all seven raw and processed datasets validated")


def main():
    configure_logging()
    started = datetime.now()
    logging.info("#" * 68)
    logging.info("CRYPTOTRACK DAILY PIPELINE STARTED")
    logging.info("Project root: %s", ROOT)
    logging.info("Python executable: %s", sys.executable)

    try:
        # 1. Download/update OHLCV data.
        run_stage("market data download", ROOT / "src" / "data" / "download_market_data.py")

        # 2. Rebuild all engineered features.
        run_stage("feature engineering", ROOT / "src" / "features" / "build_features.py")

        # 3. Validate raw and processed data before model inference.
        validate_outputs()

        # 4. Generate next-day probabilities for all seven assets.
        run_stage("latest predictions", ROOT / "predict_latest.py")

        # 5. Validate and persist the prediction CSV to SQLite.
        run_stage("SQLite prediction storage", ROOT / "scripts" / "store_predictions.py")

        # 6. Evaluate older predictions whose next-day outcomes are now known.
        run_stage("prediction evaluation", ROOT / "scripts" / "evaluate_predictions.py")

    except Exception:
        logging.exception("PIPELINE FAILED")
        raise

    elapsed = datetime.now() - started
    logging.info("#" * 68)
    logging.info("CRYPTOTRACK DAILY PIPELINE COMPLETED in %s", elapsed)
    logging.info("Log file: %s", LOG_FILE)


if __name__ == "__main__":
    main()
