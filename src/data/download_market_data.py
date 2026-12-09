from pathlib import Path
import time
import logging

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

TICKERS = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "XRP": "XRP-USD",
    "ADA": "ADA-USD",
    "DOGE": "DOGE-USD",
    "DOT": "DOT-USD",
    "LTC": "LTC-USD",
}

START = "2019-01-01"
OVERLAP_DAYS = 7
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 5


def normalize_download(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize yfinance output, including MultiIndex columns, to our CSV schema."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance can return (Price, Ticker) or (Ticker, Price).
        price_names = {"open", "high", "low", "close", "adj close", "volume"}
        flattened = []
        for col in df.columns:
            parts = [str(part) for part in col if str(part) not in ("", "None")]
            match = next((p for p in parts if p.lower() in price_names), None)
            flattened.append(match if match else parts[0])
        df.columns = flattened

    df = df.reset_index()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if "timestamp" not in df.columns:
        if "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
        elif "datetime" in df.columns:
            df = df.rename(columns={"datetime": "timestamp"})
        else:
            raise RuntimeError(f"{symbol}: yfinance output has no Date/Datetime column")

    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(
            f"{symbol}: downloaded data is missing columns {missing}. "
            f"Received columns: {list(df.columns)}"
        )

    df = df[required].copy()

    # Normalize dates to UTC calendar dates. Yahoo's crypto daily candles are UTC-based.
    dates = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = dates.dt.tz_convert(None).dt.normalize()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df = df[df["volume"] >= 0]

    # Do not store today's UTC candle because it may still be incomplete.
    today_utc = pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
    df = df[df["timestamp"] < today_utc]

    return (
        df.sort_values("timestamp")
          .drop_duplicates("timestamp", keep="last")
          .reset_index(drop=True)
    )


def download_with_retry(ticker: str, start: str, symbol: str) -> pd.DataFrame:
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logging.info("%s: download attempt %s/%s from %s",
                         symbol, attempt, MAX_RETRIES, start)
            raw = yf.download(
                ticker,
                start=start,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                raise RuntimeError(f"Yahoo Finance returned no rows for {ticker}")
            normalized = normalize_download(raw, symbol)
            if normalized.empty:
                raise RuntimeError(f"{ticker}: no complete daily candles after validation")
            return normalized
        except Exception as exc:
            last_error = exc
            logging.warning("%s: attempt %s failed: %s", symbol, attempt, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_WAIT_SECONDS * attempt)
    raise RuntimeError(f"{symbol}: download failed after {MAX_RETRIES} attempts: {last_error}")


def update_asset(symbol: str, ticker: str) -> dict:
    output_file = RAW / f"{symbol}.csv"
    logging.info("=" * 60)
    logging.info("Updating %s (%s)", symbol, ticker)

    if output_file.exists():
        existing = pd.read_csv(output_file)
        required = ["timestamp", "open", "high", "low", "close", "volume"]
        missing = [col for col in required if col not in existing.columns]
        if missing:
            raise RuntimeError(f"{output_file} is missing columns: {missing}")

        existing = existing[required].copy()
        existing["timestamp"] = (
            pd.to_datetime(existing["timestamp"], errors="coerce", utc=True)
              .dt.tz_convert(None).dt.normalize()
        )
        for col in required[1:]:
            existing[col] = pd.to_numeric(existing[col], errors="coerce")
        existing = existing.dropna(subset=required)
        existing = existing.drop_duplicates("timestamp", keep="last")

        last_date = existing["timestamp"].max()
        # Re-fetch a small overlap to repair recent missing/incorrect rows as well as append new dates.
        fetch_start = max(
            pd.Timestamp(START),
            last_date - pd.Timedelta(days=OVERLAP_DAYS)
        ).strftime("%Y-%m-%d")
        logging.info("%s: existing latest date %s; refreshing from %s",
                     symbol, last_date.date(), fetch_start)
    else:
        existing = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        fetch_start = START
        logging.info("%s: no existing CSV; downloading history from %s", symbol, START)

    downloaded = download_with_retry(ticker, fetch_start, symbol)
    combined = pd.concat([existing, downloaded], ignore_index=True)
    combined = (
        combined.sort_values("timestamp")
                .drop_duplicates("timestamp", keep="last")
                .reset_index(drop=True)
    )

    if combined.empty:
        raise RuntimeError(f"{symbol}: refusing to save an empty dataset")

    combined.to_csv(output_file, index=False)
    latest = combined["timestamp"].max()

    logging.info("%s: saved %s rows; latest complete candle %s; new/updated rows in fetch %s",
                 symbol, len(combined), latest.date(), len(downloaded))
    return {
        "asset": symbol,
        "rows": len(combined),
        "latest_date": latest,
        "downloaded_rows": len(downloaded),
    }


def main():
    results = []
    failures = []

    for symbol, ticker in TICKERS.items():
        try:
            results.append(update_asset(symbol, ticker))
        except Exception as exc:
            failures.append((symbol, str(exc)))
            logging.exception("%s update failed", symbol)
        time.sleep(1)

    if failures:
        failed_names = ", ".join(name for name, _ in failures)
        raise RuntimeError(f"Market-data update failed for: {failed_names}")

    latest_dates = {str(row["latest_date"].date()) for row in results}
    logging.info("Market data update completed for %s assets", len(results))
    for row in results:
        logging.info("%s: latest=%s rows=%s fetched=%s",
                     row["asset"], row["latest_date"].date(),
                     row["rows"], row["downloaded_rows"])

    if len(latest_dates) > 1:
        logging.warning("Assets do not share one latest date: %s", sorted(latest_dates))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
