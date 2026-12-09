from pathlib import Path
import sqlite3
import json
from urllib.request import urlopen, Request
from urllib.parse import urlencode, urlparse
import xml.etree.ElementTree as ET
import re
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
BACKTEST_DIR = PROJECT_ROOT / "backtests"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
DB_PATH = DATA_DIR / "cryptotrack.db"

ASSETS = ["BTC", "ETH", "XRP", "ADA", "DOGE", "DOT", "LTC"]

FEATURE_SETS = {
    "Market + Google Trends": "market_trends",
    "Market Only": "market_only",
    "Market + Twitter": "market_twitter",
    "All Sources": "market_twitter_trends",
}

TRANSACTION_COST = 0.001
PHI = 0.50
COVARIANCE_WINDOW = 90

st.set_page_config(
    page_title="CryptoTrack",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,.20);
    }

    .metric-card {
        padding: 16px;
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px;
        background: rgba(128,128,128,.05);
    }

    .small-note {
        color: #777;
        font-size: 0.85rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 12px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================

@st.cache_data(ttl=60)
def read_csv(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        for col in ["timestamp", "date"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df
    except Exception:
        return None


@st.cache_data(ttl=60)
def read_parquet(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], errors="coerce", utc=True
            ).dt.tz_convert(None).dt.normalize()
        return df
    except Exception:
        return None


def pct(x, decimals=2):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x) * 100:.{decimals}f}%"
    except Exception:
        return "—"


def num(x, decimals=3):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{decimals}f}"
    except Exception:
        return "—"


def safe_value(row, column, default=np.nan):
    try:
        if row is None or column not in row.index:
            return default
        value = row[column]
        return default if pd.isna(value) else value
    except Exception:
        return default


def normalize_weights(weights):
    weights = np.asarray(weights, dtype=float)
    weights = np.nan_to_num(
        weights, nan=0.0, posinf=0.0, neginf=0.0
    )
    weights = np.maximum(weights, 0.0)

    total = weights.sum()
    if total <= 0:
        return np.ones(len(weights)) / len(weights)

    return weights / total


def show_missing(message):
    return


@st.cache_data(ttl=60)
def load_latest_sqlite_predictions():
    """Load the newest stored prediction batch from the CryptoTrack SQLite DB."""
    if not DB_PATH.exists():
        return None

    try:
        with sqlite3.connect(DB_PATH) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table'",
                conn,
            )["name"].tolist()

            if "predictions" not in tables:
                return None

            df = pd.read_sql_query(
                """
                SELECT asset, prediction_date, horizon, experiment,
                       probability_up, probability_down, direction,
                       confidence, training_rows, latest_target_known,
                       generated_at_utc, source_data_date
                FROM predictions
                WHERE prediction_date = (
                    SELECT MAX(prediction_date) FROM predictions
                )
                ORDER BY asset
                """,
                conn,
            )

        if df.empty:
            return None

        df["prediction_date"] = pd.to_datetime(
            df["prediction_date"], errors="coerce"
        )
        df["generated_at_utc"] = pd.to_datetime(
            df["generated_at_utc"], errors="coerce", utc=True
        )
        return df.dropna(subset=["asset"])
    except Exception as exc:
        return {"error": str(exc)}


@st.cache_data(ttl=60)
def load_prediction_evaluation_summary():
    """Load matured prediction metrics, preferring the evaluator CSV."""
    csv_path = EXPERIMENT_DIR / "prediction_evaluation_summary.csv"
    csv_df = read_csv(csv_path)
    if csv_df is not None and not csv_df.empty:
        return csv_df

    if not DB_PATH.exists():
        return None
    try:
        with sqlite3.connect(DB_PATH) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table'", conn
            )["name"].tolist()
            if not {"predictions", "prediction_evaluations"}.issubset(tables):
                return None
            detail = pd.read_sql_query(
                """
                SELECT p.asset, p.probability_up, p.direction,
                       e.actual_up, e.is_correct, e.brier_loss
                FROM prediction_evaluations e
                JOIN predictions p ON p.id = e.prediction_id
                WHERE p.horizon = '1d'
                """, conn
            )
        if detail.empty:
            return None
        detail["predicted_up"] = detail["direction"].astype(str).str.upper().eq("UP").astype(int)
        rows = []
        for scope, group in list(detail.groupby("asset")) + [("OVERALL", detail)]:
            actual = pd.to_numeric(group["actual_up"], errors="coerce").fillna(0).astype(int)
            pred = group["predicted_up"].astype(int)
            tp = int(((actual == 1) & (pred == 1)).sum())
            fp = int(((actual == 0) & (pred == 1)).sum())
            fn = int(((actual == 1) & (pred == 0)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            rows.append({
                "scope": scope,
                "observations": len(group),
                "accuracy": pd.to_numeric(group["is_correct"], errors="coerce").mean(),
                "precision_up": precision,
                "recall_up": recall,
                "f1_up": (2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
                "brier_score": pd.to_numeric(group["brier_loss"], errors="coerce").mean(),
            })
        return pd.DataFrame(rows)
    except Exception:
        return None


@st.cache_data(ttl=60)
def load_prediction_evaluation_details():
    path = EXPERIMENT_DIR / "prediction_evaluation_details.csv"
    df = read_csv(path)
    if df is not None and not df.empty:
        return df
    if not DB_PATH.exists():
        return None
    try:
        with sqlite3.connect(DB_PATH) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table'", conn
            )["name"].tolist()
            if not {"predictions", "prediction_evaluations"}.issubset(tables):
                return None
            df = pd.read_sql_query(
                """
                SELECT p.asset, p.prediction_date, p.experiment,
                       p.probability_up, p.direction,
                       e.actual_up, e.actual_return_1d, e.is_correct,
                       e.brier_loss, e.evaluated_at_utc
                FROM prediction_evaluations e
                JOIN predictions p ON p.id = e.prediction_id
                WHERE p.horizon = '1d'
                ORDER BY p.prediction_date
                """, conn
            )
        return df if not df.empty else None
    except Exception:
        return None


# ============================================================
# PORTFOLIO OPTIMIZATION
# ============================================================

def probability_gmv_weights(covariance, probabilities, phi=0.50):
    """
    Same probability-constrained minimum-variance idea used
    by the CryptoTrack backtest.

    Higher model probabilities impose stronger minimum weights,
    while covariance determines the risk-minimizing allocation.
    """

    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 0.0, 1.0)

    n = len(probabilities)
    if n == 0:
        return np.array([])

    total_probability = probabilities.sum()
    if total_probability <= 0:
        return np.ones(n) / n

    normalized_probability = probabilities / total_probability
    lower_bounds = np.minimum(
        phi * normalized_probability, 1.0
    )

    try:
        from scipy.optimize import minimize

        cov = np.asarray(covariance, dtype=float)
        cov = np.nan_to_num(
            cov, nan=0.0, posinf=0.0, neginf=0.0
        )
        cov = (cov + cov.T) / 2.0
        cov += np.eye(n) * 1e-8

        x0 = normalize_weights(normalized_probability)
        x0 = np.maximum(x0, lower_bounds)
        x0 = normalize_weights(x0)

        objective = lambda w: float(w.T @ cov @ w)

        constraints = [
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
            }
        ]

        bounds = [
            (float(lower_bounds[i]), 1.0)
            for i in range(n)
        ]

        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if result.success:
            return normalize_weights(result.x)

    except Exception:
        pass

    return normalize_weights(normalized_probability)


@st.cache_data(ttl=60)
def load_stored_predictions(feature_suffix):
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(DB_PATH) as conn:
            return pd.read_sql_query(
                "SELECT * FROM predictions WHERE experiment = ? AND horizon = ? ORDER BY generated_at_utc, id",
                conn, params=(feature_suffix, "1d"),
            )
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        st.error(f"Prediction database could not be read: {exc}")
        return pd.DataFrame()


def load_predictions(feature_suffix):
    frames = []
    for asset in ASSETS:
        df = read_csv(EXPERIMENT_DIR / f"{asset}_{feature_suffix}_predictions_1d.csv")
        if df is None or df.empty or not {"timestamp", "prob_positive"}.issubset(df.columns):
            continue
        df = df.copy()
        df["asset"] = asset
        df["prediction_source"] = "Historical experiment"
        frames.append(df)

    stored = load_stored_predictions(feature_suffix)
    if not stored.empty:
        stored = stored.copy()
        stored["timestamp"] = stored["prediction_date"]
        stored["prob_positive"] = stored["probability_up"]
        stored["prediction"] = stored["direction"].map({"UP": 1, "DOWN": 0})
        stored["prediction_source"] = "Daily pipeline (SQLite)"
        frames.append(stored)

    if not frames:
        return None
    predictions = pd.concat(frames, ignore_index=True)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    predictions["prob_positive"] = pd.to_numeric(predictions["prob_positive"], errors="coerce")
    predictions = predictions.dropna(subset=["timestamp", "prob_positive"])
    predictions = predictions[predictions["prob_positive"].between(0, 1) & predictions["asset"].isin(ASSETS)].copy()
    predictions["confidence"] = predictions["prob_positive"].clip(lower=0.5).where(predictions["prob_positive"] >= 0.5, 1 - predictions["prob_positive"])
    return predictions.drop_duplicates(["asset", "timestamp"], keep="last").sort_values("timestamp")


@st.cache_data(ttl=3600)
def exchange_rate(currency):
    if currency == "USD":
        return 1.0, None
    try:
        with urlopen("https://api.frankfurter.dev/v1/latest?base=USD&symbols=" + currency, timeout=5) as response:
            data = json.load(response)
        rate = float(data["rates"][currency])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid exchange rate")
        return rate, data["date"]
    except Exception:
        return None, None


def market_price(value):
    if not np.isfinite(value):
        return "—"
    value *= fx_rate
    return f"{currency} {value:,.2f}" if abs(value) >= 1 else f"{currency} {value:,.6f}"


COIN_IDS = dict(zip(ASSETS, ["bitcoin", "ethereum", "ripple", "cardano", "dogecoin", "polkadot", "litecoin"]))

@st.cache_data(ttl=120)
def live_quotes():
    params = urlencode({"ids": ",".join(COIN_IDS.values()), "vs_currencies": "usd,inr,eur", "include_24hr_change": "true", "include_last_updated_at": "true"})
    try:
        req = Request("https://api.coingecko.com/api/v3/simple/price?" + params, headers={"User-Agent": "CryptoTrack/1.0", "Accept": "application/json"})
        with urlopen(req, timeout=10) as response:
            data = json.load(response)
        return {a: data.get(cid, {}) for a, cid in COIN_IDS.items()}, None
    except Exception as exc:
        return {}, str(exc)


def quote_card(asset, quotes, daily):
    q = quotes.get(asset, {})
    value = pd.to_numeric(q.get(currency.lower()), errors="coerce")
    stamp = pd.to_datetime(q.get("last_updated_at"), unit="s", utc=True, errors="coerce")
    if pd.notna(value) and np.isfinite(value) and value > 0 and pd.notna(stamp):
        change = pd.to_numeric(q.get(currency.lower()+"_24h_change"), errors="coerce")
        st.metric(asset, f"{currency} {value:,.2f}" if value >= 1 else f"{currency} {value:,.6f}", f"{change:+.2f}%" if pd.notna(change) else None)
        age = pd.Timestamp.now(tz="UTC") - stamp
        st.caption(f"{'Latest quote' if age <= pd.Timedelta(minutes=10) else 'Delayed quote'} · {stamp:%Y-%m-%d %H:%M} UTC")
    elif not daily.empty:
        row = daily.iloc[-1]
        st.metric(asset, market_price(row.close), pct(row.change_1d) if pd.notna(row.change_1d) else None)
        st.caption(f"Daily close (fallback) · {row.timestamp:%Y-%m-%d}")
    else:
        st.metric(asset, "—")


@st.cache_data(ttl=900)
def news_feed(asset):
    query = "cryptocurrency" if asset == "All" else COIN_IDS[asset] + " cryptocurrency"
    url = "https://news.google.com/rss/search?" + urlencode({"q": query + " when:7d", "hl":"en-US", "gl":"US", "ceid":"US:en"})
    try:
        with urlopen(Request(url, headers={"User-Agent":"CryptoTrack/1.0"}), timeout=10) as response:
            root = ET.fromstring(response.read(2_000_000))
        rows = []
        for item in root.findall("./channel/item"):
            title = item.findtext("title", "").strip()
            source = item.findtext("source", "Unknown source")
            link = item.findtext("link", "")
            if not title or urlparse(link).scheme != "https": continue
            try: date = pd.Timestamp(parsedate_to_datetime(item.findtext("pubDate", ""))).tz_convert("UTC")
            except Exception: continue
            if date < pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7): continue
            headline = title.removesuffix(" - " + source)
            rows.append(dict(title=headline, source=source, link=link, date=date, sentiment=headline_sentiment(headline)))
        return sorted({r["title"]:r for r in rows}.values(), key=lambda r:r["date"], reverse=True)[:40], None
    except Exception as exc:
        return [], str(exc)


def headline_sentiment(title):
    # Lightweight keyword heuristic; not a trained sentiment model.
    words = set(re.findall(r"[a-z]+", title.lower()))
    positive = set("gain gains rally rallies surge surges bullish rebound recovery rises rise jumps jump approval adoption inflows record".split())
    negative = set("loss losses crash crashes plunge plunges bearish hack hacked fraud lawsuit falls fall drops drop slump outflows ban liquidation".split())
    score = len(words & positive) - len(words & negative)
    return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"


def market_frame(asset):
    raw = read_parquet(PROCESSED_DIR / f"{asset}_features.parquet")
    if raw is None or not {"timestamp", "close"}.issubset(raw.columns):
        return pd.DataFrame()
    cols = [c for c in ["timestamp", "open", "high", "low", "close", "volume"] if c in raw]
    d = raw[cols].copy()
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf,-np.inf],np.nan)
    d = d.dropna(subset=["timestamp","close"]).sort_values("timestamp").drop_duplicates("timestamp",keep="last")
    d = d[d.close > 0].copy()
    if d.empty: return d
    # Reindex to calendar days so returns and rolling windows do not silently bridge gaps.
    d = d.set_index("timestamp").asfreq("D").rename_axis("timestamp").reset_index()
    close = d.close
    d["change_1d"] = close / close.shift(1) - 1
    d["change_7d"] = close / close.shift(7) - 1
    d["sma20"] = close.rolling(20).mean()
    d["ema12"] = close.ewm(span=12,adjust=False,min_periods=12).mean()
    d["ema26"] = close.ewm(span=26,adjust=False,min_periods=26).mean()
    sd = close.rolling(20).std(ddof=0)
    d["bb_upper"] = d.sma20 + 2*sd
    d["bb_lower"] = d.sma20 - 2*sd
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d["rsi"] = (100 - 100/(1+gain/loss)).mask((gain==0)&(loss==0),50)
    d["macd"] = d.ema12-d.ema26
    d["signal"] = d.macd.ewm(span=9,adjust=False,min_periods=9).mean()
    return d.dropna(subset=["close"]).reset_index(drop=True)


def load_prices():
    frames = []

    for asset in ASSETS:
        path = PROCESSED_DIR / f"{asset}_features.parquet"
        df = read_parquet(path)

        if df is None or df.empty:
            continue

        if "timestamp" not in df.columns or "close" not in df.columns:
            continue

        temp = df[["timestamp", "close"]].copy()
        temp = temp.rename(columns={"close": asset})
        frames.append(temp)

    if not frames:
        return None

    prices = frames[0]

    for frame in frames[1:]:
        prices = prices.merge(
            frame,
            on="timestamp",
            how="outer",
        )

    prices["timestamp"] = pd.to_datetime(
        prices["timestamp"], errors="coerce"
    )

    prices = (
        prices.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .set_index("timestamp")
        .reindex(columns=ASSETS)
        .ffill()
    )

    return prices


# ============================================================
# SIDEBAR / NAVIGATION
# ============================================================

# Theme selection is session-local; no server configuration changes.
THEMES = {
    "Dark": ("#0d1117", "#161e2c", "#f1f5f9", "#94a3b8", "#60a5fa", "#334155"),
    "Light": ("#f1f5f9", "#ffffff", "#172033", "#64748b", "#2563eb", "#cbd5e1"),
    "Midnight": ("#080c21", "#151b36", "#e0e7ff", "#a5b4fc", "#818cf8", "#343c65"),
    "AMOLED": ("#000000", "#121212", "#ffffff", "#a3a3a3", "#34d399", "#303030"),
}
brand, currency_col, theme_col = st.columns([4, 1, 1])
with currency_col:
    requested_currency = st.selectbox("Currency", ["USD", "INR", "EUR"], key="display_currency")
fx_rate, fx_date = exchange_rate(requested_currency)
currency = requested_currency
if fx_rate is None:
    currency, fx_rate = "USD", 1.0
    st.caption("Exchange rate unavailable; displaying USD.")
elif fx_date:
    st.caption(f"Historical chart conversion: 1 USD = {fx_rate:.4f} {currency} · rate date {fx_date}. Live quotes use CoinGecko currency prices.")
with brand:
    st.markdown("## ₿ CryptoTrack")
    st.caption("Markets · Predictions · Portfolio")
with theme_col:
    selected_theme = st.selectbox("Theme", list(THEMES), key="site_theme")
bg, panel, fg, muted, accent, border = THEMES[selected_theme]
st.markdown(f"""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background: {bg}; color: {fg};}}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], [data-testid="stExpandSidebarButton"] {{display:none !important;}}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, [data-testid="stMetricValue"] {{color:{fg};}}
[data-testid="stCaptionContainer"] p {{color:{muted};}}
[data-testid="stMetric"], [data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stButton"] button {{background:{panel}; color:{fg}; border-color:{border};}}
[data-baseweb="select"] * {{color:{fg};}}
[data-baseweb="popover"], [role="listbox"], [role="option"] {{background:{panel}; color:{fg};}}
[data-testid="stRadio"] [role="radiogroup"] {{display:flex; flex-wrap:wrap; gap:8px; padding:8px; background:{panel}; border:1px solid {border}; border-radius:12px;}}
[data-testid="stRadio"] [role="radiogroup"] label {{padding:8px 12px; border-radius:8px; margin:0;}}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {{background:{accent};}}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {{color:{bg}; font-weight:600;}}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child {{display:none;}}
</style>
""", unsafe_allow_html=True)

# Apply the selected palette to Plotly charts as well.
def themed_chart(fig, **kwargs):
    fig.update_layout(template="plotly_white" if selected_theme == "Light" else "plotly_dark",
                      paper_bgcolor=bg, plot_bgcolor=panel, font_color=fg)
    return st.plotly_chart(fig, theme=None, **kwargs)

page = st.radio(
    "Navigation",
    ["Overview", "Market Analytics", "Latest Predictions", "Crypto Prediction", "Portfolio Allocation", "News & Sentiment", "Model Performance", "Prediction Tracking", "Backtesting"],
    horizontal=True, label_visibility="collapsed", key="main_navigation",
)
st.divider()

# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    st.title("Market Overview")
    st.caption(f"Latest market quotes · {currency} · CoinGecko · cached for 2 minutes")
    if st.button("↻ Refresh overview"):
        read_parquet.clear()
        load_latest_sqlite_predictions.clear()
        live_quotes.clear()
    quotes, error = live_quotes()
    if error: st.caption("Live quotes unavailable; showing available daily closing prices instead.")
    for start in range(0, len(ASSETS), 4):
        for col, asset in zip(st.columns(4), ASSETS[start:start+4]):
            with col:
                quote_card(asset, quotes, market_frame(asset))
    st.subheader("Latest forecasts")
    latest = load_latest_sqlite_predictions()
    if isinstance(latest, pd.DataFrame) and not latest.empty:
        display = latest[["asset", "prediction_date", "direction", "probability_up", "probability_down"]].copy()
        display["prediction_date"] = display["prediction_date"].dt.strftime("%Y-%m-%d")
        for col in ["probability_up", "probability_down"]:
            display[col] = display[col].map(lambda x: pct(x, 1))
        st.dataframe(display.rename(columns={"asset":"Asset", "prediction_date":"Source date", "direction":"Direction", "probability_up":"UP probability", "probability_down":"DOWN probability"}), hide_index=True, use_container_width=True)
    else:
        st.caption("No stored forecasts available.")


elif page == "Market Analytics":
    st.title("Market Analytics")
    st.caption(f"Latest quotes · {currency} · CoinGecko; charts use daily candles")
    if st.button("↻ Refresh market data", key="refresh_market"):
        read_parquet.clear()
        live_quotes.clear()
    quotes, error = live_quotes()
    if error: st.caption("Live quotes unavailable; showing available daily closes.")
    markets = {a: market_frame(a) for a in ASSETS}
    names = {"BTC":"₿ Bitcoin", "ETH":"♦ Ethereum", "XRP":"✕ XRP", "ADA":"₳ Cardano", "DOGE":"Ð Dogecoin", "DOT":"● Polkadot", "LTC":"Ł Litecoin"}
    for start in range(0, len(ASSETS), 4):
        for col, a in zip(st.columns(4), ASSETS[start:start+4]):
            d = markets[a]
            with col:
                quote_card(a, quotes, d)
                if not d.empty:
                    spark = go.Figure(go.Scatter(x=d.tail(30).timestamp, y=d.tail(30).close*fx_rate, mode="lines", line=dict(color=accent)))
                    spark.update_layout(height=95, margin=dict(l=0,r=0,t=0,b=0), xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False)
                    themed_chart(spark, use_container_width=True, config={"displayModeBar":False}, key=f"spark_{a}")
    available = [a for a in ASSETS if not markets[a].empty]
    if not available:
        st.caption("No readable market datasets found in data/processed.")
        st.stop()
    st.divider()
    c1,c2,c3 = st.columns([2,1,2])
    asset = c1.selectbox("Cryptocurrency", available, format_func=lambda a: names[a]+" ("+a+")", key="market_asset")
    period = c2.selectbox("Period", ["7D","1M","3M","6M","1Y","All"], index=2, key="market_period")
    overlays = c3.multiselect("Price overlays", ["SMA 20","EMA 12","EMA 26","Bollinger Bands"], default=["SMA 20"], key="market_overlays")
    d = markets[asset]
    r = d.iloc[-1]
    st.subheader(names[asset]+" / "+currency)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Latest close", market_price(r.close))
    c2.metric("1-day change", pct(r.change_1d))
    c3.metric("7-day change", pct(r.change_7d))
    c4.metric("RSI (14)", num(r.rsi, 1))
    st.caption(f"Latest candle: {r.timestamp:%Y-%m-%d} UTC · {len(d):,} daily observations")
    days = {"7D":7,"1M":30,"3M":90,"6M":180,"1Y":365}
    view = d if period == "All" else d[d.timestamp > r.timestamp - pd.Timedelta(days=days[period])]
    fig = go.Figure()
    if {"open","high","low"}.issubset(view.columns) and view[["open","high","low"]].notna().all().all():
        fig.add_trace(go.Candlestick(x=view.timestamp, open=view.open*fx_rate, high=view.high*fx_rate, low=view.low*fx_rate, close=view.close*fx_rate, name="OHLC"))
    else:
        fig.add_trace(go.Scatter(x=view.timestamp,y=view.close*fx_rate,name="Close"))
        st.caption("Close-only chart: complete OHLC columns are unavailable.")
    for label, field in [("SMA 20","sma20"),("EMA 12","ema12"),("EMA 26","ema26"),("Bollinger Bands","bb_upper"),("Bollinger Bands","bb_lower")]:
        if label in overlays:
            fig.add_trace(go.Scatter(x=view.timestamp,y=view[field]*fx_rate,mode="lines",name=field.replace("bb_","Band ") if field.startswith("bb_") else label))
    fig.update_layout(height=520,xaxis_rangeslider_visible=False,yaxis_title=currency,hovermode="x unified")
    themed_chart(fig,use_container_width=True)
    if "volume" in view and view.volume.notna().any():
        fig = go.Figure(go.Bar(x=view.timestamp,y=view.volume,marker_color=accent,name="Volume"))
        fig.update_layout(height=220,yaxis_title="Reported volume",margin=dict(t=25,b=20))
        themed_chart(fig,use_container_width=True)
    st.subheader("Technical indicators")
    left,right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=view.timestamp,y=view.rsi,name="RSI 14",line=dict(color=accent)))
        for level in [30,70]: fig.add_hline(y=level,line_dash="dash")
        fig.update_layout(title="Relative Strength Index",height=300,yaxis_range=[0,100])
        themed_chart(fig,use_container_width=True)
    with right:
        fig = go.Figure([go.Scatter(x=view.timestamp,y=view.macd*fx_rate,name="MACD"),go.Scatter(x=view.timestamp,y=view.signal*fx_rate,name="Signal"),go.Bar(x=view.timestamp,y=(view.macd-view.signal)*fx_rate,name="Histogram")])
        fig.update_layout(title=f"MACD (12, 26, 9) · {currency}",height=300)
        themed_chart(fig,use_container_width=True)
    st.subheader("Latest stored forecast")
    pred = load_predictions("market_trends")
    if pred is not None:
        pred = pred[(pred.asset == asset) & (pred.prediction_source == "Daily pipeline (SQLite)")]
    if pred is not None and not pred.empty:
        p = pred.iloc[-1]
        a,b,c = st.columns(3)
        a.metric("UP probability",pct(p.prob_positive,1))
        b.metric("DOWN probability",pct(1-p.prob_positive,1))
        c.metric("Forecast source date",p.timestamp.strftime("%Y-%m-%d"))
    else:
        st.caption("No stored daily forecast for this asset.")
    st.download_button("Download selected market data (USD CSV)",view.to_csv(index=False).encode("utf-8"),file_name=f"{asset}_{period}_market.csv",mime="text/csv")



elif page == "News & Sentiment":
    st.title("Crypto News & Sentiment")
    left, right = st.columns([3,1])
    asset = left.selectbox("Cryptocurrency", ["All"] + ASSETS, key="news_asset")
    if right.button("Refresh news"):
        news_feed.clear()
    articles, error = news_feed(asset)
    if not articles:
        st.caption("News feed unavailable. Try refreshing later." if error else "No recent headlines found.")
    else:
        counts = pd.Series([r["sentiment"] for r in articles]).value_counts()
        for col, label in zip(st.columns(3), ["Positive", "Neutral", "Negative"]):
            col.metric(label, int(counts.get(label, 0)))
        st.caption("Headline keyword sentiment only; not full-article analysis or a model forecast.")
        selected = st.selectbox("Sentiment filter", ["All", "Positive", "Neutral", "Negative"])
        for article in articles:
            if selected != "All" and article["sentiment"] != selected: continue
            st.text(article["title"])
            st.caption(f"{article['source']} · {article['date']:%Y-%m-%d %H:%M} UTC · {article['sentiment']}")
            st.markdown(f"[Read article]({article['link']})")
            st.divider()


elif page == "Latest Predictions":

    st.title("🔮 Latest Model Predictions")
    st.write(
        "Latest daily forecasts."
    )

    if st.button("↻ Refresh predictions"):
        load_latest_sqlite_predictions.clear()

    latest = load_latest_sqlite_predictions()

    if latest is None:
        pass
    elif isinstance(latest, dict) and "error" in latest:
        st.error(f"Could not read the prediction database: {latest['error']}")
    else:
        latest = latest.copy()
        latest["direction"] = latest["direction"].astype(str).str.upper()
        latest["probability_up"] = pd.to_numeric(
            latest["probability_up"], errors="coerce"
        )
        latest["probability_down"] = pd.to_numeric(
            latest["probability_down"], errors="coerce"
        )
        latest["confidence"] = pd.to_numeric(
            latest["confidence"], errors="coerce"
        )

        prediction_date = latest["prediction_date"].max()
        generated = latest["generated_at_utc"].max()

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Prediction Date",
            prediction_date.strftime("%Y-%m-%d")
            if pd.notna(prediction_date) else "—",
        )
        c2.metric("Assets Covered", f"{latest['asset'].nunique()} / {len(ASSETS)}")
        c3.metric(
            "Generated At (UTC)",
            generated.strftime("%Y-%m-%d %H:%M")
            if pd.notna(generated) else "—",
        )

        display = latest.copy()
        display["Probability UP"] = display["probability_up"].map(
            lambda x: pct(x, 1)
        )
        display["Probability DOWN"] = display["probability_down"].map(
            lambda x: pct(x, 1)
        )
        display["Confidence"] = display["confidence"].map(
            lambda x: pct(x, 1)
        )
        display["Direction"] = display["direction"].replace(
            {"UP": "↑ UP", "DOWN": "↓ DOWN"}
        )
        display = display.rename(
            columns={
                "asset": "Asset",
                "prediction_date": "Prediction Date",
                "horizon": "Horizon",
                "experiment": "Experiment",
                "source_data_date": "Source Data Date",
            }
        )

        st.markdown("### Latest prediction batch")
        visible_columns = [
            "Asset", "Direction", "Probability UP", "Probability DOWN",
            "Confidence", "Horizon", "Experiment", "Source Data Date",
        ]
        st.dataframe(
            display[[c for c in visible_columns if c in display.columns]],
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("### Probability comparison")
        chart_data = latest[["asset", "probability_up", "probability_down"]].melt(
            id_vars="asset",
            var_name="Outcome",
            value_name="Probability",
        )
        chart_data["Outcome"] = chart_data["Outcome"].map(
            {
                "probability_up": "UP",
                "probability_down": "DOWN",
            }
        )
        fig = px.bar(
            chart_data,
            x="asset",
            y="Probability",
            color="Outcome",
            barmode="group",
            text_auto=".1%",
            labels={"asset": "Cryptocurrency", "Probability": "Probability"},
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        fig.update_layout(height=420)
        themed_chart(fig, use_container_width=True)



# ============================================================
# CRYPTO PREDICTION
# ============================================================

elif page == "Crypto Prediction":

    st.title("🔮 Crypto Prediction")
    st.write(
        """
        View the model's out-of-sample probability forecast for
        the next-day cryptocurrency price movement.
        """
    )

    c1, c2 = st.columns(2)

    with c1:
        asset = st.selectbox(
            "Cryptocurrency",
            ASSETS,
        )

    with c2:
        feature_label = st.selectbox(
            "Feature Set",
            list(FEATURE_SETS.keys()),
            index=0,
        )

    feature_suffix = FEATURE_SETS[feature_label]

    predictions = load_predictions(feature_suffix)
    if predictions is not None:
        predictions = predictions[predictions["asset"] == asset].copy()

    if predictions is None or predictions.empty:
        show_missing(
            f"Prediction file not found for {asset}: "
            f"{feature_suffix}_predictions_1d.csv"
        )
    else:

        predictions = predictions.dropna(
            subset=["timestamp"]
        ).sort_values("timestamp")

        dates = list(
            predictions["timestamp"].unique()
        )

        selected_date = st.selectbox(
            "Prediction Date",
            dates,
            index=len(dates) - 1,
            key=f"coin_date_{asset}_{feature_suffix}_{dates[-1]}",
            format_func=lambda x:
                pd.Timestamp(x).strftime("%Y-%m-%d"),
        )

        selected_date = pd.Timestamp(selected_date)

        rows = predictions[
            predictions["timestamp"] == selected_date
        ]

        if rows.empty:
            pass
        else:
            row = rows.iloc[0]

            probability = float(
                np.clip(
                    safe_value(
                        row,
                        "prob_positive",
                        0.5,
                    ),
                    0,
                    1,
                )
            )

            prediction = int(
                safe_value(
                    row,
                    "prediction",
                    int(probability >= 0.5),
                )
            )

            confidence = float(
                safe_value(
                    row,
                    "confidence",
                    abs(probability - 0.5) * 2,
                )
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Positive Return Probability",
                pct(probability, 1),
            )
            c2.metric(
                "Prediction",
                "↑ Positive" if prediction == 1
                else "↓ Negative",
            )
            c3.metric(
                "Confidence",
                pct(confidence, 1),
            )
            c4.metric(
                "Date",
                selected_date.strftime("%Y-%m-%d"),
            )

            # Probability gauge
            st.markdown("### Probability Forecast")

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    title={
                        "text":
                        "Probability of Positive Movement"
                    },
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "threshold": {
                            "line": {
                                "width": 4
                            },
                            "value": 50,
                        },
                    },
                )
            )

            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=60, b=20),
            )

            themed_chart(
                fig,
                use_container_width=True,
            )

            st.markdown("### Model Information")

            info = pd.DataFrame(
                [
                    ["Asset", asset],
                    ["Data Source", row["prediction_source"]],
                    ["Feature Set", feature_label],
                    ["Prediction Horizon", "1 day"],
                    ["Probability", pct(probability, 2)],
                    [
                        "Prediction",
                        "Positive"
                        if prediction == 1
                        else "Negative",
                    ],
                    ["Confidence", pct(confidence, 2)],
                ],
                columns=["Metric", "Value"],
            )

            st.dataframe(
                info,
                hide_index=True,
                use_container_width=True,
            )

            if feature_suffix in {
                "market_twitter",
                "market_twitter_trends",
            }:
                pass

# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Prediction Tracking":
    st.title("Prediction Tracking")
    st.caption("Daily stored forecasts and verified next-day outcomes")
    if st.button("Refresh tracking"):
        load_stored_predictions.clear()
        load_prediction_evaluation_details.clear()
        read_csv.clear()
        read_parquet.clear()
    cols = st.columns(3)
    asset_filter = cols[0].selectbox("Asset", ["All assets"] + ASSETS, key="tracking_asset")
    model = cols[1].selectbox("Model inputs", list(FEATURE_SETS), key="tracking_model")
    period = cols[2].selectbox("Period", ["7 days", "30 days", "90 days", "All"], index=1, key="tracking_period")
    stored = load_stored_predictions(FEATURE_SETS[model]).copy()
    if stored.empty:
        st.caption("No daily forecasts stored for this model.")
    else:
        stored["prediction_date"] = pd.to_datetime(stored["prediction_date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
        stored["probability_up"] = pd.to_numeric(stored["probability_up"], errors="coerce")
        stored = stored.dropna(subset=["prediction_date", "probability_up"])
        stored = stored[stored["probability_up"].between(0, 1)].drop_duplicates(["asset", "prediction_date"], keep="last")
        if asset_filter != "All assets":
            stored = stored[stored["asset"] == asset_filter]
        if stored.empty:
            st.caption("No forecasts for this selection.")
        else:
            newest = stored["prediction_date"].max()
            generated = pd.to_datetime(stored["generated_at_utc"], errors="coerce", utc=True).max()
            age = (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - newest).days
            st.caption(f"Latest forecast date: {newest:%Y-%m-%d} · {age} calendar days ago · Generated (UTC): {generated}")
            if period != "All":
                stored = stored[stored["prediction_date"] >= newest - pd.Timedelta(days=int(period.split()[0])-1)]
            history = stored.copy()
            # Join by prediction ID where possible, never infer an outcome from a missing evaluation.
            details = load_prediction_evaluation_details()
            history["actual_up"] = np.nan
            if details is not None and not details.empty and "actual_up" in details:
                d = details.copy()
                if "prediction_id" in d and "id" in history:
                    d = d.drop_duplicates("prediction_id", keep="last")
                    history["actual_up"] = history["id"].map(d.set_index("prediction_id")["actual_up"])
                elif {"asset", "prediction_date", "experiment", "probability_up", "direction"}.issubset(d.columns):
                    d["prediction_date"] = pd.to_datetime(d["prediction_date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
                    keys = ["asset", "prediction_date", "experiment", "direction"]
                    d = d.drop_duplicates(keys, keep="last")
                    history = history.drop(columns="actual_up").merge(d[keys + ["actual_up", "probability_up"]].rename(columns={"probability_up":"evaluated_probability"}), on=keys, how="left")
                    history.loc[~np.isclose(history["probability_up"], pd.to_numeric(history["evaluated_probability"], errors="coerce"), atol=1e-9, rtol=0), "actual_up"] = np.nan
            history["actual_up"] = pd.to_numeric(history["actual_up"], errors="coerce")
            history["Actual"] = history["actual_up"].map({1: "UP", 0: "DOWN"}).fillna("Pending / unavailable")
            history["Predicted"] = history["direction"].astype(str).str.upper()
            known = history["actual_up"].isin([0, 1]) & history["Predicted"].isin(["UP", "DOWN"])
            history["Result"] = np.where(known, np.where(history["Predicted"] == history["Actual"], "Correct", "Incorrect"), "Pending / unavailable")
            correct = int(history["Result"].eq("Correct").sum())
            incorrect = int(history["Result"].eq("Incorrect").sum())
            metrics = st.columns(5)
            for col, label, value in zip(metrics, ["Forecasts", "Correct", "Incorrect", "Pending / unavailable", "Accuracy"], [len(history), correct, incorrect, len(history)-correct-incorrect, pct(correct/(correct+incorrect), 1) if correct+incorrect else "—"]):
                col.metric(label, value)
            fig = px.line(history.sort_values("prediction_date"), x="prediction_date", y="probability_up", color="asset", markers=True, title="UP probability history")
            fig.add_hline(y=0.5, line_dash="dash")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            themed_chart(fig, use_container_width=True)
            evaluated = history.loc[known].copy()
            if not evaluated.empty:
                evaluated["correct"] = evaluated["Result"].eq("Correct").astype(int)
                daily = evaluated.groupby("prediction_date")["correct"].agg(["sum", "count"]).sort_index()
                daily["accuracy"] = daily["sum"] / daily["count"]
                daily["rolling"] = daily["sum"].rolling("7D").sum() / daily["count"].rolling("7D").sum()
                fig = px.line(daily.reset_index(), x="prediction_date", y=["accuracy", "rolling"], markers=True, title="Daily and trailing 7-day accuracy")
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                themed_chart(fig, use_container_width=True)
                comparison = pd.crosstab(evaluated["Actual"], evaluated["Predicted"]).reindex(index=["UP", "DOWN"], columns=["UP", "DOWN"], fill_value=0)
                fig = go.Figure(go.Heatmap(z=comparison.values, x=comparison.columns.tolist(), y=comparison.index.tolist(), text=comparison.values, texttemplate="%{text}", colorscale="Blues"))
                fig.update_layout(title="Actual vs predicted direction", xaxis_title="Predicted", yaxis_title="Actual")
                themed_chart(fig, use_container_width=True)
            st.subheader("Forecast history")
            result_filter = st.selectbox("Result", ["All", "Correct", "Incorrect", "Pending / unavailable"], key="tracking_result")
            table = history.sort_values("prediction_date", ascending=False)[["prediction_date", "asset", "probability_up", "Predicted", "Actual", "Result", "generated_at_utc"]]
            if result_filter != "All":
                table = table[table["Result"] == result_filter]
            st.dataframe(table, hide_index=True, use_container_width=True, column_config={"probability_up": st.column_config.NumberColumn("UP probability", format="%.3f")})
            st.download_button("Download forecast history CSV", table.to_csv(index=False).encode("utf-8"), "cryptotrack_prediction_history.csv", "text/csv")


elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write(
        "Out-of-sample performance calculated only after a stored prediction "
        "has a known next-day market outcome."
    )

    if st.button("↻ Refresh evaluation metrics"):
        load_prediction_evaluation_summary.clear()
        load_prediction_evaluation_details.clear()
        read_csv.clear()

    evaluation = load_prediction_evaluation_summary()
    details = load_prediction_evaluation_details()

    if evaluation is None or evaluation.empty:
        st.caption(
            "No evaluated predictions available yet."
        )
    else:
        evaluation = evaluation.copy()
        if "scope" not in evaluation.columns:
            evaluation["scope"] = "OVERALL"
        overall_rows = evaluation[
            evaluation["scope"].astype(str).str.upper().eq("OVERALL")
        ]
        selected = overall_rows.iloc[0] if not overall_rows.empty else evaluation.iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Evaluated Predictions", str(int(selected.get("observations", 0))))
        c2.metric("Accuracy", pct(selected.get("accuracy"), 1))
        c3.metric("Precision (UP)", pct(selected.get("precision_up"), 1))
        c4.metric("Recall (UP)", pct(selected.get("recall_up"), 1))
        c5.metric("Brier Score", num(selected.get("brier_score"), 4))

        st.markdown("### Performance by cryptocurrency")
        asset_metrics = evaluation[
            ~evaluation["scope"].astype(str).str.upper().eq("OVERALL")
        ].copy()
        metric_cols = [c for c in [
            "scope", "observations", "accuracy", "precision_up",
            "recall_up", "f1_up", "brier_score"
        ] if c in asset_metrics.columns]
        if not asset_metrics.empty and metric_cols:
            display = asset_metrics[metric_cols].rename(columns={
                "scope": "Asset", "observations": "Observations",
                "accuracy": "Accuracy", "precision_up": "Precision UP",
                "recall_up": "Recall UP", "f1_up": "F1 UP",
                "brier_score": "Brier Score",
            })
            for col in ["Accuracy", "Precision UP", "Recall UP", "F1 UP"]:
                if col in display.columns:
                    display[col] = display[col].map(lambda x: pct(x, 1))
            if "Brier Score" in display.columns:
                display["Brier Score"] = display["Brier Score"].map(lambda x: num(x, 4))
            st.dataframe(display, hide_index=True, use_container_width=True)

            if {"scope", "accuracy", "f1_up", "brier_score"}.issubset(asset_metrics.columns):
                chart = asset_metrics.melt(
                    id_vars="scope", value_vars=["accuracy", "f1_up"],
                    var_name="Metric", value_name="Score"
                )
                chart["Metric"] = chart["Metric"].map({
                    "accuracy": "Accuracy", "f1_up": "F1 (UP)"
                })
                fig = px.bar(
                    chart, x="scope", y="Score", color="Metric", barmode="group",
                    title="Classification performance by asset",
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                themed_chart(fig, use_container_width=True)

        st.markdown("### Prediction outcome history")
        if details is not None and not details.empty:
            history = details.copy()
            if "prediction_date" in history.columns:
                history["prediction_date"] = pd.to_datetime(history["prediction_date"], errors="coerce")
            if "is_correct" in history.columns:
                history["is_correct"] = pd.to_numeric(history["is_correct"], errors="coerce")
                history["Result"] = np.where(history["is_correct"] == 1, "Correct", "Incorrect")
            if {"prediction_date", "is_correct"}.issubset(history.columns):
                trend = history.groupby("prediction_date", as_index=False)["is_correct"].mean()
                fig = px.line(
                    trend, x="prediction_date", y="is_correct", markers=True,
                    title="Daily prediction accuracy across evaluated assets",
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                themed_chart(fig, use_container_width=True)
            show_cols = [c for c in [
                "prediction_date", "asset", "experiment", "probability_up",
                "direction", "actual_up", "is_correct", "brier_loss"
            ] if c in history.columns]
            if show_cols:
                st.dataframe(history[show_cols].tail(100), hide_index=True, use_container_width=True)
        st.caption(
            "Brier score is a probability error metric; lower is better. "
            "Accuracy and F1 are historical out-of-sample measurements, not guarantees."
        )


# ============================================================
# BACKTESTING
# ============================================================

elif page == "Backtesting":

    st.title("📈 Backtesting & Strategy Analysis")
    st.write(
        "Historical strategy simulations, not live returns."
    )

    summary = read_csv(BACKTEST_DIR / "multi_source_portfolio_summary.csv")
    if summary is None or summary.empty:
        show_missing("Backtest summary not found: backtests/multi_source_portfolio_summary.csv")
    else:
        required = {"strategy", "sharpe"}
        if not required.issubset(summary.columns):
            st.error("The backtest summary is missing required columns: strategy and/or sharpe.")
        else:
            data = summary.copy()
            numeric_cols = [
                "annualized_return", "annualized_volatility", "sharpe",
                "sortino", "max_drawdown", "average_turnover",
                "total_transaction_cost", "rebalance_days"
            ]
            for col in numeric_cols:
                if col in data.columns:
                    data[col] = pd.to_numeric(data[col], errors="coerce")

            filters = st.columns(3)
            strategies = sorted(data["strategy"].dropna().astype(str).unique())
            selected_strategies = filters[0].multiselect(
                "Strategy", strategies, default=strategies
            )
            features = sorted(data["feature_set"].dropna().astype(str).unique()) if "feature_set" in data else []
            selected_features = filters[1].multiselect(
                "Feature set", features, default=features
            ) if features else []
            rebalance_values = sorted(data["rebalance_days"].dropna().unique().tolist()) if "rebalance_days" in data else []
            selected_rebalances = filters[2].multiselect(
                "Rebalance (days)", rebalance_values, default=rebalance_values
            ) if rebalance_values else []

            filtered = data[data["strategy"].astype(str).isin(selected_strategies)]
            if features:
                filtered = filtered[filtered["feature_set"].astype(str).isin(selected_features)]
            if rebalance_values:
                filtered = filtered[filtered["rebalance_days"].isin(selected_rebalances)]

            if filtered.empty:
                pass
            else:
                best = filtered.sort_values("sharpe", ascending=False).iloc[0]
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Top Sharpe", num(best.get("sharpe"), 3))
                c2.metric("Annualized Return", pct(best.get("annualized_return"), 2))
                c3.metric("Annualized Volatility", pct(best.get("annualized_volatility"), 2))
                c4.metric("Maximum Drawdown", pct(best.get("max_drawdown"), 2))
                c5.metric("Total Transaction Cost", pct(best.get("total_transaction_cost"), 3))

                st.markdown("### Risk and return comparison")
                if {"annualized_return", "annualized_volatility", "strategy"}.issubset(filtered.columns):
                    plot_df = filtered.copy()
                    if "feature_set" in plot_df:
                        plot_df["Configuration"] = plot_df["strategy"].astype(str) + " · " + plot_df["feature_set"].astype(str)
                    else:
                        plot_df["Configuration"] = plot_df["strategy"].astype(str)
                    fig = px.scatter(
                        plot_df, x="annualized_volatility", y="annualized_return",
                        color="strategy", symbol="feature_set" if "feature_set" in plot_df else None,
                        hover_data=[c for c in ["rebalance_days", "sharpe", "sortino", "max_drawdown"] if c in plot_df.columns],
                        labels={"annualized_volatility": "Annualized volatility", "annualized_return": "Annualized return"},
                        title="Return vs. volatility by backtest configuration",
                    )
                    fig.update_xaxes(tickformat=".0%")
                    fig.update_yaxes(tickformat=".0%")
                    themed_chart(fig, use_container_width=True)

                st.markdown("### Sharpe ratio by strategy")
                if "feature_set" in filtered and "rebalance_days" in filtered:
                    fig = px.bar(
                        filtered, x="rebalance_days", y="sharpe", color="strategy",
                        facet_col="feature_set", barmode="group",
                        title="Sharpe ratio across rebalance frequencies",
                    )
                    themed_chart(fig, use_container_width=True)

                st.markdown("### Full backtest results")
                preferred = [
                    "feature_set", "strategy", "rebalance_days", "annualized_return",
                    "annualized_volatility", "sharpe", "sortino", "max_drawdown",
                    "average_turnover", "total_transaction_cost"
                ]
                cols = [c for c in preferred if c in filtered.columns]
                table = filtered[cols].sort_values("sharpe", ascending=False).copy()
                for col in ["annualized_return", "annualized_volatility", "max_drawdown", "average_turnover", "total_transaction_cost"]:
                    if col in table.columns:
                        table[col] = table[col].map(lambda x: pct(x, 2 if col != "total_transaction_cost" else 3))
                for col in ["sharpe", "sortino"]:
                    if col in table.columns:
                        table[col] = table[col].map(lambda x: num(x, 3))
                st.dataframe(table, hide_index=True, use_container_width=True)

            st.markdown("### Sensitivity analysis")
            sensitivity_files = {
                "Transaction-cost sensitivity": BACKTEST_DIR / "transaction_cost_sensitivity.csv",
                "Probability constraint (φ) sensitivity": BACKTEST_DIR / "phi_sensitivity.csv",
            }
            tabs = st.tabs(list(sensitivity_files.keys()))
            for tab, (label, path) in zip(tabs, sensitivity_files.items()):
                with tab:
                    sensitivity = read_csv(path)
                    if sensitivity is None or sensitivity.empty:
                        st.caption(f"No saved results found for {label}: {path.name}")
                    else:
                        st.dataframe(sensitivity, hide_index=True, use_container_width=True)



# ============================================================
# PORTFOLIO ALLOCATION
# ============================================================

elif page == "Portfolio Allocation":

    st.title("💼 Portfolio Allocation")
    feature_label = st.selectbox(
        "Prediction Feature Set",
        list(FEATURE_SETS.keys()),
        index=0,
    )

    rebalance_days = st.selectbox(
        "Rebalance Frequency",
        [1, 7, 30],
        index=2,
    )

    feature_suffix = FEATURE_SETS[feature_label]

    if feature_suffix in {
        "market_twitter",
        "market_twitter_trends",
    }:
        pass

    predictions = load_predictions(feature_suffix)

    if predictions is None or predictions.empty:
        show_missing(
            "No prediction files were found for the selected "
            "feature set."
        )
        st.stop()

    coverage = predictions.groupby("timestamp")["asset"].nunique()
    dates = sorted(coverage[coverage == len(ASSETS)].index)
    if not dates:
        st.error("No prediction date has complete coverage of all seven assets.")
        st.stop()

    selected_date = st.selectbox(
        "Prediction Date",
        dates,
        index=len(dates) - 1,
        key=f"portfolio_date_{feature_suffix}_{dates[-1]}",
        format_func=lambda x:
            pd.Timestamp(x).strftime("%Y-%m-%d"),
    )

    selected_date = pd.Timestamp(selected_date)

    daily = predictions[
        predictions["timestamp"] == selected_date
    ].copy()

    # --------------------------------------------------------
    # Historical prices
    # --------------------------------------------------------

    st.caption("Prediction source: " + ", ".join(sorted(daily["prediction_source"].unique())))
    prices = load_prices()

    if prices is not None:

        historical_returns = (
            prices.pct_change()
            .loc[lambda x: x.index <= selected_date]
            .tail(COVARIANCE_WINDOW)
            .reindex(columns=ASSETS)
        )

        covariance = historical_returns.cov().values

    else:
        covariance = np.eye(len(ASSETS))

    covariance = np.nan_to_num(
        covariance,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    covariance = (
        covariance + covariance.T
    ) / 2.0

    covariance += (
        np.eye(len(ASSETS)) * 1e-8
    )

    # --------------------------------------------------------
    # Probability table
    # --------------------------------------------------------

    rows = []

    for asset in ASSETS:

        asset_data = daily[
            daily["asset"] == asset
        ]

        if asset_data.empty:
            probability = 0.5
            prediction = 1
            available = False
        else:
            row = asset_data.iloc[0]

            probability = float(
                np.clip(
                    safe_value(
                        row,
                        "prob_positive",
                        0.5,
                    ),
                    0,
                    1,
                )
            )

            prediction = int(
                safe_value(
                    row,
                    "prediction",
                    int(probability >= 0.5),
                )
            )

            available = True

        rows.append(
            {
                "Asset": asset,
                "Probability": probability,
                "Prediction": prediction,
                "Available": available,
            }
        )

    allocation = pd.DataFrame(rows)

    probabilities = allocation[
        "Probability"
    ].values

    weights = probability_gmv_weights(
        covariance,
        probabilities,
        phi=PHI,
    )

    allocation["Weight"] = weights

    allocation["Signal"] = np.where(
        allocation["Probability"] >= 0.5,
        "Bullish",
        "Bearish",
    )

    allocation = (
        allocation
        .sort_values("Weight", ascending=False)
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Model Date",
        selected_date.strftime("%Y-%m-%d"),
    )

    c2.metric(
        "Feature Set",
        feature_label,
    )

    largest = allocation.iloc[0]

    c3.metric(
        "Largest Allocation",
        largest["Asset"],
        pct(largest["Weight"], 1),
    )

    c4.metric(
        "Average Probability",
        pct(
            allocation["Probability"].mean(),
            1,
        ),
    )

    # --------------------------------------------------------
    # Allocation chart
    # --------------------------------------------------------

    st.markdown("## 📊 Portfolio Allocation")

    chart_col, table_col = st.columns(
        [1.35, 1]
    )

    with chart_col:

        fig = px.bar(
            allocation,
            x="Asset",
            y="Weight",
            color="Probability",
            text="Weight",
            color_continuous_scale="Blues",
        )

        fig.update_traces(
            texttemplate="%{text:.1%}",
            textposition="outside",
        )

        fig.update_yaxes(
            tickformat=".0%",
            range=[
                0,
                max(
                    0.35,
                    float(
                        allocation["Weight"].max()
                    ) * 1.25,
                ),
            ],
        )

        fig.update_layout(
            height=500,
            margin=dict(
                l=20,
                r=20,
                t=50,
                b=20,
            ),
            coloraxis_colorbar_title="Probability",
        )

        themed_chart(
            fig,
            use_container_width=True,
        )

    with table_col:

        display = allocation.copy()

        display["Probability"] = display[
            "Probability"
        ].map(lambda x: f"{x:.1%}")

        display["Weight"] = display[
            "Weight"
        ].map(lambda x: f"{x:.1%}")

        display["Prediction"] = display[
            "Prediction"
        ].map(
            lambda x:
                "↑ Positive"
                if x == 1
                else "↓ Negative"
        )

        display = display[
            [
                "Asset",
                "Probability",
                "Prediction",
                "Signal",
                "Weight",
            ]
        ]

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        f"Current configuration: {feature_label} · "
        f"{rebalance_days}-day rebalance · "
        f"{TRANSACTION_COST:.1%} transaction cost · "
        f"φ = {PHI:.2f}"
    )

# ============================================================
# END
# ============================================================
