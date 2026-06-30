"""Build the model's features.

This is the one place features are defined. Both training and the API import from here,
so the numbers are computed the same way in both and can't drift apart.

We don't feed the raw price to the model. The price (~1.10) barely moves and slowly
drifts, so the model would just learn a price level and break when price drifts somewhere
new. Instead we use values that stay in the same range over time:

* ``rsi_14``    — momentum, 0-100
* ``sma_dist``  — how far price is from its 20-bar average (``close / SMA20 - 1``)
* ``return_1``  — the last 5-minute % change
* ``vol_change``— the last % change in volume

Every feature uses only past and current data, never the future.
"""

from __future__ import annotations

import math

import pandas as pd

SMA_WINDOW = 20
RSI_PERIOD = 14

# The exact features the model expects, in order. Training and the API both use this.
FEATURE_COLUMNS: list[str] = ["rsi_14", "sma_dist", "return_1", "vol_change"]

# How many past bars we need before the features are ready. SMA needs 20 bars; RSI needs
# period+1. Use the larger one.
MIN_HISTORY = SMA_WINDOW + 1


def sma(close: pd.Series, window: int = SMA_WINDOW) -> pd.Series:
    """Simple moving average of ``close``."""
    return close.rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """RSI (Relative Strength Index), the standard Wilder version.

    It compares the size of recent up-moves to down-moves over ``period`` bars and returns
    a 0-100 number: high means price is pushing up, low means pushing down. Wilder smooths
    the average gain/loss with an EMA of ``alpha = 1 / period`` (``adjust=False``).
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi_values = 100.0 - (100.0 / (1.0 + rs))
    # No down-moves in the window -> RS is +inf -> RSI = 100, which is correct.
    rsi_values = rsi_values.where(avg_loss != 0, 100.0)
    return rsi_values


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all model features to a cleaned frame.

    The first ~20 rows still have NaN features (the moving average isn't ready yet). We
    drop them later, after labeling, so the label and features stay lined up.
    """
    out = df.copy()
    close = out["Close"]

    out["sma_20"] = sma(close)  # shown in charts only, NOT a model feature
    out["rsi_14"] = rsi(close)
    out["sma_dist"] = close / out["sma_20"] - 1.0
    out["return_1"] = close.pct_change()
    out["vol_change"] = (
        out["Volume"].pct_change() if "Volume" in out.columns else 0.0
    )
    return out


def compute_feature_row(closes: list[float], volumes: list[float] | None = None) -> dict[str, float]:
    """Build the latest feature row from a window of recent bars.

    Handy when a caller has raw prices instead of ready-made features. It reuses the same
    functions above, so the result matches training exactly. ``closes`` needs at least
    :data:`MIN_HISTORY` points, oldest first.
    """
    if len(closes) < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} closes, got {len(closes)}")
    if volumes is None:
        volumes = [0.0] * len(closes)

    df = pd.DataFrame({"Close": closes, "Volume": volumes})
    feats = add_features(df).iloc[-1]
    # Guard the serving path: if a value comes out non-finite (e.g. a zero prior volume),
    # fall back to 0.0 so we never hand the model a NaN/inf.
    out = {}
    for col in FEATURE_COLUMNS:
        value = float(feats[col])
        out[col] = value if math.isfinite(value) else 0.0
    return out
