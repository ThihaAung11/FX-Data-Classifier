"""Clean the raw FX price data.

The file has two kinds of bad data:

* a few missing ``Close`` prices (one 30-minute block), and
* one wrong price (``5.5``, while the real prices sit around 1.10).

We fix both using only past data, so the same code would also work on a live feed:

* find the bad price with a trailing median + MAD (a rule one spike can't fool), then
* fill the gaps by carrying the last good value forward (forward-fill).

We don't interpolate (draw a line across a gap), because that uses the price *after* the
gap — a peek at the future. We also replace the bad price instead of dropping its row, so
the 5-minute grid stays even.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EXPECTED_FREQ = pd.Timedelta(minutes=5)


@dataclass
class CleaningReport:
    """Short summary of what cleaning did — used in the notebook and README."""

    n_rows: int
    n_missing_close: int
    n_outliers: int
    n_bad_volume: int
    outlier_timestamps: list[pd.Timestamp]

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"rows={self.n_rows} missing_close={self.n_missing_close} "
            f"outliers={self.n_outliers} bad_volume={self.n_bad_volume} "
            f"outlier_at={[str(t) for t in self.outlier_timestamps]}"
        )


def load_raw(path: str) -> pd.DataFrame:
    """Load the CSV, parse timestamps, sort, and index by time."""
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    df = df.sort_values("Timestamp").set_index("Timestamp")
    return df


def detect_outliers(
    close: pd.Series, window: int = 20, n_mad: float = 5.0
) -> pd.Series:
    """Flag prices that sit too far from the recent normal range.

    For each price, compare it to the median of the previous ``window`` bars, and measure
    the "normal" wiggle with the MAD (median absolute deviation). We use median + MAD
    instead of mean + standard deviation because one huge spike would inflate the standard
    deviation and hide itself; the median and MAD barely move for a single bad point.

    The window only looks backwards, so this rule also works on a live feed.
    """
    median = close.rolling(window, min_periods=window).median()
    abs_dev = (close - median).abs()
    # The median needs a full window to warm up, so abs_dev starts late. Let MAD compute
    # on a half-window of valid values, otherwise a bad price in the first ~40 bars would
    # slip through (the real outlier here is far enough in that this is just a safety net).
    mad = abs_dev.rolling(window, min_periods=window // 2).median()
    # 1.4826 puts MAD on the same scale as a standard deviation.
    threshold = n_mad * 1.4826 * mad
    flags = abs_dev > threshold
    return flags.fillna(False)


def clean(
    df: pd.DataFrame, window: int = 20, n_mad: float = 5.0
) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy of ``df`` plus a short report.

    Steps: find outliers on ``Close`` -> blank them -> forward-fill the gaps -> check the
    5-minute grid is still even.
    """
    out = df.copy()
    n_missing_close = int(out["Close"].isna().sum())

    outlier_flags = detect_outliers(out["Close"], window=window, n_mad=n_mad)
    outlier_ts = list(out.index[outlier_flags])
    out.loc[outlier_flags, "Close"] = pd.NA

    # Carry the last good price forward. If the very first row is missing, back-fill it
    # once so the series has no NaN to start the indicators.
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce").ffill().bfill()

    n_bad_volume = 0
    if "Volume" in out.columns:
        # A 5-minute bar with zero (or missing) volume means "no data" — the same kind of
        # gap as a missing price. Treat it as missing and forward-fill, which also stops
        # the volume-change feature from dividing by zero.
        bad_volume = out["Volume"].isna() | (out["Volume"] <= 0)
        n_bad_volume = int(bad_volume.sum())
        out.loc[bad_volume, "Volume"] = pd.NA
        out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").ffill().bfill()

    _assert_regular_grid(out.index)

    report = CleaningReport(
        n_rows=len(out),
        n_missing_close=n_missing_close,
        n_outliers=len(outlier_ts),
        n_bad_volume=n_bad_volume,
        outlier_timestamps=outlier_ts,
    )
    return out, report


def _assert_regular_grid(index: pd.DatetimeIndex) -> None:
    """Safety check: every gap between rows is exactly 5 minutes."""
    diffs = index.to_series().diff().dropna().unique()
    if not (len(diffs) == 1 and diffs[0] == EXPECTED_FREQ):
        raise ValueError(f"Irregular time grid; observed gaps: {diffs}")
