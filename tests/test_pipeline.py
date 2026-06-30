"""Tests for the pipeline: feature math, cleaning, no future leaks, and the API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.cleaning import clean, detect_outliers, load_raw
from src.ml.features import (
    FEATURE_COLUMNS,
    add_features,
    compute_feature_row,
    rsi,
    sma,
)
from src.ml.labeling import add_label

DATA = "data/dirty_fx_data.csv"


# --------------------------------------------------------------------------- #
# Feature math
# --------------------------------------------------------------------------- #
def test_sma_matches_manual():
    s = pd.Series([1.0, 2, 3, 4, 5])
    assert sma(s, window=3).iloc[-1] == pytest.approx(4.0)  # mean(3,4,5)


def test_rsi_all_gains_is_100():
    s = pd.Series(np.arange(1, 30, dtype=float))  # strictly increasing
    assert rsi(s).iloc[-1] == pytest.approx(100.0)


def test_rsi_bounded_0_100():
    rng = np.random.default_rng(0)
    s = pd.Series(1.10 + rng.normal(0, 0.001, 200).cumsum())
    r = rsi(s).dropna()
    assert r.between(0, 100).all()


def test_feature_columns_have_no_raw_price_level():
    # The raw price and raw SMA drift over time, so they must not be model features.
    assert "Close" not in FEATURE_COLUMNS
    assert "sma_20" not in FEATURE_COLUMNS


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def test_clean_removes_outlier_and_fills_gaps():
    raw = load_raw(DATA)
    cleaned, report = clean(raw)
    assert cleaned["Close"].isna().sum() == 0
    assert cleaned["Close"].max() < 1.2  # the 5.5 tick is gone
    assert report.n_outliers >= 1
    assert report.n_missing_close == 6
    assert report.n_bad_volume == 6


def test_outlier_detector_flags_the_spike():
    s = pd.Series([1.10] * 30 + [5.5] + [1.10] * 5)
    flags = detect_outliers(s, window=20, n_mad=5)
    assert bool(flags.iloc[30]) is True


# --------------------------------------------------------------------------- #
# No-leakage guarantees
# --------------------------------------------------------------------------- #
def test_features_are_causal():
    """Changing a future bar must not change features at an earlier bar (no leak)."""
    raw = load_raw(DATA)
    cleaned, _ = clean(raw)

    base = add_features(cleaned)
    tampered = cleaned.copy()
    tampered.iloc[-1, tampered.columns.get_loc("Close")] *= 1.05  # perturb last bar
    after = add_features(tampered)

    # Features at an interior point t must be identical (only the future changed).
    t = len(cleaned) - 5
    pd.testing.assert_series_equal(
        base[FEATURE_COLUMNS].iloc[t], after[FEATURE_COLUMNS].iloc[t]
    )


def test_label_uses_next_bar_only():
    df = pd.DataFrame({"Close": [1.0, 2.0, 1.5, 1.5], "Volume": [1, 1, 1, 1]})
    labeled = add_label(df)
    # 1->2 up=1 ; 2->1.5 down=0 ; 1.5->1.5 flat=0 ; last row dropped
    assert list(labeled["target"]) == [1.0, 0.0, 0.0]
    assert len(labeled) == 3


def test_compute_feature_row_matches_full_pipeline():
    raw = load_raw(DATA)
    cleaned, _ = clean(raw)
    full = add_features(cleaned).iloc[-1]
    row = compute_feature_row(cleaned["Close"].tolist(), cleaned["Volume"].tolist())
    for col in FEATURE_COLUMNS:
        assert row[col] == pytest.approx(float(full[col]))


# --------------------------------------------------------------------------- #
# API smoke
# --------------------------------------------------------------------------- #
def test_api_health_and_predict():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app

    # `with` runs the lifespan handler, so the model is loaded.
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        # The caller sends recent prices, not features.
        raw = load_raw(DATA)
        cleaned, _ = clean(raw)
        closes = cleaned["Close"].tolist()[-30:]
        volumes = cleaned["Volume"].tolist()[-30:]

        r = client.post("/predict", json={"closes": closes, "volumes": volumes})
        assert r.status_code == 200
        body = r.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["score_up"] <= 1.0

        # Too few bars -> validation error.
        assert client.post("/predict", json={"closes": [1.1], "volumes": [10]}).status_code == 422


def test_api_predicts_next_bar_time():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app

    raw = load_raw(DATA)
    cleaned, _ = clean(raw)
    with TestClient(app) as client:
        r = client.post("/predict", json={
            "closes": cleaned["Close"].tolist()[-30:],
            "volumes": cleaned["Volume"].tolist()[-30:],
            "as_of": "2024-01-02T17:35:00",
        })
        assert r.status_code == 200
        # We predict the bar 5 minutes after the latest one.
        assert r.json()["predicts_for"] == "2024-01-02T17:40:00"


def test_api_rejects_non_5_minute_spacing():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app

    raw = load_raw(DATA)
    cleaned, _ = clean(raw)
    closes = cleaned["Close"].tolist()[-25:]
    volumes = cleaned["Volume"].tolist()[-25:]
    # 10-minute spacing, which the model was not trained on.
    timestamps = [f"2024-01-01T{8 + (i * 10) // 60:02d}:{(i * 10) % 60:02d}:00"
                  for i in range(len(closes))]
    r = client_post(app, {"closes": closes, "volumes": volumes, "timestamps": timestamps})
    assert r.status_code == 422
    assert "5 minutes apart" in r.text


def client_post(app, payload):
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        return client.post("/predict", json=payload)
