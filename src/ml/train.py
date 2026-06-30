"""Train the price-direction model and save it.

Avoiding data leakage is the main goal here, so we are careful in a few places:

* features only use past data (``features.py``); only the label looks forward;
* the train/test split is by time (``shuffle=False``), never random;
* cross-validation uses ``TimeSeriesSplit`` (train on the past, test on the future);
* the headline score comes from a walk-forward test (retrain on a growing history, test
  on the next block) — the fair way to score a small time series;
* we compare the model against simple baselines and the 50% coin flip, with a confidence
  interval so we know if any edge is real.

Run:  ``uv run python -m src.train``
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src.config import DATA_PATH, MODEL_NAME, MODEL_PATH
from src.ml.baselines import evaluate_baselines
from src.ml.cleaning import clean, load_raw
from src.ml.features import FEATURE_COLUMNS, add_features
from src.ml.labeling import TARGET_COLUMN, add_label, class_balance
from src.model_bundle import ModelBundle

RANDOM_STATE = 42
TEST_FRACTION = 0.2


# --------------------------------------------------------------------------- #
# Model factory (easy to swap — Random Forest is the one we ship)
# --------------------------------------------------------------------------- #
def get_model(name: str = "random_forest"):
    """Return an untrained model. RF by default; add models here to compare them."""
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=4,  # shallow trees: small, weak-signal data overfits easily
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if name == "lightgbm":  # used by the notebook comparison only
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    raise ValueError(f"unknown model: {name}")


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def build_dataset(path: str = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """clean -> features -> label -> drop the warm-up and last rows. Returns X, y."""
    raw = load_raw(path)
    cleaned, _ = clean(raw)
    featured = add_features(cleaned)
    labeled = add_label(featured)

    usable = labeled.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    X = usable[FEATURE_COLUMNS]
    y = usable[TARGET_COLUMN].astype(int)
    return X, y


def chronological_split(
    X: pd.DataFrame, y: pd.Series, test_fraction: float = TEST_FRACTION
):
    """Split by time: the newest ``test_fraction`` of rows become the test set."""
    n_test = int(len(X) * test_fraction)
    split = len(X) - n_test
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def binomial_ci(n_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy. Tells us how noisy the score is."""
    if n_total == 0:
        return (float("nan"), float("nan"))
    p = n_correct / n_total
    half = z * math.sqrt(p * (1 - p) / n_total)
    return (max(0.0, p - half), min(1.0, p + half))


def walk_forward_backtest(
    X: pd.DataFrame, y: pd.Series, model_name: str = "random_forest", n_splits: int = 5
) -> dict[str, float]:
    """Walk-forward test: retrain on the past, predict the next block, and repeat.

    Collects the predictions from every step (each one made on unseen future bars) and
    reports the overall accuracy with a confidence interval. This is the fair headline
    score for a small time series.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    correct = 0
    total = 0
    for train_idx, test_idx in tscv.split(X):
        model = get_model(model_name)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        correct += int((pred == y.iloc[test_idx].to_numpy()).sum())
        total += len(test_idx)
    acc = correct / total
    lo, hi = binomial_ci(correct, total)
    return {"accuracy": acc, "ci_low": lo, "ci_high": hi, "n": total}


def evaluate_holdout(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Score the model on the held-out test set with several metrics."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    correct = int((pred == y_test.to_numpy()).sum())
    lo, hi = binomial_ci(correct, len(y_test))
    return {
        "accuracy": float((pred == y_test.to_numpy()).mean()),
        "accuracy_ci_low": lo,
        "accuracy_ci_high": hi,
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


# --------------------------------------------------------------------------- #
# Main training routine
# --------------------------------------------------------------------------- #
def train(model_name: str = "random_forest", save: bool = True) -> ModelBundle:
    X, y = build_dataset()
    X_train, X_test, y_train, y_test = chronological_split(X, y)

    print(f"dataset: {len(X)} usable rows, {len(FEATURE_COLUMNS)} features")
    print(f"class balance (all): {class_balance(y)}")
    print(f"train/test (chronological): {len(X_train)} / {len(X_test)}\n")

    # Time-aware cross-validation, on the training part only.
    model = get_model(model_name)
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy")
    print(f"TimeSeriesSplit CV accuracy (train): "
          f"{cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # Walk-forward over the whole series — the headline number.
    wf = walk_forward_backtest(X, y, model_name)
    print(f"walk-forward accuracy: {wf['accuracy']:.3f} "
          f"(95% CI {wf['ci_low']:.3f}-{wf['ci_high']:.3f}, n={wf['n']})")

    # Train the final model and score it on the untouched test set.
    model = get_model(model_name)
    model.fit(X_train, y_train)
    holdout = evaluate_holdout(model, X_test, y_test)

    # The same test set, scored by the simple baselines — the floor to beat.
    baselines = evaluate_baselines(X_train, y_train, X_test, y_test)

    print("\n--- holdout (model vs. baselines vs. 50%) ---")
    print(f"{'model (RF)':<14} acc={holdout['accuracy']:.3f} "
          f"(CI {holdout['accuracy_ci_low']:.3f}-{holdout['accuracy_ci_high']:.3f}) "
          f"bal_acc={holdout['balanced_accuracy']:.3f} "
          f"f1={holdout['f1']:.3f} auc={holdout['roc_auc']:.3f}")
    for name, sc in baselines.items():
        print(f"{name:<14} acc={sc['accuracy']:.3f} f1={sc['f1']:.3f}")
    print(f"{'coin-flip':<14} acc=0.500")
    print(f"confusion matrix [[TN, FP], [FN, TP]]: {holdout['confusion_matrix']}")

    bundle = ModelBundle(
        model=model,
        feature_columns=FEATURE_COLUMNS,
        metrics={"holdout": holdout, "walk_forward": wf, "baselines": baselines,
                 "cv_accuracy_mean": float(cv_scores.mean())},
        trained_at=datetime.now(timezone.utc).isoformat(),
        name=MODEL_NAME,
        model_name=model_name,
    )

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        print(f"\nsaved model bundle -> {MODEL_PATH}")
    return bundle


if __name__ == "__main__":
    train()
