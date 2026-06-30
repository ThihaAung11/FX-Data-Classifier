"""Simple baselines the model has to beat.

A score like "53%" means nothing on its own. We need a floor to compare against:

* **majority / stratified** (``DummyClassifier``) — guess without using the features.
* **momentum** — guess the next move equals the last move (``return_1 > 0``). This is the
  simplest real trading idea and a tougher bar than 50%.

If the model can't beat these, its features carry no signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

RANDOM_STATE = 42


def momentum_predictions(return_1: pd.Series) -> np.ndarray:
    """Guess up (1) when the last move was up, else down (0)."""
    return (return_1 > 0).astype(int).to_numpy()


def evaluate_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """Return accuracy and F1 for the majority, stratified, and momentum baselines."""
    results: dict[str, dict[str, float]] = {}

    for name, strategy in [("majority", "most_frequent"), ("stratified", "stratified")]:
        clf = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        results[name] = _scores(y_test, pred)

    mom = momentum_predictions(X_test["return_1"])
    results["momentum"] = _scores(y_test, mom)
    return results


def _scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
