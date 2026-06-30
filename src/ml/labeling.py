"""Make the label: did the next bar go up?

For each bar we look one step into the future:

    target = 1 if next close > this close else 0   (0 = flat or down)

This is the only step that uses the future, and that's fine — it's the answer we want the
model to predict. The features never look forward (see ``features.py``), so there is no
leak: the model guesses this future answer using only past data.
"""

from __future__ import annotations

import pandas as pd

TARGET_COLUMN = "target"


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add the up/down label for the next bar.

    The last row has no next bar, so it gets no label and is dropped.
    """
    out = df.copy()
    next_close = out["Close"].shift(-1)
    out[TARGET_COLUMN] = (next_close > out["Close"]).astype("float")
    out.loc[out.index[-1], TARGET_COLUMN] = pd.NA  # last row has no future bar
    return out.iloc[:-1]


def class_balance(target: pd.Series) -> dict[str, float]:
    """Return the up/down split as fractions. We check this is near 50/50."""
    counts = target.value_counts(normalize=True).to_dict()
    return {"down (0)": counts.get(0.0, 0.0), "up (1)": counts.get(1.0, 0.0)}
