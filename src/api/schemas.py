"""The shapes of data the API accepts and returns.

The user sends **recent prices**, not ready-made features — a normal caller has prices,
not RSI/SMA values. The server turns those prices into features, so the caller can't get
the feature math wrong.

The model is trained on 5-minute bars. If the caller also sends ``timestamps``, we check
the spacing is really 5 minutes and reject anything else (e.g. 10-minute data), instead of
returning a confident but wrong answer.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from pydantic import BaseModel, Field, model_validator

from src.config import BAR_MINUTES
from src.ml.features import MIN_HISTORY


class PredictRequest(BaseModel):
    """What the caller sends: a window of recent bars, oldest first."""

    closes: list[float] = Field(
        ..., description=f"recent close prices, oldest first (at least {MIN_HISTORY})"
    )
    volumes: list[float] = Field(
        ..., description="the matching volumes, oldest first"
    )
    timestamps: list[datetime] | None = Field(
        None,
        description="optional time of each bar. If given, the spacing must be "
        f"{BAR_MINUTES} minutes — the API rejects other intervals.",
    )
    as_of: datetime | None = Field(
        None,
        description="optional time of the latest bar. Not a model input — used to say "
        "which bar we predict, and for logging.",
    )

    @model_validator(mode="after")
    def _check(self) -> "PredictRequest":
        if len(self.closes) != len(self.volumes):
            raise ValueError("closes and volumes must have the same length")
        if len(self.closes) < MIN_HISTORY:
            raise ValueError(f"need at least {MIN_HISTORY} bars, got {len(self.closes)}")
        if any(not math.isfinite(p) or p <= 0 for p in self.closes):
            raise ValueError("closes must be positive, finite numbers")
        if any(not math.isfinite(v) or v < 0 for v in self.volumes):
            raise ValueError("volumes must be non-negative, finite numbers")

        if self.timestamps is not None:
            if len(self.timestamps) != len(self.closes):
                raise ValueError("timestamps must match the number of bars")
            expected = timedelta(minutes=BAR_MINUTES)
            gaps = [self.timestamps[i] - self.timestamps[i - 1]
                    for i in range(1, len(self.timestamps))]
            if any(g != expected for g in gaps):
                bad = next(g for g in gaps if g != expected)
                raise ValueError(
                    f"bars must be {BAR_MINUTES} minutes apart; found a gap of {bad}. "
                    "This model only handles 5-minute bars."
                )
        return self

    def latest_time(self) -> datetime | None:
        """The time of the most recent bar, from as_of or the last timestamp."""
        if self.as_of is not None:
            return self.as_of
        if self.timestamps:
            return self.timestamps[-1]
        return None


class PredictResponse(BaseModel):
    """What the caller gets back."""

    prediction: int = Field(..., description="1 = up next bar, 0 = flat/down")
    direction: str = Field(..., description="'up' or 'down'")
    score_up: float = Field(
        ...,
        description="model score for 'up' (0-1). A confidence score, NOT a calibrated "
        "probability — 0.64 does not mean a 64% chance.",
    )
    predicts_for: datetime | None = Field(
        None, description="the bar we predict: the latest bar's time + 5 minutes"
    )
    model_name: str = Field(..., description="which model version answered")
