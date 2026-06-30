"""The saved model object.

It lives in its own file (not ``train.py``) so that saving and loading work the same way
whether training is run as a script (``python -m src.train``) or imported by the API.
Otherwise the load would fail to find this class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RANDOM_STATE = 42


@dataclass
class ModelBundle:
    """The model plus everything the API needs to use it. The feature list travels with
    the model, so training and serving always agree on the inputs."""

    model: object
    feature_columns: list[str]
    metrics: dict = field(default_factory=dict)
    trained_at: str = ""
    random_state: int = RANDOM_STATE
    name: str = "fx_direction_rf_v1"   # human name/version (matches the notebook card)
    model_name: str = "random_forest"  # the algorithm
