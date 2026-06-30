"""Project settings in one place.

Paths and the model name live here so the training script and the API agree, and so they
can be changed with environment variables (handy in deployment). For a bigger project
you'd use pydantic-settings; a small module is enough here.
"""

from __future__ import annotations

import os
from pathlib import Path

# Where the raw data lives.
DATA_PATH = Path(os.getenv("FX_DATA_PATH", "data/dirty_fx_data.csv"))

# The model is trained on 5-minute bars. The API checks incoming data against this.
BAR_MINUTES = 5

# Model name/version, matching the notebook's model card.
MODEL_NAME = "fx_direction_rf_v1"

# Where the trained model is saved/loaded.
MODEL_DIR = Path(os.getenv("FX_MODEL_DIR", "models"))
MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}.joblib"
