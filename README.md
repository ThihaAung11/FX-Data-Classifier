# FX Data Preprocessing & Baseline Classifier

> Clean a dirty 5-minute FX price file, build SMA/RSI features, label whether the next bar
> goes up, train a baseline classifier **without data leakage**, and serve it with FastAPI.

![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![Model](https://img.shields.io/badge/model-RandomForest-orange)
![Tests](https://img.shields.io/badge/tests-12%20passing-brightgreen)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

**Honest headline:** on 500 rows of 5-minute FX, the next bar's direction is **not
predictable** — the model sits at ~50% and its walk-forward confidence interval includes a
coin flip. So this project is about getting the **method** right (clean using only the past,
no data leakage, an honest test, a clean API), which is what a baseline on this data can
actually show. A model *claiming* a big edge here would be the real warning sign.

> 📓 **The full thought process is in the notebook:**
> **[`notebooks/fx_baseline.ipynb`](notebooks/fx_baseline.ipynb)** — every step explains
> *why* it's done and *what it costs*, in three passes: **Data Understanding → Training →
> Evaluation**. This README is the summary; the notebook is the reasoning.

### What the task asked for → where it is

| Requirement | Where |
|---|---|
| Data cleaning (missing values + outliers) | [`src/ml/cleaning.py`](src/ml/cleaning.py) · [choices below](#data-cleaning-choices) |
| Feature engineering (SMA-20, RSI) | [`src/ml/features.py`](src/ml/features.py) · [details below](#feature-engineering) |
| Labeling (1 = up next bar, else 0) | [`src/ml/labeling.py`](src/ml/labeling.py) |
| Baseline model + no data leakage | [`src/ml/train.py`](src/ml/train.py) · [how below](#preventing-data-leakage) |
| FastAPI `/predict` + run instructions | [`src/api/`](src/api/) · [quickstart](#quickstart) |
| Notebook walkthrough | [`notebooks/fx_baseline.ipynb`](notebooks/fx_baseline.ipynb) |

---

## Contents

- [Notebook — the thought process](#notebook--the-thought-process)
- [Quickstart](#quickstart)
- [API usage](#api-usage)
- [Data cleaning choices](#data-cleaning-choices)
- [Feature engineering](#feature-engineering)
- [Labeling](#labeling)
- [Preventing data leakage](#preventing-data-leakage)
- [Model performance](#model-performance)
- [Project layout](#project-layout)
- [Testing](#testing)
- [What I'd add for production](#what-id-add-for-production)
- [References](#references)

---

## Notebook — the thought process

**[`notebooks/fx_baseline.ipynb`](notebooks/fx_baseline.ipynb)** is the reasoning behind
every decision in this repo. It runs the same `src/` code (so it can't drift from the real
pipeline) and is organised in three passes — each step says *why* and *what it costs*:

1. **Data Understanding** — look at the file first, then *decide* how to clean it and which
   features the data can support (e.g. proving the `5.5` is a bad tick, not a real move).
2. **Training** — apply that plan: clean → features → label → split by time → fit.
3. **Evaluation** — beat naive baselines? Is any edge real, or noise?

Open it to follow the decisions; this README is the short version.

---

## Quickstart

```bash
uv sync --extra dev                          # install deps
uv run python -m src.ml.train                # clean → train → write the model
uv run pytest -q                             # run the test suite (12 tests)
uv run uvicorn src.api.main:app --reload     # serve the API → http://127.0.0.1:8000/docs
```

**Or with Docker** (no local Python setup — the image trains the model during the build):

```bash
docker build -t fx-classifier .
docker run -p 8000:8000 fx-classifier        # API live at http://127.0.0.1:8000
```

---

## API usage

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | predict the next bar's direction from recent prices |
| `GET`  | `/health`  | service status + which model is loaded |
| `GET`  | `/docs`    | interactive Swagger UI (try requests in the browser) |

**`/predict` takes recent prices, not pre-computed features.** A normal caller has prices,
not RSI/SMA values, so the server computes the features with the same code used in
training. It needs **at least 21 bars** (the SMA-20 / RSI-14 warm-up).

Optional fields:
- `timestamps` — the time of each bar. If sent, the API checks the spacing is **5 minutes**
  and rejects other intervals (e.g. 10-minute data), since the model is trained on 5-minute
  bars and would otherwise give a confident but wrong answer.
- `as_of` — the time of the latest bar. Not a model input; used to say which bar we predict
  and for logging.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data @examples/predict_normal.json
```

```jsonc
// request  (closes & volumes oldest first; see examples/ for full files)
{ "closes": [1.101, 1.099, /* ... */ 1.098],
  "volumes": [511, 343, /* ... */ 477],
  "as_of": "2024-01-02T17:35:00" }

// response
{ "prediction": 1,
  "direction": "up",
  "score_up": 0.64,                       // confidence score (0–1), NOT a calibrated probability
  "predicts_for": "2024-01-02T17:40:00",  // the bar we predict = latest bar + 5 min
  "model_name": "fx_direction_rf_v1" }
```

Ready-made example payloads in [`examples/`](examples/):

| File | Tests | Result |
|---|---|---|
| `predict_up.json` | a window the model reads as up | `200` → `direction: up` |
| `predict_down.json` | a window the model reads as down | `200` → `direction: down` |
| `predict_with_timestamps.json` | valid 5-minute spacing | `200` |
| `reject_10min_spacing.json` | 10-minute spacing | `422` (wrong interval) |
| `reject_too_few_bars.json` | only 3 bars | `422` (need ≥ 21) |

---

## Data cleaning choices

The raw file has three problems. Each is fixed using only past data, so the same code would
also work on a live feed.

| Problem | Found | Fix | Why |
|---|---|---|---|
| Missing `Close` (6 rows in a row) | 00:50–01:15 | **Forward-fill** (carry the last good price forward) | Drawing a line across the gap would use the price *after* the gap — a peek at the future. Forward-fill only uses the past. |
| One wrong price (`Close = 5.5`, the rest ~1.10) | 08:20 | **Trailing median + MAD** → blank it → forward-fill | A mean/standard-deviation rule gets pulled by the spike itself; the median and MAD don't. The window only looks back, so it works live. We replace the row instead of dropping it, to keep the 5-minute grid even. |
| Zero `Volume` (6 rows in a row) | 16:40–17:05 | Treat as missing → **forward-fill** | A 5-minute bar with zero volume is "no data", the same as a missing price. Filling it also stops the volume-change feature from dividing by zero. |

---

## Feature engineering

Built with Pandas in [`src/ml/features.py`](src/ml/features.py), imported by **both**
training and the API, so the feature math is identical in both (no train/serve mismatch).

| Feature | Meaning |
|---|---|
| `rsi_14` | momentum (standard Wilder RSI), always 0–100 |
| `sma_dist` | how far price is from its 20-bar average (`close / SMA20 − 1`) |
| `return_1` | the last 5-minute % change |
| `vol_change` | the last % change in volume |

**Why these and not the raw price:** the raw price (~1.10) barely moves and slowly drifts,
so the model would just learn a price level and break when price drifts somewhere new.
Instead we feed values that stay in the same range over time. No raw price level is ever a
feature.

---

## Labeling

`target = 1 if next close > this close else 0` (0 = flat or down). This is the **only** step
that uses the future, and that's fine — it's the answer we predict. The features never look
forward. The last row has no next bar, so it's dropped. The classes are about 50/50.

---

## Preventing data leakage

- **Split by time** — the newest 20% is the test set; never shuffled.
- **`TimeSeriesSplit`** for cross-validation, never random `KFold`.
- **Walk-forward test** (retrain on a growing past, test the next block) for the headline
  score.
- Features only use past data; warm-up rows are dropped *after* labeling, so the label and
  features stay lined up.
- The model is saved with its `feature_columns`, so the API feeds it exactly the inputs it
  was trained on.

---

## Model performance

RandomForest (shallow trees, balanced classes), scored on the time-based test set and by
walk-forward, against the simple baselines:

| Model | Accuracy | Notes |
|---|---|---|
| **RandomForest (walk-forward)** | **0.48** | 95% CI 0.43–0.53 — **includes 0.50** |
| RandomForest (test set) | 0.48 | balanced-acc 0.48, F1 0.51, ROC-AUC 0.44 |
| Majority-class baseline | 0.47 | |
| Stratified baseline | 0.49 | |
| Momentum baseline | 0.46 | |
| Coin flip | 0.50 | reference |

**What this means:** the model does not beat the simple baselines, and its confidence
interval includes 0.50 — so there is **no edge we can prove**. This is the expected result
for 5-minute FX on ~500 rows: at this horizon the next move is close to a coin flip, and the
data is tiny. The value here is a correct pipeline with no data leakage and an honest test —
not a money-making signal. LightGBM does not beat RandomForest either, so the smaller,
steadier model is the right baseline.

---

## Project layout

```
src/
├── ml/                 # the model side
│   ├── cleaning.py     # outlier (trailing median/MAD) + forward-fill
│   ├── features.py     # SMA-20, RSI-14, relative features — SHARED by train + serve
│   ├── labeling.py     # next-bar direction target
│   ├── baselines.py    # DummyClassifier + momentum baseline (the floor to beat)
│   └── train.py        # split by time, TimeSeriesSplit CV, walk-forward, RF, persist
├── api/                # the service side
│   ├── main.py         # FastAPI app + lifespan, POST /predict, GET /health
│   └── schemas.py      # request/response shapes (caller sends recent prices)
├── config.py           # paths + model name (env-overridable)
└── model_bundle.py     # the saved artifact (model + feature list + metrics)
notebooks/fx_baseline.ipynb   # EDA → clean → features → label → train → evaluate
examples/                     # ready-made /predict payloads
tests/test_pipeline.py        # feature math, cleaning, no-leakage, API smoke
Dockerfile                    # build + train + serve in one image
```

The split is deliberate: **`ml/` builds the model, `api/` serves it.** `features.py` is
imported by both, so training and serving compute features with identical code.

---

## Testing

```bash
uv run pytest -q
```

Covers RSI/SMA correctness, that cleaning removes the outlier and fills both gap blocks,
**no-leakage checks** (changing a future bar doesn't change earlier features; the label uses
only the next bar), train/serve feature parity, the 5-minute interval reject, the next-bar
time, and an API smoke test.

---

## What I'd add for production

This is a baseline, so the following are described rather than built — knowing where to stop
is part of the answer:

- **Drift & performance monitoring** — log every prediction; ground truth arrives one bar
  later (5 min), so join predictions to outcomes and track rolling accuracy vs. 0.50, plus
  feature drift (PSI/KS). Markets drift, so this is expected, not rare.
- **Triggered retraining** — walk-forward retrain on a schedule or on a drift alert; promote
  a new model only after it beats the current one in shadow mode.
- **Model registry & calibration** — version models with lineage (e.g. MLflow); calibrate
  the score into a real probability (`CalibratedClassifierCV`) before exposing it.
- **Auth & rate limiting at the gateway** — not in the prediction service (it shouldn't own
  logins or request counting). A `Dockerfile` is already included.
- **Other bar intervals** — the model expects 5-minute bars. To support more: resample finer
  data (e.g. 1-minute) up to 5-minute bars, or train one model per interval. One model can
  cover many intervals only with the time gap as an input and training data that includes
  them (a time-aware model) — which needs far more data than we have here.

---

## References

The cleaning method (reject a price more than a few MAD from a local median) and the volume
check are standard practice, not invented here:

- **Brownlees & Gallo (2006).** "Financial econometric analysis at ultra-high frequency:
  Data handling concerns." *Comput. Stat. & Data Analysis* 51(4). — The canonical bad-tick
  filter: compare each price to a local median, drop it if more than *k*·MAD away.
- **Barndorff-Nielsen, Hansen, Lunde & Shephard (2009).** "Realized kernels in practice:
  Trades and quotes." *The Econometrics Journal* 12(3). — A step-by-step tick-cleaning rulebook.
- **Leys et al. (2013).** "Detecting outliers: Do not use standard deviation around the mean,
  use absolute deviation around the median." *J. Exp. Soc. Psychology* 49(4). — Why MAD beats
  standard deviation for spotting outliers.
- **Karpoff (1987).** "The relation between price changes and trading volume: A survey."
  *J. Financial and Quantitative Analysis* 22(1). — Big real moves come with big volume.
- **Dacorogna et al. (2001).** *An Introduction to High-Frequency Finance.* Academic Press.
  — FX-specific data cleaning (the Olsen group).
