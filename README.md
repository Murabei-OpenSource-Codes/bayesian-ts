# bayesian-ts

Bayesian Dynamic Linear Models (DLM) for business time series: exogenous
regressors, sequential filtering, optional backward smoothing, Bayesian
monitoring for structural change and outliers, rolling cross-validation,
and online updates.

## Objective and motivation

**bayesian-ts** wraps a state-space DLM on top of
[`dynm`](https://pypi.org/project/dynm/) so you can forecast and adapt
models as new data arrives, with uncertainty quantification at every step.

### Why this exists

Classical regression assumes fixed coefficients; many operational series
need level, trend, and regressor effects that evolve over time. A DLM with
component discounting learns from recent observations while retaining a
Bayesian view of parameter uncertainty. Optional monitoring flags abrupt
changes and outliers so forecasts stay robust in production.

### How it is used

Data scientists and forecasting pipelines use `DynamicLinearModel` to:

- Fit on historical `y` and exogenous `X`, then emit one-step-ahead
  predictive distributions and posterior parameter paths.
- Forecast multiple steps ahead with `predict`.
- Apply a single new `(y, X)` pair with `update` without refitting from
  scratch.
- Backtest with built-in cross-validation or rolling `cross_validate`.

### Scope

This package owns the DLM workflow (standardization, prior construction,
filtering, smoothing, monitoring, and rescaling to the original units).
It does not provide ETL, feature stores, or deployment orchestration;
those live in upstream Pumpwood / Murabei services.

---

## Requirements

| Item | Detail |
|------|--------|
| Python | `3.12`–`3.15` (`requires-python` in `pyproject.toml`; CI tests |
|          | `3.12`) |
| Runtime deps | `pandas`, `numpy`, `statsmodels`, `scipy`, `tqdm`, `dynm` |
| Optional | `pip install bayesian-ts[parquet]` for `pyarrow` (not used by |
|          | the library runtime) |

On **Python 3.15** (especially Windows), use a recent pip so it can
select wheels for `scipy`, `statsmodels`, and `pandas`. **Windows
ARM64** may still need to build `pyarrow` from source if you install the
`parquet` extra.

---

## Installation

### From PyPI

Releases on `main` are built and published via GitHub Actions. Install
from [PyPI](https://pypi.org/project/bayesian-ts/):

```bash
python -m pip install --upgrade pip
pip install bayesian-ts
```

### Editable install (development)

```bash
git clone https://github.com/Murabei-OpenSource-Codes/bayesian-ts.git
cd bayesian-ts
python -m venv .venv
source .venv/bin/activate
pip install poetry
poetry install
pip install pytest
# or: pip install -e . && pip install pytest
```

### Local wheel build

The `build.bash` script substitutes the version from `VERSION` into
`pyproject_template.toml`, then runs `poetry build`:

```bash
bash build.bash
pip install dist/bayesian_ts-*.whl
```

---

## Quick start

```python
import numpy as np
import pandas as pd
from bayesian_ts.model import DynamicLinearModel

np.random.seed(123)
n = 24
time = pd.date_range(start="2020-01-01", periods=n, freq="MS")
x1 = np.linspace(0, 1, n) + 0.1 * np.random.randn(n)
x2 = np.linspace(1, 0, n) + 0.1 * np.random.randn(n)
y = 0.7 * x1 - 0.4 * x2 + 0.1 * np.random.randn(n)

data = (
    pd.DataFrame({"time": time, "y": y, "x1": x1, "x2": x2})
    .set_index("time")
)
y_df = data[["y"]]
X_df = data[["x1", "x2"]]

model = DynamicLinearModel(
    trend=False,
    monitoring=False,
    start_predictions_at=12,
)
model.fit(X=X_df, y=y_df)

print(model.get_predictive.head())
print(model.llk)
```

A longer runnable script lives at
`src/bayesian_ts/zzz__model_example.py`.

---

## Core API: `DynamicLinearModel`

Import (either form):

```python
from bayesian_ts import DynamicLinearModel
# or
from bayesian_ts.model import DynamicLinearModel
```

### Constructor parameters

| Parameter | Default | Role |
|-----------|---------|------|
| `trend` | `True` | Add polynomial trend state (level + trend). |
| `discount_polynomial` | `0.90` | Discount for level/trend states `(0, 1)`. |
| `discount_regression` | `0.96` | Discount for regression coefficients. |
| `discount_variance` | `0.96` | Discount for observation variance. |
| `smoothing` | `False` | Backward smoothing after filtering. |
| `monitoring` | `False` | Cumulative Bayes-factor monitoring. |
| `start_predictions_at` | `12` | Prior window length; filtering starts after
  this index. |

**Constraint:** `smoothing=True` and `monitoring=True` cannot be used
together (raises `ValueError`).

Lower discount factors down-weight older information faster (more adaptive
states); values must stay in `(0, 1)`.

---

## Input data conventions

`fit`, `predict`, `update`, and `cross_validate` accept NumPy arrays or
pandas objects. The helper `to_numpy` in `bayesian_ts.data.aux`:

- Converts `y` to a 1D array.
- Converts `X` to a 2D array aligned with `y`, or `None` when there are
  no regressors.
- When `y` is a pandas `Series` / `DataFrame` with a `DatetimeIndex`
  (or an explicit `time` index level), calendar time and frequency are
  stored for forecast timestamps.

**Recommended:** use a `DatetimeIndex` so `predict` and `update` attach
`time` columns to outputs.

```python
# pandas — preferred for business series
y = df[["sales"]]
X = df[["price", "promo_flag"]]

# numpy — no calendar metadata on forecasts unless you merge manually
y_arr = df["sales"].to_numpy()
X_arr = df[["price", "promo_flag"]].to_numpy()
```

The first `start_predictions_at` observations define the prior window for
standardizing `y` and `X`. Choose this large enough for stable scale
estimates, but leave enough observations for filtering.

---

## Fitting (`fit`)

```python
model = DynamicLinearModel(
    trend=True,
    discount_polynomial=0.90,
    discount_regression=0.96,
    discount_variance=0.96,
    smoothing=False,
    monitoring=False,
    start_predictions_at=12,
)
model.fit(y=y_df, X=X_df, cv_horizon=0)
```

After `fit`, these attributes are populated:

| Attribute | Description |
|-----------|-------------|
| `get_predictive` | In-sample one-step-ahead predictive distributions
  (original scale). |
| `get_params` | Posterior means, standard deviations, and 95% intervals
  per state/regressor over time. |
| `llk` | Predictive log-likelihood. |
| `summary` | Property that prints a text summary (calls `print`). |
| `standardization_params` | Location/scale used for `y` and `X`. |

### Cross-validation inside `fit`

Pass `cv_horizon > 0` to hold out the last `cv_horizon` steps at each
rolling origin while fitting. Results are exposed via `get_cross_validate`:

```python
model.fit(y=y_df, X=X_df, cv_horizon=12)
backtest = model.get_cross_validate  # None if cv_horizon == 0
```

---

## Out-of-sample forecasting (`predict`)

```python
X_future = np.array([
    [1.15, 0.05],
    [1.20, 0.04],
    [1.25, 0.03],
])
forecasts = model.predict(X=X_future)
# equivalent horizon: model.predict(X=X_future, K=3)
```

When the model includes regressors (`nregn > 0`), `X` is required and must
have one row per forecast step. Without regressors, you may pass `K` only:

```python
model_no_x = DynamicLinearModel(trend=True, start_predictions_at=12)
# ... fit with X=None ...
ahead = model_no_x.predict(K=6)
```

Returned columns (original scale) include:

`ref_t`, `t`, `h`, `mean`, `standard_deviation`, `ci_lower`, `ci_upper`,
and `time` when a frequency was inferred at fit time.

---

## Online update (`update`)

After `fit`, ingest one new observation without refitting the full
history:

```python
y_new = np.array([0.72])
X_new = np.array([[1.18, 0.06]])
step = model.update(y=y_new, X=X_new)
```

`y` must be exactly one observation. `X` must be a single row (or 1D
vector) when regressors are used. The method updates `get_predictive`,
`get_params`, `llk`, and returns the predictive row for that step.

---

## Rolling cross-validation (`cross_validate`)

Separate from `cv_horizon` on `fit`, `cross_validate` refits the filter
from scratch and walks a rolling origin with horizon `K`:

```python
model = DynamicLinearModel(
    trend=False,
    smoothing=False,  # required: smoothing must be False
    start_predictions_at=12,
)
bt = model.cross_validate(y=y_df, X=X_df, K=3)
```

Returns the full multi-horizon backtest table; one-step rows are also
cached in `get_predictive`.

---

## Backward smoothing

Enable `smoothing=True` (and `monitoring=False`) for smoothed state and
predictive estimates that use the full sample:

```python
smooth_model = DynamicLinearModel(
    trend=False,
    smoothing=True,
    monitoring=False,
    start_predictions_at=12,
)
smooth_model.fit(y=y_df, X=X_df, cv_horizon=0)

pred_smooth = smooth_model.get_predictive_smooth
params_smooth = smooth_model.get_params_smooth
```

`cross_validate` is **not** available when smoothing is enabled.

---

## Bayesian monitoring

With `monitoring=True`, each filter step accumulates Bayes factors to
detect structural change and potential outliers; interventions adjust
discounts or treat points as missing via `bayesian_ts.update.intervention`.

```python
mon_model = DynamicLinearModel(
    trend=False,
    smoothing=False,
    monitoring=True,
    start_predictions_at=12,
)
mon_model.fit(y=y_df, X=X_df, cv_horizon=0)

monitor_df = mon_model.get_monitor
```

Typical `get_monitor` columns include:

`t`, `H_lower`, `H_upper`, `L_lower`, `L_upper`, `l_lower`, `l_upper`,
`what_detected`, `structural_change`, `potential_outlier`, and merged
`time`.

---

## Understanding outputs

### Predictive DataFrame (`get_predictive`, `predict`, `update`)

| Column | Meaning |
|--------|---------|
| `ref_t` | Origin time index for the forecast. |
| `t` | Target time index being predicted. |
| `h` | Forecast horizon (1 = one step ahead). |
| `y` | Observed `y` when in-sample; absent or NaN out-of-sample. |
| `mean` | Predictive mean on the original scale. |
| `standard_deviation` | Predictive standard deviation. |
| `ci_lower`, `ci_upper` | Approximate 95% predictive interval. |
| `time` | Calendar timestamp when index was datetime-based. |

### Posterior parameters (`get_params`)

Long format: one row per `(parameter, t)` with `mean`, `standard_deviation`,
`ci_lower`, and `ci_upper`. Parameter names correspond to level, trend
(if enabled), regression coefficients, and variance states.

---

## End-to-end workflow example

The following mirrors `zzz__model_example.py`: fit, inspect, forecast,
update, and optional backtesting.

```python
import numpy as np
import pandas as pd
from bayesian_ts.model import DynamicLinearModel

np.random.seed(123)
n = 24
time = pd.date_range(start="2020-01-01", periods=n, freq="MS")
x1 = np.linspace(0, 1, n) + 0.1 * np.random.randn(n)
x2 = np.linspace(1, 0, n) + 0.1 * np.random.randn(n)
y = 0.7 * x1 - 0.4 * x2 + 0.1 * np.random.randn(n)

data = (
    pd.DataFrame({"time": time, "y": y, "x1": x1, "x2": x2})
    .set_index("time")
)
y_df = data[["y"]]
X_df = data[["x1", "x2"]]

dlm = DynamicLinearModel(
    trend=False,
    discount_polynomial=0.96,
    discount_regression=0.90,
    discount_variance=0.96,
    smoothing=False,
    monitoring=False,
    start_predictions_at=12,
)

dlm.fit(X=X_df, y=y_df, cv_horizon=12)

_ = dlm.get_predictive
_ = dlm.get_params
_ = dlm.get_cross_validate
_ = dlm.summary
_ = dlm.llk

X_future = np.array([[1.15, 0.05], [1.20, 0.04], [1.25, 0.03]])
dlm.predict(X=X_future)

dlm.update(y=np.array([0.72]), X=np.array([[1.18, 0.06]]))
```

---

## Project layout

```text
src/bayesian_ts/
  model.py              # DynamicLinearModel
  data/aux.py           # Standardization, numpy/pandas conversion
  update/intervention.py
  utils/summary.py
  zzz__model_example.py # Reference script
src/tests/
  test_execution.py     # Regression tests on synthetic data
```

---

## Development

Install the package in editable mode first (see above). Tests require
`pytest`, which is not a runtime dependency.

```bash
# Lint (Ruff: PEP8, docstrings, isort, pandas-vet, bandit)
./check_local_linter.bash

# Tests (after: pip install pytest)
pytest src/tests
```

Ruff settings live in `pyproject.toml` (Google-style docstrings, line
length 79 for Python sources).

API reference (after installing the wheel or editable package). HTML docs
are generated locally; GitHub Pages deploy in CI is not enabled yet.

```bash
pip install pdoc
pdoc --docformat google bayesian_ts -o ./docs
```

---

## Authors

Áurea Fonseca, Eduardo Pinheiro, Izabel Nolau, and Lucas Ribeiro
Magalhaes (Murabei).

## Changelog

Release history: [changelog.md](changelog.md).

## Related reading

- West & Harrison — *Bayesian Forecasting and Dynamic Models* (DLM
  theory).
- Package dependency: [`dynm`](https://pypi.org/project/dynm/) Bayesian
  dynamic models.