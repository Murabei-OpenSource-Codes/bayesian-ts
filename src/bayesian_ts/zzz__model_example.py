"""Dynamic Linear Model (DLM) Execution Example.

This script demonstrates how to use the DynamicLinearModel class to:
- Fit a dynamic linear model (DLM) using exogenous regressors
- Generate forecasts
- Update the model with new observations
- Perform backtesting
"""

import numpy as np
import pandas as pd
from bayesian_ts.model import DynamicLinearModel

# Create synthetic dataset ----------------------------------------------------
np.random.seed(123)
n = 24
time = pd.date_range(start="2020-01-01", periods=n, freq="MS")
x1 = np.linspace(0, 1, n) + 0.1 * np.random.randn(n)  # Exogenous regressor 1
x2 = np.linspace(1, 0, n) + 0.1 * np.random.randn(n)  # Exogenous regressor 2
y = 0.7 * x1 - 0.4 * x2 + 0.1 * np.random.randn(n)    # Dependent variable

data = pd.DataFrame({"time": time, "y": y, "x1": x1, "x2": x2}) \
    .set_index("time")
y = data[['y']]
X = data[['x1', 'x2']]

# Initialize and fit model ----------------------------------------------------
# Initialize the Dynamic Linear Model with desired components
dlm_model = DynamicLinearModel(
    trend=False,               # Include a trend component in the model
    discount_polynomial=0.96,  # Discount factor for level/trend evolution
    discount_regression=0.90,  # Discount factor for regression coefficients
    discount_variance=0.96,    # Discount factor for observation variance
    smoothing=False,           # Apply smoothing to estimates
    monitoring=False,          # Enable monitoring diagnostics
    start_predictions_at=12    # Time step at which predictions start
)

# Fit the DLM to the data using X as regressors and y as the target
dlm_model.fit(X=X, y=y, cv_horizon=12)
dlm_model.get_predictive         # Predictive distribution
dlm_model.get_predictive_smooth  # Smoothed predictive distribution
dlm_model.get_params             # Estimated parameters
dlm_model.get_params_smooth      # Smoothed estimated parameters
dlm_model.get_cross_validate     # Cross-validation results
dlm_model.get_monitor            # Monitoring statistics
dlm_model.summary                # Posterior parameter summary at last time
dlm_model.llk                    # Predictive log-likelihood

# Generate future predictions -------------------------------------------------
X_new = np.array([[1.15, 0.05], [1.20, 0.04], [1.25, 0.03]])
dlm_model.predict(X=X_new)

# Update with one new observation ---------------------------------------------
y_new = 0.72
X_new = np.array([[1.18, 0.06]])
dlm_model.update(y=y_new, X=X_new)
