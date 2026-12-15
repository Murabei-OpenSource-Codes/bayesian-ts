"""Bayesian time-series models (DLM) for forecasting and online learning.

This package exposes :class:`bayesian_ts.model.DynamicLinearModel` for
fitting, predicting, updating, and cross-validating Bayesian dynamic
linear models with optional exogenous regressors.

Example:
    >>> from bayesian_ts import DynamicLinearModel
    >>> model = DynamicLinearModel(trend=True, start_predictions_at=12)
"""

from bayesian_ts.model import DynamicLinearModel

__all__ = ["DynamicLinearModel"]