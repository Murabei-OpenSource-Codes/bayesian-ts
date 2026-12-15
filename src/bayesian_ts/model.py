"""Analysis with Dynamic Linear Model."""

import numpy as np
import pandas as pd
from copy import deepcopy
from typing import Union
import statsmodels.api as sm
from bayesian_ts.utils.summary import summary
from bayesian_ts.data.aux import (
    custom_mean, custom_std, identify_dummies, to_numpy, to_time_df)
from dynm.dynamic_model import BayesianDynamicModel
from dynm.utils.format_result import _build_posterior_df
from bayesian_ts.update.intervention import (
    intervention_update,
    monitor_update)
import warnings

warnings.simplefilter("always", UserWarning)
# warnings.formatwarning = lambda msg, *args, **kwargs: f"Warning: {msg}\n"


class DynamicLinearModel():
    """Dynamic Linear Model for Bayesian time series analysiswith monitoring.

    This class implements a Bayesian Dynamic Linear Model with optional online
    monitoring for structural changes and outliers. It combines a polynomial
    trend block (level ± trend) and an optional regression block, supports
    component-wise discounting for adaptive learning, and provides methods for
    fitting, online updating, cross-validation, and out-of-sample forecasting.

    The workflow standardizes endogenous and exogenous variables using a prior
    window (pre-sample) to stabilize estimation, builds a prior state-space
    model with component-specific discount factors, and updates posterior
    moments and predictive distributions sequentially.

    Optional Bayesian monitoring uses a cumulative Bayes factor mechanism to
    flag parametric changes and potential outliers; the class applies targeted
    interventions such as temporary variance inflation (via discounting) or
    treating observations as missing to increase robustness.

    Args:
        trend (bool, optional): Enables a polynomial trend component in
            addition to the level. Internally sets the number of trend
            states to 1 + trend. Defaults to True.
        monitoring (bool, optional): Enables Bayesian monitoring for structural
            change and outlier detection using cumulative Bayes factors.
            Defaults to False.
        start_predictions_at (int, optional): Time index at which
            one-step-ahead predictions and monitoring begin
            (size of the prior window). Defaults to 30.

    Attributes:
        monitoring (bool): Whether Bayesian monitoring is enabled.
        start_predictions_at (int): Index where predictive filtering starts
            after the prior window.
        standardization_params (dict): Location and scale parameters used to
            standardize y and X; reused to back-transform parameters and
            predictions.
        nregn (int): Number of active regressors after data preparation.
        mod: Internal Bayesian state-space model with polynomial/regression
            blocks and discount factors, updated sequentially.
        get_params (pd.DataFrame): Posterior parameter summaries on
            the original data scale, including means, standard deviations,
            confidence intervals, and time indexing.
        get_predictive (pd.DataFrame): One-step-ahead or out-of-sample
            predictive distributions on the original scale, with means,
            variances, intervals, horizon h, and reference time.
        llk (float): Predictive log-likelihood of the fitted model.
        summary (property): Prints a human-readable textual summary of the
            latest posterior slice and predictive log-likelihood.
        get_monitor (property): Returns the monitoring DataFrame (if enabled),
            including cumulative Bayes factors, run-lengths, detections,
            and time.
    """
    def __init__(
            self,
            trend: bool = True,
            discount_polynomial: float = 0.90,
            discount_regression: float = 0.96,
            discount_variance: float = 0.96,
            smoothing: bool = False,
            monitoring: bool = False,
            start_predictions_at: int = 12):  # noqa: N803
        """Initialize the Dynamic Linear Model configuration.

        Sets flags for trend structure, monitoring, and the size of the
        prior window used before producing one-step-ahead predictions. Also
        prepares containers for standardization parameters and configures
        monitoring-related hyperparameters.

        Args:
            trend (bool, optional): Whether to include a polynomial trend
                state in addition to the level. Defaults to True.
            discount_polynomial (float, optional): Discount factor applied
                to level and trend states. Controls how quickly past
                information is down-weighted in favor of new observations.
                Must be in (0, 1). Defaults to 0.90.
            discount_regression (float, optional): Discount factor for
                regression coefficients. Determines adaptability of the
                regression states to new data. Must be in (0, 1).
                Defaults to 0.96.
            discount_variance (float, optional): Discount factor for the
                observation variance. Lower values allow the variance to
                adapt more rapidly to structural changes. Must be in (0, 1).
                Defaults to 0.96.
            smoothing (bool, optional): Whether to apply backward smoothing
                after filtering to refine state estimates. Defaults to False.
            monitoring (bool, optional): Whether to enable Bayesian
                monitoring for structural changes and outliers.
                Defaults to False.
            start_predictions_at (int, optional): Index at which predictive
                filtering begins (length of the prior window). Defaults to 12.

        Raises:
            ValueError: If both ``smoothing`` and ``monitoring`` are True.

        Side Effects:
            Initializes internal attributes:
                - ``_ntrend``
                - ``_discount_polynomial``
                - ``_discount_regression``
                - ``_discount_variance``
                - ``_smoothing``
                - ``monitoring``
                - ``start_predictions_at``
                - ``standardization_params``

            Calls the monitoring configuration routine to set thresholds.
        """
        if smoothing is True and monitoring is True:
            raise ValueError(
                "Smoothing and monitoring cannot be enabled at the same time. "
                "Set monitoring=False and smoothing=True to run the model "
                "with smoothing, or set monitoring=True and smoothing=False "
                "to run the model with monitoring.")

        # Internal trend dimensionality: level plus optional trend
        self._ntrend = 1 + trend
        self._discount_polynomial = discount_polynomial
        self._discount_regression = discount_regression
        self._discount_variance = discount_variance
        self._smoothing = smoothing
        self.monitoring = monitoring
        self.start_predictions_at = start_predictions_at
        self.standardization_params = {}

        # Configure monitoring hyperparameters
        self._cumulative_bayes_factor_monitor_config()

    def _set_dictionary(self):
        """Initialize internal containers for state and monitoring metrics.

        Prepares empty lists to accumulate filtered/predicted states and
        Bayesian monitoring statistics across time steps.
        """
        _dict_state_params = {"m": [], "C": [], "a": [], "R": []}
        _dict_monitor = {
            "t": [],
            "H_lower": [],
            "H_upper": [],
            "L_lower": [],
            "L_upper": [],
            "l_upper": [],
            "l_lower": [],
            "what_detected": [],
            "structural_change": [],
            "potential_outlier": []
        }

        # Bind prepared containers to instance
        self._dict_state_params = _dict_state_params
        self._dict_monitor = _dict_monitor

    def _endogenous_prior_based_transformation(
            self,
            y: np.ndarray) -> np.ndarray:
        """Standardize endogenous series using a prior (pre-sample) window.

        Uses the first `start_predictions_at` observations to compute location
        and scale, then standardizes the full series. Stores the standardized
        prior slice for prior model setup and persists the location/scale for
        back-transform.

        Args:
            y (np.ndarray): Endogenous series as a 1D NumPy array.

        Returns:
            np.ndarray: Standardized series z with shape equal to y.

        Raises:
            ValueError: If y is not 1-dimensional.
        """
        if y.ndim != 1:
            raise ValueError("`y` must be a 1D array.")

        start_predictions_at = self.start_predictions_at
        prior_y = y[:start_predictions_at]

        m0_y = custom_mean(prior_y)
        s0_y = custom_std(prior_y)

        # Standardized full series and prior slice
        z = (y - m0_y) / s0_y
        _prior_z = (prior_y - m0_y) / s0_y

        # Persist artifacts for model building and back-transform
        self._prior_z = _prior_z
        self.standardization_params["y"] = {"location": m0_y, "scale": s0_y}

        return z

    def _exogenous_prior_based_transformation(
            self,
            X: np.ndarray | None) -> np.ndarray:  # noqa: N803
        """Standardize exogenous regressors using a prior (pre-sample) window.

        Uses the first `start_predictions_at` rows to compute location and
        scale per column, then standardizes all rows. Dummy columns (0/1)
        are detected and left uncentered/unscaled by enforcing location=0 and
        scale=1. When `X` is None, creates a single None-filled column for
        shape consistency and sets `nregn=0`. Stores standardized prior slice
        and parameters for later back-transform.

        Args:
            X (np.ndarray | None): 2D array of shape (n_obs, n_features),
                or None.

        Returns:
            np.ndarray: Standardized design matrix S with shape
                (n_obs, max(n_features, 1)).

        Raises:
            ValueError: If X is provided but not 2D.
        """
        _nobs = self._nobs
        start_predictions_at = self.start_predictions_at

        if X is None:
            # Maintain a column placeholder to keep downstream
            # shapes predictable
            X = np.repeat(None, _nobs).reshape(-1, 1)
            prior_X = None
            nregn = 0
            m0_X = 0
            s0_X = 1
            S = X
            _prior_S = prior_X
        else:
            if X.ndim != 2:
                raise ValueError("`X` must be a 2D array when provided.")
            prior_X = X[:start_predictions_at, :]
            nregn = X.shape[1]

            # Detect dummy columns and skip centering/scaling on them
            is_dummy = identify_dummies(X)
            m0_X = custom_mean(prior_X)
            s0_X = custom_std(prior_X)
            m0_X[is_dummy] = 0.0
            s0_X[is_dummy] = 1.0

            # Standardize using prior window parameters
            S = (X - m0_X) / s0_X
            _prior_S = (prior_X - m0_X) / s0_X

        # Persist artifacts for model building and back-transform
        self._prior_S = _prior_S
        self.nregn = nregn
        self.standardization_params["X"] = {"location": m0_X, "scale": s0_X}

        return S

    def _cumulative_bayes_factor_monitor_config(self) -> None:
        """Configure monitoring hyperparameters for cumulative Bayes factor.

        Sets the internal shift parameter used by the monitoring routine
        based on whether monitoring is enabled.

        Side Effects:
            - Sets `self._h` to 4 when monitoring is enabled; 0 otherwise.
        """
        # Internal shift used by monitoring logic
        if self.monitoring:
            self._h = 4
        else:
            self._h = 0

    def _define_prior_model(self) -> None:
        """Build the prior state-space model from pre-sample OLS moments.

        Fits an OLS on the standardized pre-sample to initialize prior means
        (m0) and covariances (C0) for the polynomial (level/trend) and
        regression blocks. Constructs the model dictionary with
        component-specific discounts and instantiates the internal
        BayesianDynamicModel.

        Returns:
            None: Mutates `self.mod` with an initialized BayesianDynamicModel.

        Notes:
            - If regressors exist, an intercept is added to OLS; otherwise
                a column of ones is used.
            - Polynomial block uses the intercept(s) from OLS; regression
                block uses the remaining coefficients.
            - Prior covariances are inflated (×9) to express weaker prior
                certainty.
        """
        nregn = self.nregn
        ntrend = self._ntrend
        discount_polynomial = self._discount_polynomial
        discount_regression = self._discount_regression
        discount_variance = self._discount_variance

        y = self._prior_z
        X = self._prior_S

        # Remove missing from pre-sample target for OLS moments
        isnan_y = np.isnan(y)
        ols_y = y[~isnan_y]

        # Design matrix for OLS: add intercept if regressors exist, else ones
        if nregn > 0:
            ols_X = X[~isnan_y, :]
            ols_X = sm.add_constant(ols_X)
        else:
            ols_X = np.repeat(1, len(ols_y)).reshape(-1, 1)

        # OLS fit on pre-sample to obtain initial moments
        ols = sm.OLS(endog=ols_y, exog=ols_X).fit()
        m0 = ols.params
        C0 = ols.cov_params()

        model_dict = {}

        # Polynomial block: use intercept(s) from OLS, inflate prior covariance
        if ntrend == 1:
            poly_m0 = np.array([m0[0]])
            poly_C0 = np.array([[C0[0, 0]]]) * 9
            model_dict["polynomial"] = {
                "m0": poly_m0,
                "C0": poly_C0,
                "ntrend": ntrend,
                "discount": discount_polynomial,
            }
        elif ntrend == 2:
            poly_m0 = np.array([m0[0], 0])
            poly_C0 = np.array([[C0[0, 0], 0], [0, 1]]) * 9
            model_dict["polynomial"] = {
                "m0": poly_m0,
                "C0": poly_C0,
                "ntrend": ntrend,
                "discount": discount_polynomial,
            }

        # Regression block: remaining coefficients,
        # diagonal prior covariance (inflated)
        if nregn > 0:
            regn_m0 = m0[1:]
            regn_C0 = np.diag(C0[1:, 1:])
            regn_C0 = np.diag(regn_C0) * 9
            model_dict["regression"] = {
                "m0": regn_m0,
                "C0": regn_C0,
                "nregn": nregn,
                "discount": discount_regression,
            }

        # Instantiate internal Bayesian model with specified discount
        # for variance evolution
        self.mod = BayesianDynamicModel(
                model_dict=model_dict, delvar=discount_variance)

    def _get_original_scale_parameters(
            self, posterior_df: pd.DataFrame) -> pd.DataFrame:
        """Back-transform posterior parameters to original scale.

        Converts polynomial (level/trend) and regression parameters estimated
        in the standardized space back to the original data scale using stored
        location/scale from the prior window. Also computes standard deviations
        and 95% intervals, and attaches calendar time when available.

        Args:
            posterior_df (pd.DataFrame): Posterior summaries on standardized
                scale, with columns including 'mod' (polynomial/regression),
                'parameter', 't', 'mean', and 'variance'.

        Returns:
            pd.DataFrame: Transformed parameters with columns
                ['parameter', 't', 'mean', 'standard_deviation', 'ci_lower',
                 'ci_upper', 'time'].

        Raises:
            KeyError: If required standardization parameters are missing.
        """
        location_y = self.standardization_params.get("y").get("location")
        scale_y = self.standardization_params.get("y").get("scale")
        location_X = self.standardization_params.get("X").get("location")
        scale_X = self.standardization_params.get("X").get("scale")
        time_df = self._time_df

        poly_df = posterior_df[posterior_df["mod"] == "polynomial"].copy()
        reg_df = posterior_df[posterior_df["mod"] == "regression"].copy()

        nregn = self.nregn

        # Contribution of regressors to the polynomial intercept(s)
        if nregn == 0:
            poly_df["betati_muxi_sigmaxi"] = 0.0
            poly_df["betati_muxi_sigmaxi_1"] = 0.0
        elif nregn > 0:
            reg_df["reg_index"] = reg_df["parameter"].str.extract(
                r"beta_(\d+)").astype(int) - 1

            reg_df["betati_muxi_sigmaxi"] = (
                reg_df["mean"] * location_X[
                    reg_df["reg_index"]] / scale_X[reg_df["reg_index"]])

            sum_reg = (
                reg_df.groupby("t")["betati_muxi_sigmaxi"].sum().rename(
                    "betati_muxi_sigmaxi"))
            sum_reg_1 = sum_reg.copy().rename("betati_muxi_sigmaxi_1")
            sum_reg_1.index = sum_reg_1.index + 1

            prior_beta = self.mod.model_dict.get("regression").get("m0")
            sum_reg_prior = float(np.sum(prior_beta * location_X / scale_X))
            min_index = int(sum_reg.index.min())
            sum_reg_1.loc[min_index] = sum_reg_prior
            sum_reg_1 = sum_reg_1.sort_index()

            poly_df = (
                poly_df.merge(sum_reg, on="t", how="left")
                .merge(sum_reg_1, on="t", how="left")
            )

        # Level: transform intercept_1 to level on original scale
        is_intercept_1 = poly_df["parameter"] == "intercept_1"
        poly_df.loc[is_intercept_1, "mean"] = (
            location_y
            + (poly_df.loc[is_intercept_1, "mean"] - poly_df.loc[
                is_intercept_1, "betati_muxi_sigmaxi"]) * scale_y)
        poly_df.loc[is_intercept_1, "parameter"] = "level"

        # Trend: transform intercept_2 to trend on original scale
        is_intercept_2 = poly_df["parameter"] == "intercept_2"
        poly_df.loc[is_intercept_2, "mean"] = ((
            poly_df.loc[is_intercept_2, "mean"]
            + poly_df.loc[is_intercept_2, "betati_muxi_sigmaxi_1"]
            - poly_df.loc[is_intercept_2, "betati_muxi_sigmaxi"]) * scale_y
        )
        poly_df.loc[is_intercept_2, "parameter"] = "trend"

        poly_df["standard_deviation"] = (poly_df["variance"] ** 0.5) * scale_y

        # Regression coefficients back-transform
        if nregn > 0:
            reg_df["mean"] = reg_df["mean"] * scale_y / scale_X[
                reg_df["reg_index"]]
            reg_df["standard_deviation"] = (
                (reg_df["variance"] ** 0.5) * scale_y / scale_X[
                    reg_df["reg_index"]])

        posterior_df_transformed = pd.concat([
            poly_df, reg_df], ignore_index=True)

        posterior_df_transformed["ci_lower"] = (
            posterior_df_transformed["mean"] - 1.96 * posterior_df_transformed[
                "standard_deviation"])
        posterior_df_transformed["ci_upper"] = (
            posterior_df_transformed["mean"] + 1.96 * posterior_df_transformed[
                "standard_deviation"])

        final_columns = [
            "parameter", "t", "mean", "standard_deviation",
            "ci_lower", "ci_upper"]
        posterior_df_transformed = (
            posterior_df_transformed.loc[:, final_columns]
            .sort_values(by=["parameter", "t"])
            .reset_index(drop=True)
            .merge(time_df, on="t", how="left"))

        return posterior_df_transformed

    def _get_original_scale_predictions(
            self,
            predictive_df: pd.DataFrame,
            out: bool = False) -> pd.DataFrame:
        """Back-transform predictive distributions to the original data scale.

        Converts standardized predictive outputs (f, q, y) to the original
        scale using stored location/scale for y, computes 95% intervals, and
        incorporates the time mapping. It selects the appropriate
        time table. (in/out-of-sample).

        Args:
            predictive_df (pd.DataFrame): Predictive table on standardized
                scale with columns including 't', 'ref_t', 'h', 'f'
                (mean in z-space), 'q' (variance in z-space), and 'y'
                (observed in z-space).
            out (bool, optional): If True, uses out-of-sample time mapping;
                otherwise, uses in-sample mapping. Defaults to False.

        Returns:
            pd.DataFrame: Predictive distributions on the original scale
                with columns ['t', 'ref_t', 'h', 'y', 'mean',
                'standard_deviation', 'ci_lower', 'ci_upper', 'time'].
        """
        location_y = self.standardization_params.get("y").get("location")
        scale_y = self.standardization_params.get("y").get("scale")
        if out:
            time_df = self._time_new_df
        else:
            time_df = self._time_df

        predictive_df_transformed = predictive_df.copy()
        predictive_df_transformed["y"] = predictive_df_transformed[
            "y"] * scale_y + location_y
        predictive_df_transformed["mean"] = predictive_df_transformed[
            "f"] * scale_y + location_y
        predictive_df_transformed["standard_deviation"] = (
            predictive_df_transformed["q"] ** 0.5) * scale_y

        predictive_df_transformed["ci_lower"] = predictive_df_transformed[
            "mean"] - 1.96 * predictive_df_transformed["standard_deviation"]
        predictive_df_transformed["ci_upper"] = predictive_df_transformed[
            "mean"] + 1.96 * predictive_df_transformed["standard_deviation"]

        final_columns = [
            "ref_t",
            "t",
            "h",
            "y",
            "mean",
            "standard_deviation",
            "ci_lower",
            "ci_upper",
        ]
        predictive_df_transformed = (
            predictive_df_transformed.loc[:, final_columns]
            .sort_values(by=["ref_t", "h"])
            .reset_index(drop=True)
            .merge(time_df, on="t", how="left")
        )

        return predictive_df_transformed

    def _fit_smoothed(
        self,
        y: Union[np.ndarray, pd.Series, pd.DataFrame],
        X: Union[np.ndarray, pd.DataFrame, None] = None  # noqa: N803
    ):
        """Fit the model with smoothing enabled on the full dataset.

        Runs the filter and smoother on the provided series and regressors,
        rescales predictive and posterior distributions back to the original
        data space, and stores both filtered and smoothed outputs internally.

        Args:
            y (np.ndarray | pd.Series | pd.DataFrame): Endogenous series to be
                smoothed.
            X (np.ndarray | pd.DataFrame | None, optional): Exogenous matrix
                aligned with ``y``, or None. Defaults to None.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]:
                - predictive_df: One-step-ahead predictive distributions
                  (filtered, rescaled).
                - posterior_df: Posterior parameter distributions
                  (filtered, rescaled).
        """
        self._define_prior_model()
        mod = self.mod

        mod.fit(y=y, X={"regression": X}, smooth=True)

        predictive_df = (
            mod.dict_filter.get('predictive')
            .sort_values(by='t')
            .assign(
                h=1,
                t=lambda x: x.t + self.start_predictions_at,
                ref_t=lambda x: x.t - 1,
                y=y
            )
        )
        rescaled_predictive_df = self._get_original_scale_predictions(
                predictive_df)

        posterior_df = (
            mod.dict_filter.get('posterior')
            .assign(t=lambda x: x.t + self.start_predictions_at)
            .query("parameter != 'V'")
        )
        rescaled_posterior_df = self._get_original_scale_parameters(
            posterior_df)

        predictive_smooth_df = (
            mod.dict_smooth.get('predictive')
            .sort_values(by='t')
            .assign(
                h=1,
                t=lambda x: x.t + self.start_predictions_at,
                ref_t=lambda x: x.t - 1,
                y=y
            )
        )
        rescaled_predictive_smooth_df = self._get_original_scale_predictions(
                predictive_smooth_df)
        self._pred_smooth = rescaled_predictive_smooth_df

        posterior_smooth_df = (
            mod.dict_smooth.get('posterior')
            .assign(t=lambda x: x.t + self.start_predictions_at)
            .query("parameter != 'V'")
        )
        rescaled_posterior_smooth_df = self._get_original_scale_parameters(
                posterior_smooth_df)
        self._params_smooth = rescaled_posterior_smooth_df

        self.mod = mod

        return (rescaled_predictive_df, rescaled_posterior_df)

    def _update_internal(
            self,
            y: np.ndarray,
            X: np.ndarray) -> pd.DataFrame:  # noqa: N803
        """Perform one-step update with a new observation and regressors.

        Runs a 1-step-ahead prediction, computes the standardized residual,
        updates Bayesian monitoring (cumulative Bayes factors and
        run-lengths), applies structural-change/outlier interventions if
        flagged, and stores the updated state moments. Returns the
        predictive distribution for this step.

        Args:
            y (np.ndarray): Standardized observation at current
                time (scalar array).
            X (np.ndarray): Standardized regressors at current time (1D array).

        Returns:
            pd.DataFrame: One-step predictive distribution with columns:
                ['t', 'f', 'q', 'ci_lower', 'ci_upper'].

        Raises:
            ValueError: If shapes are incompatible with the model’s
                regressor count.
        """
        nregn = self.nregn
        mod = self.mod
        start_predictions_at = self.start_predictions_at

        _h = self._h
        _dict_monitor = deepcopy(self._dict_monitor)
        _dict_state_params = deepcopy(self._dict_state_params)

        # Predict 1 step ahead using current regressors
        # (ensure shape consistency)
        X_row = X.reshape(1, max(nregn, 1))
        forecast_mean_var = mod.predict(
            k=1, X={"regression": X_row}).get("predictive")

        # Standardized one-step error
        ft = forecast_mean_var.f.to_numpy()[0]
        qt = forecast_mean_var.q.to_numpy()[0]
        et = (y - ft) / np.sqrt(qt)

        # Update monitoring state (Bayes factors, run-lengths, flags)
        _dict_monitor = monitor_update(
            mod=mod, et=et, h=_h, dict_monitor=_dict_monitor,
            add_t=start_predictions_at + 1)

        structural_change = _dict_monitor["structural_change"][mod.t]
        potential_outlier = _dict_monitor["potential_outlier"][mod.t]

        # Apply interventions if needed and update the model with current obs
        mod = intervention_update(
            mod=mod,
            y=y,
            X=X,
            structural_change=structural_change,
            potential_outlier=potential_outlier,
        )

        # Persist updated state moments
        _dict_state_params["a"].append(mod.a)
        _dict_state_params["R"].append(mod.R)
        _dict_state_params["m"].append(mod.m)
        _dict_state_params["C"].append(mod.C)

        self.mod = mod
        self._dict_monitor = _dict_monitor
        self._dict_state_params = _dict_state_params

        return forecast_mean_var

    def update(
        self,
        y: Union[np.ndarray, pd.Series, pd.DataFrame],
        X: Union[np.ndarray, pd.DataFrame, None] = None  # noqa: N803
    ) -> pd.DataFrame:
        """Update the model with a single new observation and regressors.

        Converts inputs to NumPy, standardizes using stored parameters,
        performs a one-step update (monitoring + intervention), and appends
        rescaled predictive and posterior outputs to the running caches.

        Args:
            y (np.ndarray | pd.Series | pd.DataFrame): New observation;
                must represent a single time step (length 1).
            X (np.ndarray | pd.DataFrame | None, optional): Regressors for
                the new observation; shape must be compatible or None.

        Returns:
            pd.DataFrame: Rescaled one-step-ahead predictive distribution
                for this update, with columns ['t','ref_t','h','y','mean',
                'standard_deviation','ci_lower','ci_upper','time'].

        Raises:
            ValueError: If y does not contain exactly one observation or if
                X has incompatible shape.
            TypeError: If types of y/X are unsupported by the conversion
                routine.
        """
        y, X, _, _ = to_numpy(y, X)
        start_predictions_at = self.start_predictions_at

        # Validate single-step input
        if y.ndim != 1 or y.shape[0] != 1:
            raise ValueError(
                "`y` must contain exactly one observation (length 1).")
        if X is not None and X.ndim not in (1, 2):
            raise ValueError("`X` must be 1D or 2D when provided.")

        # Standardize inputs using stored parameters
        location_y = self.standardization_params.get("y").get("location")
        scale_y = self.standardization_params.get("y").get("scale")
        z = (y - location_y) / scale_y

        if X is not None:
            location_X = self.standardization_params.get("X").get("location")
            scale_X = self.standardization_params.get("X").get("scale")
            S = (X - location_X) / scale_X
            if S.ndim == 2 and S.shape[0] != 1:
                raise ValueError(
                    "`X` must correspond to a single time step (n_rows == 1).")
            if S.ndim == 2:
                S = S[0]
        else:
            S = None

        # Extend in-sample time mapping by one step if available
        _time_df = deepcopy(self._time_df)
        _freq = self._freq
        if _time_df.shape[0] > 0:
            last_time = _time_df["time"].max()
            new_time = last_time + pd.tseries.frequencies.to_offset(_freq)
            new_time_df = pd.DataFrame({
                "t": _time_df["t"].max() + 1, "time": [new_time]})
            _time_df = pd.concat([_time_df, new_time_df])
            self._time_df = _time_df

        if self._smoothing is True:

            z_cut = deepcopy(self._z_cut)
            z_cut = np.append(z_cut, z[0])
            S_cut = deepcopy(self._S_cut)
            if S is not None:
                S_cut = np.append(S_cut, [S], axis=0)
            self._z_cut = z_cut
            self._S_cut = S_cut

            rescaled_predictive_df_complete, rescaled_posterior_df = (
                self._fit_smoothed(z_cut, S_cut))

            rescaled_predictive_df = rescaled_predictive_df_complete \
                .loc[rescaled_predictive_df_complete["t"] ==
                     rescaled_predictive_df_complete["t"].max()]

        elif self._smoothing is False:

            # Core one-step update in standardized space
            forecast_mean_var = self._update_internal(z[0], S)
            mod = self.mod

            # Assemble predictive outputs in standardized space
            predictive_df = forecast_mean_var.assign(
                h=lambda x: x.t,
                t=lambda x: x.t + mod.t + start_predictions_at - 1,
                ref_t=mod.t + start_predictions_at - 1,
                y=z
            )

            # Back-transform predictive and update cache
            rescaled_predictive_df = self._get_original_scale_predictions(
                predictive_df)
            rescaled_predictive_df_old = deepcopy(self.get_predictive)
            rescaled_predictive_df_complete = (
                pd.concat([rescaled_predictive_df_old,
                           rescaled_predictive_df]).reset_index(drop=True)
            )

            # Build posterior slice in standardized space and back-transform
            _dict_state_params = deepcopy(self._dict_state_params)
            posterior_df = _build_posterior_df(
                mod=mod,
                dict_posterior=_dict_state_params,
                entry_m="m",
                entry_v="C",
                t=mod.t,
                level=0.05
            ).assign(t=lambda x: x.t + start_predictions_at)
            rescaled_posterior_df = self._get_original_scale_parameters(
                posterior_df)

        # Update public accessors and summary
        self.get_params = rescaled_posterior_df
        self.get_predictive = rescaled_predictive_df_complete
        self._summary, self.llk = summary(self)

        return rescaled_predictive_df

    def fit(
        self,
        y: Union[np.ndarray, pd.Series, pd.DataFrame],
        X: Union[np.ndarray, pd.DataFrame, None] = None,  # noqa: N803
        cv_horizon: int = 0,
    ) -> dict:
        """Fit the model on the full dataset and compute in-sample outputs.

        Converts inputs, standardizes using a prior window, builds the prior
        DLM via OLS moments, runs the sequential filter (and smoother if
        enabled) to produce one-step-ahead predictive distributions and
        posterior moments, then back-transforms all outputs.

        Args:
            y (np.ndarray | pd.Series | pd.DataFrame): Full endogenous series
                (1D).
            X (np.ndarray | pd.DataFrame | None, optional): Full exogenous
                matrix (2D) aligned with ``y``, or None. Defaults to None.
            cv_horizon (int, optional): Forecast horizon used for
                cross-validation. If greater than 0, the last ``cv_horizon``
                observations are held out for recursive predictive evaluation.
                Defaults to 0 (no cross-validation).

        Returns:
            dict: Dictionary containing:
                - ``predictive`` (pd.DataFrame): Rescaled in-sample
                  one-step-ahead predictive distributions.
                - ``posterior`` (pd.DataFrame): Rescaled posterior means
                  and standard deviations by parameter and time.
                - ``monitor`` (pd.DataFrame | None): Monitoring statistics
                  if enabled; otherwise ``None``.

        Raises:
            ValueError: If input shapes are inconsistent.
            TypeError: If inputs cannot be converted by the conversion routine.

        Side Effects:
            - Updates internal attributes:
                - ``_time_df``, ``_freq``, ``_cv_horizon``, ``_nobs``
                - ``_backtest_df`` (if cross-validation is used)
                - ``get_params`` and ``get_predictive`` with fitted results
                - ``_summary`` and ``llk`` with model diagnostics
        """
        y, X, _time_df, freq = to_numpy(y, X)
        self._time_df = _time_df
        self._freq = freq
        self._cv_horizon = cv_horizon

        _nobs = len(y)
        start_predictions_at = self.start_predictions_at

        self._nobs = _nobs
        self._set_dictionary()

        # Standardize using prior window and build prior model
        z = self._endogenous_prior_based_transformation(y)
        S = self._exogenous_prior_based_transformation(X)
        self._define_prior_model()

        if self._smoothing is True:

            if cv_horizon > 0:
                mod = self.mod
                lst_backtest = []
                for t in range(start_predictions_at, _nobs):
                    extra_steps = np.max([t + cv_horizon - _nobs, 0])
                    kt = int(cv_horizon - extra_steps)
                    tk = t + kt

                    zk = z[t:tk]
                    Sk = S[t:tk, :]

                    insample_predictive_horizon_df = (
                        mod.predict(k=kt, X={"regression": Sk})
                        .get("predictive")
                        .assign(
                            h=lambda x: x.t,
                            t=lambda x: x.t + t,
                            ref_t=t,
                            y=zk
                        )
                    )

                    zt = z[t]
                    St = S[t, :]
                    self._update_internal(zt, St)

                    lst_backtest.append(insample_predictive_horizon_df)

            # Estimating the model with smoothing
            mod = self.mod
            z_cut = z[start_predictions_at:]
            if S is not None:
                S_cut = S[start_predictions_at:, :]
            else:
                S_cut = None
            self._z_cut = z_cut
            self._S_cut = S_cut

            rescaled_predictive_df, rescaled_posterior_df = (
                self._fit_smoothed(z_cut, S_cut))

        elif self._smoothing is False:

            # Run the filtering loop (in standardized space)
            lst_forecast = []
            lst_backtest = []
            for t in range(start_predictions_at, _nobs):
                if cv_horizon > 0:
                    mod = self.mod
                    extra_steps = np.max([t + cv_horizon - _nobs, 0])
                    kt = int(cv_horizon - extra_steps)
                    tk = t + kt

                    zk = z[t:tk]
                    Sk = S[t:tk, :]

                    insample_predictive_horizon_df = (
                        mod.predict(k=kt, X={"regression": Sk})
                        .get("predictive")
                        .assign(
                            h=lambda x: x.t,
                            t=lambda x: x.t + t,
                            ref_t=t,
                            y=zk
                        )
                    )
                    lst_backtest.append(insample_predictive_horizon_df)

                zt = z[t]
                St = S[t, :]
                forecast_mean_var = self._update_internal(zt, St)
                insample_predictive_one_df = forecast_mean_var.assign(
                    h=lambda x: x.t,
                    t=lambda x: x.t + t,
                    ref_t=t,
                    y=zt
                )
                lst_forecast.append(insample_predictive_one_df)
            predictive_df = pd.concat(lst_forecast)
            rescaled_predictive_df = self._get_original_scale_predictions(
                predictive_df)

            # Build posterior
            mod = self.mod
            _dict_state_params = deepcopy(self._dict_state_params)
            posterior_df = _build_posterior_df(
                mod=mod,
                dict_posterior=_dict_state_params,
                entry_m="m",
                entry_v="C",
                t=_nobs - start_predictions_at,
                level=0.05
            ).assign(t=lambda x: x.t + start_predictions_at)
            rescaled_posterior_df = self._get_original_scale_parameters(
                posterior_df)

        if cv_horizon > 0:
            backtest_df = pd.concat(lst_backtest)
            rescaled_backtest_df = self._get_original_scale_predictions(
                backtest_df)
            self._backtest_df = rescaled_backtest_df

        # Update public accessors and summary
        self.get_params = rescaled_posterior_df
        self.get_predictive = rescaled_predictive_df
        self._summary, self.llk = summary(self)

    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame, None] = None,  # noqa: N803
        K: Union[int, None] = None  # noqa: N803
    ) -> pd.DataFrame:
        """Generate out-of-sample forecasts using the fitted model.

        Builds a future time index, standardizes exogenous inputs if provided,
        generates k-step-ahead predictive distributions in standardized space,
        and back-transforms results to the original scale.

        Args:
            X (np.ndarray | pd.DataFrame | None, optional): Exogenous
                regressors for the forecast horizon. If the model has
                no regressors (nregn == 0), X is ignored.
                Otherwise, X is required and must have K rows.
            K (int | None, optional): Forecast horizon. If None and X
                is provided, uses len(X). If None and X is None,
                raises an error.

        Returns:
            pd.DataFrame: Rescaled forecast table with columns
                ['t','ref_t','h','y','mean','standard_deviation',
                 'ci_lower','ci_upper','time'],
                where 'y' is NaN for out-of-sample forecasts.

        Raises:
            ValueError: If K is missing when X is None, or if X shape
                is incompatible.
        """
        if self.nregn == 0:
            if X is not None:
                warnings.warn(
                    "Input X was provided, but the model has no "
                    "regressors. X will be ignored.",
                    UserWarning)
        else:
            if X is None:
                raise ValueError(
                    "X is required when the model has regressors.")
            # shape check deferred until conversion

        if K is None:
            if X is not None:
                K = len(X)
            else:
                raise ValueError("K must be provided if X is None.")

        # Convert inputs for consistency
        _, X, _, _ = to_numpy(np.zeros(K), X)
        mod = self.mod
        start_predictions_at = self.start_predictions_at

        # Extend time mapping for the forecast horizon
        _time_df = deepcopy(self._time_df)
        _freq = self._freq
        if _time_df.shape[0] > 0:
            last_time = _time_df["time"].max()
            time = pd.date_range(
                start=last_time + pd.tseries.frequencies.to_offset(_freq),
                periods=K,
                freq=_freq)  # future index
            new_time_df = to_time_df(
                time, start=mod.t + start_predictions_at + 1)
            _time_df = pd.concat([_time_df, new_time_df])
        self._time_new_df = _time_df

        # Standardize exogenous inputs (if any)
        if X is not None:
            location_X = self.standardization_params.get("X").get("location")
            scale_X = self.standardization_params.get("X").get("scale")
            S = (X - location_X) / scale_X
        else:
            S = None

        # k-step-ahead predictive distributions in standardized space
        outsample_predictive_df = (
            mod.predict(k=K, X={"regression": S})
            .get("predictive")
            .assign(
                h=lambda x: x.t,
                t=lambda x: x.t + mod.t + start_predictions_at,
                ref_t=mod.t + start_predictions_at,
                y=np.repeat(np.nan, K)
            )
        )

        # Back-transform to original scale and drop placeholder y
        rescaled_predictive_df = (
            self._get_original_scale_predictions(
                outsample_predictive_df, out=True)
            .drop(columns="y")
        )

        return rescaled_predictive_df

    def cross_validate(
        self,
        y: Union[np.ndarray, pd.Series, pd.DataFrame],
        X: Union[np.ndarray, pd.DataFrame, None] = None,  # noqa: N803
        K: int = 1  # noqa: N803
    ) -> pd.DataFrame:
        """Cross-validate via rolling-origin K-step-ahead forecasting.

        Converts full inputs, standardizes using a prior window, initializes
        the prior DLM via OLS moments, then iterates from the rolling forecast
        origin producing K-step-ahead predictions at each origin, updating the
        filter after each origin. Back-transforms predictions to the original
        scale and returns the full backtest table.

        Args:
            y (np.ndarray | pd.Series | pd.DataFrame): Full endogenous
                series (1D).
            X (np.ndarray | pd.DataFrame | None, optional): Full exogenous
                matrix (2D) or None.
            K (int): Forecast horizon used at each rolling origin.
                Defaults to 1.

        Returns:
            pd.DataFrame: Backtest table of rescaled K-step-ahead predictions
                with columns ['t','ref_t','h','y','mean','standard_deviation',
                'ci_lower','ci_upper','time']. Additionally, in-sample
                1-step-ahead predictions are cached in `get_predictive`.

        Raises:
            ValueError: If inputs are inconsistent with K-step generation.
        """
        if self._smoothing is True:
            raise ValueError(
                "Smoothing is not available for the cross_validate function. "
                "Set smoothing=False to run this function.")

        y, X, _time_df, freq = to_numpy(y, X)
        self._time_df = _time_df
        self._freq = freq

        _nobs = len(y)
        start_predictions_at = self.start_predictions_at

        self._nobs = _nobs
        self._set_dictionary()

        # Standardize and build prior model
        z = self._endogenous_prior_based_transformation(y)
        S = self._exogenous_prior_based_transformation(X)
        self._define_prior_model()

        mod = self.mod

        # Rolling-origin loop: predict K steps from each origin,
        # then update by 1
        lst_forecast = []
        for t in range(start_predictions_at, _nobs):
            extra_steps = np.max([t + K - _nobs, 0])
            kt = int(K - extra_steps)  # effective horizon within sample
            tk = t + kt

            zk = z[t:tk]
            Sk = S[t:tk, :]

            insample_predictive_df = (
                mod.predict(k=kt, X={"regression": Sk})
                .get("predictive")
                .assign(
                    h=lambda x: x.t,
                    t=lambda x: x.t + t,
                    ref_t=t,
                    y=zk
                )
            )

            # Advance the filter by one step using the actual observation at t
            zt = z[t]
            St = S[t, :]
            self._update_internal(zt, St)

            lst_forecast.append(insample_predictive_df)
        backtest_df = pd.concat(lst_forecast)

        # Back-transform full backtest
        rescaled_backtest_df = self._get_original_scale_predictions(
            backtest_df)

        # Cache 1-step-ahead slice as "predictive"
        rescaled_predictive_df = (
            rescaled_backtest_df.query("h == 1").reset_index(drop=True)
        )

        # Build posterior and back-transform
        mod = self.mod
        _dict_state_params = deepcopy(self._dict_state_params)
        posterior_df = _build_posterior_df(
            mod=mod,
            dict_posterior=_dict_state_params,
            entry_m="m",
            entry_v="C",
            t=_nobs - start_predictions_at,
            level=0.05
        ).assign(t=lambda x: x.t + start_predictions_at)
        rescaled_posterior_df = self._get_original_scale_parameters(
            posterior_df)

        # Update public accessors and summary
        self.get_params = rescaled_posterior_df
        self.get_predictive = rescaled_predictive_df
        self._summary, self.llk = summary(self)

        return rescaled_backtest_df

    @property
    def summary(self) -> str:
        """Print a human-readable summary of the current model state.

        Returns:
            str: The textual summary produced during the last update/fit.
        """
        print(self._summary)

    @property
    def get_monitor(self) -> pd.DataFrame | None:
        """Return the monitoring DataFrame when monitoring is enabled.

        Returns:
            pd.DataFrame | None: Monitoring metrics merged with the time
                mapping when monitoring is enabled; otherwise None.

        Notes:
            - The returned DataFrame includes cumulative Bayes factors
                (H_, L_), run-lengths (l_), detection flags, and the
                corresponding calendar time.
            - When monitoring is disabled, a warning is printed and
                None is returned.
        """
        if self._smoothing is True:
            warnings.warn(
                "The model with smoothing has no monitoring. "
                "Set smoothing=False and monitoring=True to enable it.",
                UserWarning)
            return None

        if self.monitoring is True:
            _dict_monitor = deepcopy(self._dict_monitor)
            time_df = self._time_df
            monitor_df = pd.DataFrame(_dict_monitor).merge(
                time_df, on="t", how="left")
            return monitor_df
        else:
            warnings.warn(
                "'get_monitor' not available. "
                "Enable monitoring by setting monitoring=True.",
                UserWarning)
            return None

    @property
    def get_predictive_smooth(self) -> pd.DataFrame | None:
        """Return the smoothed predictive distributions.

        Returns:
            pd.DataFrame | None: Smoothed one-step-ahead predictive
                distributions (rescaled). If smoothing is disabled,
                returns ``None``.

        Notes:
            - The returned DataFrame includes predictive means and
              variances aligned with the original time index.
            - When smoothing is disabled, a warning is issued and
              ``None`` is returned.
        """
        if self._smoothing is True:
            return self._pred_smooth
        else:
            warnings.warn(
                "'get_predictive_smooth' not available. "
                "Enable smoothing by setting smoothing=True.",
                UserWarning)
            return None

    @property
    def get_params_smooth(self) -> pd.DataFrame | None:
        """Return the smoothed posterior parameter distributions.

        Returns:
            pd.DataFrame | None: Smoothed posterior means and variances
                (rescaled). If smoothing is disabled, returns ``None``.

        Notes:
            - The returned DataFrame contains parameter trajectories
              aligned with the original time index.
            - When smoothing is disabled, a warning is issued and
              ``None`` is returned.
        """
        if self._smoothing is True:
            return self._params_smooth
        else:
            warnings.warn(
                "'get_params_smooth' not available. "
                "Enable smoothing by setting smoothing=True.",
                UserWarning)
            return None

    @property
    def get_cross_validate(self) -> pd.DataFrame | None:
        """Return the cross-validation results.

        Returns:
            pd.DataFrame | None: Backtest predictive distributions from
                recursive cross-validation. If cross-validation was not
                enabled (``cv_horizon=0``), returns ``None``.

        Notes:
            - The returned DataFrame contains predictive distributions
              evaluated on held-out horizons.
            - When cross-validation is disabled, a warning is issued and
              ``None`` is returned.
        """
        if self._cv_horizon > 0:
            return self._backtest_df
        else:
            warnings.warn(
                "'get_cross_validate' is not available. "
                "Set cv_horizon > 0 in fit function to enable this result.",
                UserWarning)
            return None
