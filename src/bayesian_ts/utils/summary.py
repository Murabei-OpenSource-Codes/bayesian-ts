"""Summary functions for model results."""
import numpy as np
import pandas as pd
from scipy import stats


def summary(dlm_model):
    """Generate a concise summary for a Bayesian Dynamic Linear Model.

    Produces a string with posterior parameter estimates at the last
    observed time and the predictive log-likelihood, based on the
    model’s stored results.

    Args:
        dlm_model: Fitted DLM object exposing:
            - mod.t (int): Current time index.
            - start_predictions_at (int): Offset for prediction start.
            - get_params() -> pd.DataFrame: Table with parameter summaries
                including 't' (int) and optionally 'time' (datetime-like).
            - Other internals required by `get_predictive_log_likelihood`.

    Returns:
        tuple[str, float]:
            - summary: Textual summary with parameter table and predictive
                log-likelihood.
            - llk: Predictive log-likelihood as float.

    Raises:
        AttributeError: If required attributes or methods are missing.
        KeyError: If expected columns are not present in the parameters table.
    """
    # Resolve the effective observation index used to fetch the
    # latest posterior slice.
    nobs = dlm_model.mod.t + dlm_model.start_predictions_at

    # Extract last-time posterior parameters
    print_filter_tab = (
        dlm_model.get_params
        .query("t == @nobs")
        .copy()
        .reset_index(drop=True)
    )

    # Human-readable time label (fallback to numeric
    # time when no datetime column)
    if "time" in print_filter_tab.columns and len(print_filter_tab) > 0:
        time = print_filter_tab.loc[0, "time"]
        try:
            time = pd.to_datetime(time).strftime("%Y-%m-%d")
        except Exception:
            time = "time {nobs}".format(nobs=str(nobs))
    else:
        time = "time {nobs}".format(nobs=str(nobs))

    # Keep a clean, readable set of columns
    filter_cols = ["parameter", "mean", "standard_deviation",
                   "ci_lower", "ci_upper"]
    missing_cols = [
        c for c in filter_cols if c not in print_filter_tab.columns]
    if missing_cols:
        raise KeyError(
            f"Missing expected columns in parameter table: {missing_cols}")
    print_filter_tab = print_filter_tab.loc[:, filter_cols]

    # Get log-likelihood
    llk = get_predictive_log_likelihood(dlm_model)

    # Print the summary
    summary = "Bayesian Dynamic Linear Model Results\n\n"
    summary += "Posterior parameters estimate at " + time + "\n\n"
    summary += str(print_filter_tab) + "\n\n"
    summary += f"Predictive log-likelihood {round(llk, 3)}\n"

    # Return both the results and the captured output
    return summary, llk


def get_predictive_log_likelihood(dlm_model) -> float:
    """Compute the predictive log-likelihood under a Student's t model.

    Uses per-time predictive parameters (mean, standard_deviation, df) to
    evaluate the joint log-likelihood of observed `y` assuming independent
    t-distributed predictions with given location and scale.

    Args:
        dlm_model: Fitted model exposing `get_predictive` (pd.DataFrame-like)
            with columns: 'y', 'mean', 'standard_deviation', 't' (df proxy).

    Returns:
        float: Sum of log densities, i.e., predictive log-likelihood.

    Raises:
        KeyError: If required columns are missing.
        ValueError: If scale contains non-positive entries.
    """
    predictive_df = dlm_model.get_predictive

    required = {"y", "mean", "standard_deviation", "t"}
    missing = required.difference(predictive_df.columns)
    if missing:
        raise KeyError(f"Missing columns in predictive table: {missing}")

    y = predictive_df['y'].to_numpy()
    f = predictive_df['mean'].to_numpy()
    q = predictive_df['standard_deviation'].to_numpy()
    t = predictive_df['t'].to_numpy()

    if np.any(q <= 0):
        raise ValueError("All predictive standard deviations must "
                         "be positive.")

    llk = np.sum(np.log(stats.t.pdf(x=y, df=t + 1, loc=f, scale=q)))

    return float(llk)
