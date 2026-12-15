"""Automatic monitoring update."""
import numpy as np
from scipy import stats


def monitor_update(
    mod,
    et: float,
    h: float,
    dict_monitor: dict,
    tau: float = 0.135,
    add_t: int = 0
) -> dict:
    """Update Bayesian monitoring state for structural changes and outliers.

    Computes per-step Bayes factors under Student's t with/without shift,
    updates cumulative Bayes factors and run-lengths, and records detections
    when thresholds are crossed.

    Args:
        mod: Model object exposing `t` (int current step) and `n`
            (degrees of freedom).
        et (float): Standardized residual at time `t`.
        h (float): Location shift used for upper/lower alternative t PDFs.
        dict_monitor (dict): Accumulator with lists for
            metrics (H_, L_, l_, flags).
        tau (float, optional): Decision threshold for change detection.
            Defaults to 0.135. [web:50]
        add_t (int, optional): Offset added to stored time `t`. Defaults to 0.

    Returns:
        dict: Updated monitoring dictionary (in-place) with appended metrics.
    """
    t = mod.t

    # Student's t PDFs for null and shifted alternatives.
    p0 = stats.t.pdf(et, df=mod.n)
    p1 = stats.t.pdf(et, loc=h, df=mod.n)
    p2 = stats.t.pdf(et, loc=-h, df=mod.n)
    Ht = [p0 / p1, p0 / p2]
    what_detected = "nothing"

    # Cumulative Bayes factor (Lt) and run length (lt)
    Lt = [1, 1]
    lt = [1, 1]

    # Propagate previous state if undefined this step
    if np.isnan(Ht[0]):
        Lt[0] = dict_monitor["L_upper"][t - 1]
        Lt[1] = dict_monitor["L_lower"][t - 1]

        lt[0] = dict_monitor["l_upper"][t - 1]
        lt[1] = dict_monitor["l_lower"][t - 1]
    else:
        if t > 0:
            Lt[0] = Ht[0] * np.min([1, dict_monitor["L_upper"][t - 1]])
            Lt[1] = Ht[1] * np.min([1, dict_monitor["L_lower"][t - 1]])

            # Increment run-length if in-change (L < 1).
            lt[0] = np.where(
                dict_monitor["L_upper"][t - 1] < 1,
                dict_monitor["l_upper"][t - 1] + 1, 1).tolist()

            lt[1] = np.where(
                dict_monitor["L_lower"][t - 1] < 1,
                dict_monitor["l_lower"][t - 1] + 1, 1).tolist()

    # Monitoring decision
    min_Ht = min(Ht)
    min_Lt = min(Lt)
    max_lt = max(lt)

    # Use built-in bool to avoid deprecated np.bool;
    # boolean logic is unchanged.
    structural_change_check = np.bool(
            (min_Ht >= tau) & ((min_Lt < tau) | (max_lt > 2)))
    potential_outlier_check = np.bool(
            (min_Lt < tau) & (max_lt == 1))

    # Reset monitor
    if structural_change_check:
        arg = np.argmin(Lt)
        side = "Upper" if arg == 0 else "Lower"
        what_detected = side + "_parametric_change"

        Lt[arg] = 1
        lt[arg] = 0

    if potential_outlier_check:
        arg = np.argmin(Lt)
        side = "Upper" if arg == 0 else "Lower"
        what_detected = side + "_outlier"

        Lt[arg] = 1
        lt[arg] = 0

    # Update monitor dict
    dict_monitor["t"].append(t + add_t)
    dict_monitor["H_upper"].append(Ht[0])
    dict_monitor["H_lower"].append(Ht[1])
    dict_monitor["L_upper"].append(Lt[0])
    dict_monitor["L_lower"].append(Lt[1])
    dict_monitor["l_upper"].append(lt[0])
    dict_monitor["l_lower"].append(lt[1])
    dict_monitor["what_detected"].append(what_detected)
    dict_monitor["structural_change"].append(structural_change_check)
    dict_monitor["potential_outlier"].append(potential_outlier_check)

    return dict_monitor


def intervention_update(
    mod,
    y: float,
    X: np.ndarray,  # noqa: N803
    structural_change: bool = False,
    potential_outlier: bool = False
):
    """Apply intervention steps for structural changes and potential outliers.

    For structural changes, temporarily increase state evolution variance via
    discounting to allow rapid adaptation; for potential outliers, treat the
    observation as missing and optionally inflate uncertainty post-update.

    Args:
        mod: Dynamic linear model object exposing
            `dlm.polynomial_model.discount`,
            `_build_W()`,
            `_update_superposition_block_moments()`,
            `R`, and `_update`.
        y (float): Observed value at time `t`.
        X (np.ndarray): Explanatory variables for regression block.
        structural_change (bool, optional): If True, apply pre-update discount
            intervention to increase adaptability. Defaults to False.
        potential_outlier (bool, optional): If True, skip observation update
            by passing missing and inflate uncertainty. Defaults to False.

    Returns:
        The updated model (mutated in-place).

    Raises:
        AttributeError: If required model attributes/methods are missing.
        TypeError: If `X` is not a NumPy array.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("`X` must be a NumPy ndarray.")

    # Structural change: inflate system variance
    # pre-update via temporary discount.
    if structural_change:
        mod.dlm.polynomial_model.discount *= .10
        mod.W = mod._build_W()
        mod.R = mod.R + mod.W
        mod._update_superposition_block_moments()
        mod.dlm.polynomial_model.discount *= 10  # restore

    # Potential outlier: treat as missing observation in DLM.
    if potential_outlier:
        y = None

    # Update
    mod._update(y=y, X={"regression": X})

    # Optional post-update uncertainty inflation
    # for outlier to dampen influence.
    if potential_outlier:
        mod.dlm.polynomial_model.discount *= .10
        mod.W = mod._build_W()
        mod.R = mod.R + mod.W
        mod._update_superposition_block_moments()
        mod.dlm.polynomial_model.discount *= 10  # restore

    return mod
