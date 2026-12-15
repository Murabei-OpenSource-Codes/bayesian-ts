"""Execution tests for the DynamicLinearModel.

This module contains unit tests to ensure the DynamicLinearModel
produces consistent predictive results on synthetic data.
"""

import numpy as np
import pandas as pd
import unittest
import multiprocessing
from bayesian_ts.model import DynamicLinearModel

multiprocessing.set_start_method("spawn", force=True)


class ExecutionTest(unittest.TestCase):
    """Unit tests for the DynamicLinearModel class.

    This test suite covers the main functionalities of the DynamicLinearModel,
    including access to predictive distributions, smoothed predictions,
    posterior parameters, cross-validation results, and monitoring outputs.

    Methods:
        setUp: Prepares the test environment and initializes
            the model instance.
        test_get_predictive: Tests the `get_predictive` property.
        test_get_predictive_smooth: Tests the `get_predictive_smooth` property.
        test_get_params: Tests the `get_params` property.
        test_get_params_smooth: Tests the `get_params_smooth` property.
        test_predict: Tests the model's `predict` method.
        test_cross_validate: Tests cross-validation outputs.
        test_get_monitor: Tests monitoring outputs.
    """

    def setUp(self):
        """Set up a synthetic dataset and model test configurations.

        Prepares a small synthetic dataset with two regressors and a response
        variable, and stores them in ``self.y`` and ``self.X``. Also defines
        combinations of smoothing and monitoring flags to be used in tests.

        Attributes:
            y (pd.DataFrame): Response variable.
            X (pd.DataFrame): Exogenous regressors.
            combinations (list[tuple[bool, bool]]): List of
                (smoothing, monitoring) flag combinations for testing.
        """
        np.random.seed(123)
        n = 12
        time = pd.date_range(start="2020-01-01", periods=n, freq="MS")
        x1 = np.linspace(0, 1, n) + 0.1 * np.random.randn(n)
        x2 = np.linspace(1, 0, n) + 0.1 * np.random.randn(n)
        y = 0.7 * x1 - 0.4 * x2 + 0.1 * np.random.randn(n)

        data = pd.DataFrame({"time": time, "y": y, "x1": x1, "x2": x2}) \
            .set_index("time")
        y = data[['y']]
        X = data[['x1', 'x2']]

        self.y = y
        self.X = X

        self.combinations = [
            (True, False),   # smoothing=True, monitoring=False
            (False, False),  # smoothing=False, monitoring=False
            (False, True),   # smoothing=False, monitoring=True
        ]

    def test_get_predictive(self):
        """Test the in-sample predictive distributions.

        Fits the DynamicLinearModel on the synthetic dataset for each
        combination of smoothing and monitoring flags. Checks that the
        predictive DataFrame:

            - Contains all expected columns.
            - Has a forecast horizon 'h' equal to 1 everywhere.
            - Matches the last observed ``y`` values.
            - Returns correct lower confidence interval values.

        Uses ``subTest`` to iterate over multiple flag combinations.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X
        combinations = self.combinations

        for smoothing, monitoring in combinations:
            with self.subTest(smoothing=smoothing, monitoring=monitoring):
                dlm_model = DynamicLinearModel(
                    trend=False,
                    smoothing=smoothing,
                    monitoring=monitoring,
                    start_predictions_at=6)
                dlm_model.fit(X=X, y=y, cv_horizon=0)

                get_predictive = dlm_model.get_predictive
                start_predictions_at = dlm_model.start_predictions_at

                # check columns
                expected_columns = {
                    'ref_t', 't', 'h', 'y', 'mean', 'standard_deviation',
                    'ci_lower', 'ci_upper'}
                self.assertTrue(
                    expected_columns.issubset(get_predictive.columns),
                    msg=(f"Missing columns in get_predictive: "
                         f"{get_predictive.columns}"))

                # h should be 1 everywhere
                self.assertTrue((get_predictive['h'] == 1).all())

                # predictive y matches the last observed y
                np.testing.assert_allclose(
                    get_predictive['y'].values,
                    y[-start_predictions_at:]['y'].values,
                    rtol=1e-6,
                    atol=1e-6)

                # predictive CI lower bounds match expected
                ci_lower = np.array([
                    -0.87869702, -0.34442803, -0.32537907,
                    -0.15256209, 0.00333836, 0.21189573])
                np.testing.assert_allclose(
                    get_predictive['ci_lower'].values,
                    ci_lower,
                    rtol=1e-6,
                    atol=1e-6)

    def test_get_predictive_smooth(self):
        """Test the smoothed predictive distributions.

        Fits the DynamicLinearModel with smoothing enabled on the synthetic
        dataset. Checks that the smoothed predictive DataFrame:

            - Contains all expected columns.
            - Has a forecast horizon 'h' equal to 1 everywhere.
            - Matches the last observed ``y`` values.
            - Returns correct lower confidence interval values.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X

        dlm_model = DynamicLinearModel(
            trend=False,
            smoothing=True,
            monitoring=False,
            start_predictions_at=6)
        dlm_model.fit(X=X, y=y, cv_horizon=0)

        get_predictive = dlm_model.get_predictive_smooth
        start_predictions_at = dlm_model.start_predictions_at

        # check columns
        expected_columns = {
            'ref_t', 't', 'h', 'y', 'mean', 'standard_deviation',
            'ci_lower', 'ci_upper'}
        self.assertTrue(
            expected_columns.issubset(get_predictive.columns),
            msg=(f"Missing columns in get_predictive: "
                 f"{get_predictive.columns}"))

        # h should be 1 everywhere
        self.assertTrue((get_predictive['h'] == 1).all())

        # predictive y matches the last observed y
        np.testing.assert_allclose(
            get_predictive['y'].values,
            y[-start_predictions_at:]['y'].values,
            rtol=1e-6,
            atol=1e-6)

        # predictive CI lower bounds match expected
        ci_lower = np.array([
            -0.21879867, 0.04545853, 0.19622911,
            0.19541552, 0.40168396, 0.4302756])
        np.testing.assert_allclose(
            get_predictive['ci_lower'].values,
            ci_lower,
            rtol=1e-6,
            atol=1e-6)

    def test_get_params(self):
        """Test the posterior parameter distributions.

        Fits the DynamicLinearModel on the synthetic dataset for each
        combination of smoothing and monitoring flags. Checks that the
        posterior parameters DataFrame:

            - Contains all expected columns.
            - Has the correct number of observations per parameter.
            - Returns correct lower confidence interval values for parameters.

        Uses ``subTest`` to iterate over multiple flag combinations.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X
        combinations = self.combinations

        for smoothing, monitoring in combinations:
            with self.subTest(smoothing=smoothing, monitoring=monitoring):
                dlm_model = DynamicLinearModel(
                    trend=False,
                    smoothing=smoothing,
                    monitoring=monitoring,
                    start_predictions_at=6)
                dlm_model.fit(X=X, y=y, cv_horizon=0)

                get_params = dlm_model.get_params
                start_predictions_at = dlm_model.start_predictions_at
                nobs = dlm_model._nobs
                npred = nobs - start_predictions_at

                # check columns
                expected_columns = {
                    'parameter', 't', 'mean', 'standard_deviation',
                    'ci_lower', 'ci_upper'}
                self.assertTrue(
                    expected_columns.issubset(get_params.columns),
                    msg=f"Missing columns in get_params: {get_params.columns}")

                # number of parameters
                self.assertTrue(
                    (get_params.groupby('parameter').size() == npred).all())

                # paramters CI lower bounds match expected
                ci_lower = np.array([
                    -0.3005226, -0.400933, -0.05882848, -0.01719172,
                    -0.17953231, -0.06999796, -1.48339194, -1.0893478,
                    -1.00134647, -1.02561491, -1.25494021, -1.21210087,
                    -0.17699904, -0.33052898, -0.33646917, -0.28147459,
                    -0.03237609, -0.04249768])
                np.testing.assert_allclose(
                    get_params['ci_lower'].values,
                    ci_lower,
                    rtol=1e-6,
                    atol=1e-6)

    def test_get_params_smooth(self):
        """Test the smoothed posterior parameter distributions.

        Fits the DynamicLinearModel with smoothing enabled on the synthetic
        dataset. Checks that the smoothed posterior parameters DataFrame:

            - Contains all expected columns.
            - Has the correct number of observations per parameter.
            - Returns correct lower confidence interval values for parameters.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X

        dlm_model = DynamicLinearModel(
            trend=False,
            smoothing=True,
            monitoring=False,
            start_predictions_at=6)
        dlm_model.fit(X=X, y=y, cv_horizon=0)

        get_params = dlm_model.get_params_smooth
        start_predictions_at = dlm_model.start_predictions_at
        nobs = dlm_model._nobs
        npred = nobs - start_predictions_at

        # check columns
        expected_columns = {
            'parameter', 't', 'mean', 'standard_deviation',
            'ci_lower', 'ci_upper'}
        self.assertTrue(
            expected_columns.issubset(get_params.columns),
            msg=f"Missing columns in get_params: {get_params.columns}")

        # number of parameters
        self.assertTrue(
            (get_params.groupby('parameter').size() == npred).all())

        # paramters CI lower bounds match expected
        ci_lower = np.array([
            -0.05550254, -0.04876562, -0.0408198, -0.05101723,
            -0.06376339, -0.06999796, -1.16398783, -1.15077913,
            -1.16385332, -1.1825301, -1.20114209, -1.21210087,
            -0.06132991, -0.06883667, -0.05896623, -0.04586414,
            -0.03618333, -0.04249768])
        np.testing.assert_allclose(
            get_params['ci_lower'].values,
            ci_lower,
            rtol=1e-6,
            atol=1e-6)

    def test_predict(self):
        """Test out-of-sample predictive distributions.

        Fits the DynamicLinearModel on the synthetic dataset for each
        combination of smoothing and monitoring flags, then predicts for
        new exogenous inputs. Checks that the predictive DataFrame:

            - Contains all expected columns.
            - Returns correct lower confidence interval values for predictions.

        Uses ``subTest`` to iterate over multiple flag combinations.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X
        combinations = self.combinations
        X_new = np.array([[0, 0]])

        for smoothing, monitoring in combinations:
            with self.subTest(smoothing=smoothing, monitoring=monitoring):
                dlm_model = DynamicLinearModel(
                    trend=False,
                    smoothing=smoothing,
                    monitoring=monitoring,
                    start_predictions_at=6)
                dlm_model.fit(X=X, y=y, cv_horizon=0)

                predict = dlm_model.predict(X=X_new)

                # check columns
                expected_columns = {
                    'ref_t', 't', 'h', 'mean', 'standard_deviation',
                    'ci_lower', 'ci_upper'}
                self.assertTrue(
                    expected_columns.issubset(predict.columns),
                    msg=f"Missing columns in get_params: {predict.columns}")

                # paramters CI lower bounds match expected
                ci_lower = np.array([-0.52281195])
                np.testing.assert_allclose(
                    predict['ci_lower'].values,
                    ci_lower,
                    rtol=1e-6,
                    atol=1e-6)

    def test_cross_validate(self):
        """Test cross-validation predictive distributions.

        Fits the DynamicLinearModel on the synthetic dataset for each
        combination of smoothing and monitoring flags, using a forecast
        horizon for cross-validation. Checks that the cross-validation
        DataFrame:

            - Contains all expected columns.
            - Returns correct lower confidence interval values for predictions.

        Uses ``subTest`` to iterate over multiple flag combinations.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval values are compared against predefined
              expected results.
        """
        y = self.y
        X = self.X
        combinations = self.combinations

        for smoothing, monitoring in combinations:
            with self.subTest(smoothing=smoothing, monitoring=monitoring):
                dlm_model = DynamicLinearModel(
                    trend=False,
                    smoothing=smoothing,
                    monitoring=monitoring,
                    start_predictions_at=6)
                dlm_model.fit(X=X, y=y, cv_horizon=3)

                cross_validate = dlm_model.get_cross_validate

                # check columns
                expected_columns = {
                    'ref_t', 't', 'h', 'mean', 'standard_deviation',
                    'ci_lower', 'ci_upper'}
                self.assertTrue(
                    expected_columns.issubset(cross_validate.columns),
                    msg=f"Missing columns in get_params: "
                        f"{cross_validate.columns}")

                # paramters CI lower bounds match expected
                ci_lower = np.array(
                    [-0.87869702, -1.02015781, -1.13766517, -0.34442803,
                     -0.34132777, -0.35804387, -0.32537907, -0.33832681,
                     -0.3604367, -0.15256209, -0.13210296, -0.03753238,
                     0.00333836, 0.08920126, 0.21189573])
                np.testing.assert_allclose(
                    cross_validate['ci_lower'].values,
                    ci_lower,
                    rtol=1e-6,
                    atol=1e-6)

    def test_get_monitor(self):
        """Test monitoring outputs when monitoring is enabled.

        Fits the DynamicLinearModel with monitoring enabled on the synthetic
        dataset. Checks that the monitoring DataFrame:

            - Contains all expected columns related to cumulative Bayes
              factors, run-lengths, detection flags, and structural change
              indicators.
            - Returns correct lower bounds for cumulative Bayes factor H.

        Notes:
            - The synthetic dataset is prepared in ``setUp``.
            - Confidence interval and monitoring values are compared against
              predefined expected results.
        """
        y = self.y
        X = self.X

        dlm_model = DynamicLinearModel(
            trend=False,
            smoothing=False,
            monitoring=True,
            start_predictions_at=6)
        dlm_model.fit(X=X, y=y, cv_horizon=0)

        get_monitor = dlm_model.get_monitor

        # check columns
        expected_columns = {
            't', 'H_lower', 'H_upper', 'L_lower', 'L_upper',
            'l_upper', 'l_lower', 'what_detected', 'structural_change',
            'potential_outlier'}
        self.assertTrue(
            expected_columns.issubset(get_monitor.columns),
            msg=f"Missing columns in get_params: "
                f"{get_monitor.columns}")

        # paramters CI lower bounds match expected
        H_lower = np.array([
            17.12966464, 7.97541067, 45.15114491, 70.15912048,
            92.18957328, 109.91029948])
        np.testing.assert_allclose(
            get_monitor['H_lower'].values,
            H_lower,
            rtol=1e-6,
            atol=1e-6)


if __name__ == '__main__':
    unittest.main()
