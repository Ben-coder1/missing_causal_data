"""Failed nuisance fits keep their exception and gain a note on what was being fitted."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import CVTMLEA, CVTMLEB, TMLEA, TMLEB  # noqa: E402


class FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError('cannot fit')

    def predict_proba(self, X):
        raise NotImplementedError


def simulate(n=600, seed=0):
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n, 2))
    exposure = rng.binomial(1, expit(0.3 * observed_confounders[:, 0])).astype(float)
    outcome = rng.binomial(1,
                           expit(-0.2 + 0.5 * exposure + 0.3 * missing_confounders[:, 0])).astype(float)
    missing_confounders[rng.random(n) < 0.2, 0] = np.nan
    missing_confounders[rng.random(n) < 0.2, 1] = np.nan
    exposure[rng.random(n) < 0.1] = np.nan
    return outcome, exposure, observed_confounders, missing_confounders


def notes(error):
    return '\n'.join(getattr(error, '__notes__', []))


class FitErrorNoteTests(unittest.TestCase):
    def test_error_type_and_message_are_kept(self):
        with self.assertRaisesRegex(ValueError, 'cannot fit') as caught:
            TMLEA(*simulate(), [0, 1], estimators={'exposure': FailingClassifier()})
        self.assertRegex(notes(caught.exception),
                         r'While fitting exposure_model on \d+ rows and 4 feature columns')
        self.assertIn('class counts {0.0: ', notes(caught.exception))

    def test_each_probability_model_is_named(self):
        for key, name, method in [('exposure_observed', 'exposure_observed_model', TMLEA),
                                  ('confounder_observed', 'confounder_observed_model', TMLEA),
                                  ('confounder_observed', 'confounder_observed_model stage 1',
                                   TMLEB)]:
            with self.subTest(method=method.__name__, key=key):
                with self.assertRaises(ValueError) as caught:
                    method(*simulate(), [0, 1], estimators={key: FailingClassifier()})
                self.assertIn(f'While fitting {name} on', notes(caught.exception))

    def test_cross_fitting_names_the_fold_and_stage(self):
        with self.assertRaises(ValueError) as caught:
            CVTMLEA(*simulate(), [0, 1], folds=3, random_state=0,
                    estimators={'exposure': FailingClassifier()})
        self.assertIn('In the training set for fold 0', notes(caught.exception))
        with self.assertRaises(ValueError) as caught:
            CVTMLEB(*simulate(), [0, 1], folds=3, random_state=0,
                    estimators={'confounder_observed': [LogisticRegression(), FailingClassifier()]})
        self.assertIn('This confounder_observed_model is stage 2.', notes(caught.exception))
        self.assertIn('fold 0', notes(caught.exception))

    def test_backward_regression_failure_names_the_fold(self):
        def failing(X, y):
            raise RuntimeError('backward failed')
        from missing_tmle import LOGISTIC_LINK_FUNCTION_SUITE
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_backward_model=failing)
        with self.assertRaisesRegex(RuntimeError, 'backward failed') as caught:
            CVTMLEA(*simulate(), [0, 1], folds=3, random_state=0, link_function_suite=suite)
        self.assertIn('stage 0 backward regression for target column 0', notes(caught.exception))


if __name__ == '__main__':
    unittest.main()
