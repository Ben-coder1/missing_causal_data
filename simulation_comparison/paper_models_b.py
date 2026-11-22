"""TMLE-B nuisance models matching the authors' Scenario III R formulas."""

import numpy as np
import statsmodels.api as sm

from paper_models import PaperProbabilityRegression, fit_paper_outcome, fit_misspecified_outcome


def rl2_design(X):
    lo, lm1 = X.T
    return np.column_stack((np.ones(len(X)), lo, lm1, lo * lm1))


class PaperRL2Regression:
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model = sm.GLM(y.astype(float), rl2_design(X), family=sm.families.Binomial()).fit()
        return self

    def predict_proba(self, X):
        p = self.model.predict(rl2_design(X))
        return np.column_stack((1 - p, p))


def backward_design(X):
    # T_1 uses [1, LO, LM1, LO:LM1]; T_0 uses [1, LO].
    if X.shape[1] == 3:
        return np.column_stack((X, X[:, 1] * X[:, 2]))
    if X.shape[1] == 2:
        return X
    raise ValueError('The paper comparison expects one or two backward predictors.')


class PaperBackwardRegression:
    def fit(self, X, y):
        self.model = sm.GLM(y, backward_design(X), family=sm.families.Binomial()).fit()
        return self

    def predict(self, X):
        return self.model.predict(backward_design(X))


def configure_models(scenario):
    choices = {
        'pi_A': PaperProbabilityRegression('A'),
        'pi_RA': PaperProbabilityRegression('RA'),
        'pi_RL': [PaperProbabilityRegression('RL'), PaperRL2Regression()],
    }
    from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE
    suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    suite['estimate_eta_1'] = fit_paper_outcome
    suite['estimate_eta_0'] = PaperBackwardRegression()
    if scenario == 'misspecified_outcome':
        suite['estimate_eta_1'] = fit_misspecified_outcome
    elif scenario == 'misspecified_exposure':
        choices['pi_A'] = PaperProbabilityRegression('misspecified')
    elif scenario != 'correct':
        raise ValueError(scenario)
    return choices, suite
