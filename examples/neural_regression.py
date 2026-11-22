"""Small sigmoid-output neural regressor supporting fractional responses."""

import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler


class FractionalResponseNeuralNet(RegressorMixin, BaseEstimator):
    """Fit a tanh hidden layer and sigmoid output by cross-entropy.

    Unlike a classifier, this accepts both binary and fractional y in [0,1].
    predict returns means, as required by the outcome-regression interface.
    NumPy computes the network and analytic gradients; SciPy optimizes them.
    """
    def __init__(self, hidden_units=8, alpha=0.01, max_iter=500, random_state=42):
        self.hidden_units = hidden_units
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state

    def _unpack(self, parameters):
        p, h = self.n_features_in_, self.hidden_units
        return (parameters[:p*h].reshape(p, h), parameters[p*h:p*h+h],
                parameters[p*h+h:p*h+2*h], parameters[-1])

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError('Responses must be finite and in [0, 1].')
        self.scaler_ = StandardScaler().fit(X)
        X = self.scaler_.transform(X)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        h = self.hidden_units
        initial = np.concatenate((rng.normal(0, .1, X.shape[1]*h), np.zeros(h),
                                  rng.normal(0, .1, h), np.zeros(1)))

        def loss_and_gradient(parameters):
            W, b, v, c = self._unpack(parameters)
            hidden = np.tanh(X @ W + b)
            logits = hidden @ v + c
            loss = np.mean(np.logaddexp(0, logits) - y * logits)
            loss += .5*self.alpha*(np.sum(W**2) + np.sum(v**2))
            output_gradient = (expit(logits) - y) / len(y)
            hidden_gradient = output_gradient[:, None] * v * (1 - hidden**2)
            gradient = np.concatenate((
                (X.T @ hidden_gradient + self.alpha*W).ravel(),
                hidden_gradient.sum(axis=0),
                hidden.T @ output_gradient + self.alpha*v,
                np.array([output_gradient.sum()]),
            ))
            return loss, gradient

        self.optimization_ = minimize(loss_and_gradient, initial, jac=True,
                                      method='L-BFGS-B', options={'maxiter': self.max_iter})
        self.parameters_ = self.optimization_.x
        if not self.optimization_.success:
            warnings.warn(str(self.optimization_.message), ConvergenceWarning, stacklevel=2)
        return self

    def predict(self, X):
        X = self.scaler_.transform(X)
        W, b, v, c = self._unpack(self.parameters_)
        return expit(np.tanh(X @ W + b) @ v + c)
