"""Use a scikit-learn classifier as a regression for responses in [0, 1].

The backward regressions of TMLE-A and TMLE-B regress fractional
pseudo-outcomes, and with the logit link their predictions must lie strictly
inside (0, 1). scikit-learn's regressors do not keep predictions in that
range, and its classifiers reject fractional responses.
FractionalClassifierRegressor bridges the two: each row enters the classifier
twice, as class 1 with weight y and as class 0 with weight 1 - y. For a
classifier that minimizes weighted log loss this is exactly the binomial
(quasi-)likelihood for a fractional response, so predict_proba gives the
fitted mean.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, has_fit_parameter


class FractionalClassifierRegressor(RegressorMixin, BaseEstimator):
    """Regress a response in [0, 1] with a classifier that accepts sample_weight.

    predict(X) returns the predicted probability of class 1, which is the
    fitted mean. Use it for the outcome or backward regressions, e.g.
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     regression=FractionalClassifierRegressor(MLPClassifier()))

    Caveats: the fit matches the binomial likelihood only for classifiers that
    minimize weighted log loss (logistic regression, MLPClassifier with
    scikit-learn 1.7 or later, HistGradientBoostingClassifier). A classifier's
    own internal cross-validation or early stopping can put a row's two copies
    in different splits. Trees and forests can predict exactly 0 or 1, which the
    logit link rejects.

    Keyword arguments:
    classifier -- a scikit-learn classifier, or a Pipeline ending in one, whose
        fit accepts sample_weight and which has predict_proba and, once fitted,
        classes_ including 1. None uses unpenalized logistic regression, which
        reproduces the package's default logistic GLM (default None).

    Returns:
    regressor -- an unfitted wrapper; fit and predict follow the scikit-learn
        regressor interface.
    """

    def __init__(self, classifier=None):
        self.classifier = classifier

    def fit(self, X, y, sample_weight=None):
        """Fit the classifier to each row as class 1 with weight y and class 0 with weight 1 - y.

        Copies with zero weight are dropped. The classifier passed at
        construction is cloned and the clone is fitted.

        Keyword arguments:
        X -- (n, d) predictors.
        y -- (n,) finite responses in [0, 1]. Both sum(sample_weight * y) and
            sum(sample_weight * (1 - y)) must be positive.
        sample_weight -- (n,) finite nonnegative row weights, multiplying both
            copies of each row; None gives every row weight 1 (default None).

        Returns:
        self -- with classifier_ (the fitted classifier) and n_features_in_ set.
        """
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError('y must be one-dimensional.')
        if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError('FractionalClassifierRegressor needs responses in [0, 1].')
        weight = (
            np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        )
        if weight.shape != y.shape or not np.isfinite(weight).all() or np.any(weight < 0):
            raise ValueError('sample_weight must be finite, nonnegative and one per row.')

        positive, negative = weight * y, weight * (1 - y)
        if not (positive.sum() > 0 and negative.sum() > 0):
            raise ValueError('The responses are all 0 or all 1; the fitted mean would be on the boundary.')
        stacked_X = np.concatenate((np.asarray(X), np.asarray(X)))
        labels = np.concatenate((np.ones(len(y), dtype=int), np.zeros(len(y), dtype=int)))
        weights = np.concatenate((positive, negative))
        keep = weights > 0                  # rows with zero weight carry no information

        model = clone(LogisticRegression(C=np.inf, max_iter=2000)
                      if self.classifier is None else self.classifier)
        self.classifier_ = model.fit(stacked_X[keep], labels[keep],
                                     **_sample_weight_argument(model, weights[keep]))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        """Predict the fitted mean, the classifier's probability of class 1.

        Keyword arguments:
        X -- (n_rows, d) predictors laid out as in fit.

        Returns:
        mean -- (n_rows,) predictions in [0, 1].
        """
        check_is_fitted(self, 'classifier_')
        column = np.flatnonzero(self.classifier_.classes_ == 1)[0]
        return self.classifier_.predict_proba(X)[:, column]


def _sample_weight_argument(model, weights):
    """Build the keyword argument that passes sample weights to a classifier's fit.

    Keyword arguments:
    model -- a classifier, or a Pipeline whose last step is one.
    weights -- 1D array of sample weights, one per stacked row.

    Returns:
    fit_kwargs -- {'sample_weight': weights} for a classifier, or
        {'<last step name>__sample_weight': weights} for a Pipeline. Raises
        TypeError when the classifier (or last step) does not accept
        sample_weight.
    """
    if isinstance(model, Pipeline):
        name, last = model.steps[-1]
        if not has_fit_parameter(last, 'sample_weight'):
            raise TypeError(f'The last Pipeline step ({type(last).__name__}) does not accept sample_weight.')
        return {f'{name}__sample_weight': weights}
    if not has_fit_parameter(model, 'sample_weight'):
        raise TypeError(f'{type(model).__name__}.fit does not accept sample_weight.')
    return {'sample_weight': weights}
