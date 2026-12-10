# Neural nuisance-model examples

Run `python examples/neural_nuisance_models.py` from the repository root.
Dependencies: NumPy, SciPy, scikit-learn, and statsmodels.

The script calls the existing TMLEA method twice on the same simulated data:

1. Neural classifiers for the exposure, exposure_observed, and confounder_observed
   probability models; logistic outcome regressions.
2. The same neural classifiers plus sigmoid-output neural outcome regressions.

Estimator dictionary entries accept either existing names or model objects.
Models must implement `fit` and `predict_proba`, and expose `classes_` after
fitting. Scikit-learn objects are cloned unfitted before use; other objects
are deep-copied. The caller's objects are not fitted in place. Names and
objects can be mixed in one dictionary.

The link-function suite's `regression` entry also accepts a model object.
Its `predict` method must return outcome means, not class labels or logits.
The shared model choice is copied separately for the initial outcome fit and
each target's backward regression. Stage-specific overrides remain available.

An ordinary `MLPClassifier` cannot fit step 4's fractional responses.
`neural_regression.py` demonstrates an adapter with a sigmoid output and
cross-entropy supporting responses anywhere in [0, 1]. It is a small NumPy
network trained with SciPy L-BFGS, requiring no PyTorch/TensorFlow dependency.
It accepts TMLEA's explicit intercept column; its scaler centers that constant
column to zero and the network provides its own bias parameters.

These examples demonstrate API compatibility, not guaranteed accuracy or
valid confidence intervals. They use in-sample nuisance fits without
cross-fitting. Models should be tuned and evaluated for the application.
