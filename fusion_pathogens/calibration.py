"""Post-hoc calibration of predicted probabilities.

A monotonic map is fitted on validation predictions and applied unchanged to test predictions.
The manuscript uses Platt scaling ('platt').
Because the map is monotonic, AUROC is unchanged.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

_EPS = 1e-6


def _logit(p):
    """Return the logit of probabilities clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    """Return the logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


class Calibrator:
    """Fitted calibrator; calling it on probabilities returns calibrated probabilities."""

    def __init__(self, method, transform_fn, params=None):
        self.method = method
        self._transform = transform_fn
        self.params = params or {}

    def __call__(self, probs):
        probs = np.asarray(probs, dtype=np.float64)
        out = self._transform(probs)
        out = np.clip(out, 0.0, 1.0)
        return out

    def __repr__(self):
        return f"Calibrator(method={self.method!r}, params={self.params})"


def fit_calibrator(p_val, y_val, method='platt'):
    """Fit a calibrator on validation probabilities and labels.

    method: 'platt' (logistic regression on the logit), 'temperature' (slope only),
    'isotonic', or 'identity' (no change).
    """
    p_val = np.asarray(p_val, dtype=np.float64)
    y_val = np.asarray(y_val).astype(int)

    if method == 'identity':
        return Calibrator('identity', lambda p: p)

    if method == 'platt':
        z = _logit(p_val).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
        lr.fit(z, y_val)
        a = float(lr.coef_[0, 0])
        b = float(lr.intercept_[0])

        def _t(p, a=a, b=b):
            return _sigmoid(a * _logit(p) + b)

        return Calibrator('platt', _t, {'a': a, 'b': b})

    if method == 'temperature':
        z = _logit(p_val).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000,
                                fit_intercept=False)
        lr.fit(z, y_val)
        a = float(lr.coef_[0, 0])

        def _t(p, a=a):
            return _sigmoid(a * _logit(p))

        return Calibrator('temperature', _t, {'a': a})

    if method == 'isotonic':
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
        iso.fit(p_val, y_val)

        def _t(p, iso=iso):
            return iso.predict(p)

        return Calibrator('isotonic', _t, {'n_thresholds': len(iso.X_thresholds_)})

    raise ValueError(f"Unknown calibration method: {method!r}")