"""The numerical core. No fitting, solvers or metrics from external ML packages."""

from numbers import Integral, Real

import numpy as np


def _features(X, width=None):
    raw = np.asarray(X)
    if raw.ndim != 2 or min(raw.shape) == 0:
        raise ValueError("Expected a nonempty (samples, features) matrix")
    if width is not None and raw.shape[1] != width:
        raise ValueError(f"Expected {width} features, got {raw.shape[1]}")
    if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Features must be finite real numbers")
    return np.asarray(raw, dtype=np.float64)


def _targets(y, n, labels=False):
    a = np.asarray(y)
    if a.shape != (n,):
        raise ValueError("Expected a one-dimensional target per training row")
    if labels and a.dtype.kind in "USb":
        return a
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Expected finite numeric targets or homogeneous class labels")
    return a if labels else a.astype(float)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive(value, name, allow_zero=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise ValueError(f"Invalid {name}")
    return float(value)


class _Estimator:
    def _query(self, X):
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("Call fit before prediction or transformation")
        return _features(X, self.n_features_in_)


class Standardizer(_Estimator):
    """Learn column means and population deviations from the supplied training rows."""

    def fit(self, X):
        X = _features(X)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return (self._query(X) - self.mean_) / self.scale_


def mse_gradient(X, y, coef, intercept):
    """Return mean squared loss and its derivatives with respect to w and b."""
    residual = X @ coef + intercept - y
    return float(residual @ residual / len(y)), 2 * (X.T @ residual) / len(y), 2 * residual.mean()


class LinearRegression(_Estimator):
    """Full-batch gradient descent on the given features, starting at zero."""

    def __init__(self, learning_rate=0.1, max_iter=10000, tol=1e-10):
        self.learning_rate = _positive(learning_rate, "learning_rate")
        self.max_iter = _integer(max_iter, "max_iter")
        self.tol = _positive(tol, "tol", allow_zero=True)

    def fit(self, X, y):
        X = _features(X)
        y = _targets(y, len(X))
        w, b = np.zeros(X.shape[1]), 0.0
        history = []
        for step in range(self.max_iter + 1):
            with np.errstate(over="ignore", invalid="ignore"):
                loss, dw, db = mse_gradient(X, y, w, b)
            if not np.isfinite(loss) or not np.isfinite(dw).all() or not np.isfinite(db):
                raise FloatingPointError("Divergence: scale inputs or lower learning_rate")
            history.append(loss)
            if max(np.max(np.abs(dw)), abs(db)) <= self.tol:
                reason = "gradient"
                break
            if step == self.max_iter:
                reason = "max_iter"
                break
            w = w - self.learning_rate * dw
            b = b - self.learning_rate * db
        self.coef_, self.intercept_ = w, float(b)
        self.n_iter_, self.stop_reason_ = step, reason
        self.loss_history_ = np.array(history)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self._query(X) @ self.coef_ + self.intercept_


def _distances(X, centers):
    """Use direct differences to avoid subtracting two almost equal squared norms."""
    d = np.empty((len(X), len(centers)))
    for j in range(X.shape[1]):
        delta = X[:, j, None] - centers[None, :, j]
        if j == 0:
            np.square(delta, out=d)
        else:
            d += delta * delta
    if not np.isfinite(d).all():
        raise FloatingPointError("Squared distances overflowed; rescale inputs")
    return d


class KNeighborsClassifier(_Estimator):
    def __init__(self, k=3, batch_size=128):
        self.k = _integer(k, "k")
        self.batch_size = _integer(batch_size, "batch_size")

    def fit(self, X, y):
        X = _features(X)
        y = _targets(y, len(X), labels=True)
        if self.k > len(X):
            raise ValueError("k exceeds the number of training examples")
        self.classes_, self._codes = np.unique(y, return_inverse=True)
        self._X = X.copy()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = self._query(X)
        out = np.empty(len(X), dtype=self.classes_.dtype)
        for start in range(0, len(X), self.batch_size):
            d = _distances(X[start : start + self.batch_size], self._X)
            nearest = np.argsort(d, axis=1, kind="stable")[:, : self.k]
            for i, labels in enumerate(self._codes[nearest]):
                out[start + i] = self.classes_[np.bincount(labels).argmax()]
        return out


class KMeans(_Estimator):
    """Lloyd iteration with fixed or seeded distinct initial centers."""

    def __init__(self, k=3, init=None, seed=42, max_iter=300, tol=1e-8):
        self.k = _integer(k, "k")
        self.seed = seed
        self.init = init
        self.max_iter = _integer(max_iter, "max_iter")
        self.tol = _positive(tol, "tol", allow_zero=True)

    def fit(self, X):
        X = _features(X)
        unique = np.unique(X, axis=0)
        if len(unique) < self.k:
            raise ValueError("k exceeds the number of distinct points")
        if self.init is None:
            rng = np.random.default_rng(self.seed)
            centers = unique[rng.choice(len(unique), self.k, replace=False)]
        else:
            centers = _features(self.init, X.shape[1]).copy()
            if len(centers) != self.k:
                raise ValueError("Expected k initial centers")
        initial = centers.copy()
        distances = _distances(X, centers)
        labels = np.argmin(distances, axis=1)
        nearest = distances[np.arange(len(X)), labels]
        history = [float(nearest.sum())]
        repairs = 0
        reason = "max_iter"
        for step in range(1, self.max_iter + 1):
            counts = np.bincount(labels, minlength=self.k)
            for empty in np.flatnonzero(counts == 0):
                # A singleton cannot donate, including a point moved earlier this step.
                index = np.argmax(np.where(counts[labels] >= 2, nearest, -np.inf))
                counts[labels[index]] -= 1
                labels[index] = empty
                counts[empty] += 1
                repairs += 1
            updated = np.zeros_like(centers)
            np.add.at(updated, labels, X)
            updated /= counts[:, None]
            shift = np.linalg.norm(updated - centers, axis=1).max()
            centers = updated
            distances = _distances(X, centers)
            labels = distances.argmin(axis=1)
            nearest = distances[np.arange(len(X)), labels]
            history.append(float(nearest.sum()))
            if shift <= self.tol and np.unique(labels).size == self.k:
                reason = "movement"
                break
        self.initial_centers_, self.cluster_centers_ = initial, centers
        self.inertia_history_ = np.asarray(history)
        self.inertia_, self.labels_ = history[-1], labels
        self.n_iter_, self.stop_reason_, self.reseeds_ = step, reason, repairs
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return _distances(self._query(X), self.cluster_centers_).argmin(axis=1)
