import numpy as np
import pytest

from examples import run
from scratchml import KMeans, KNeighborsClassifier, LinearRegression, Standardizer, mse_gradient


def test_hand_examples():
    run()


@pytest.mark.parametrize("kind", ["line", "neighbors", "clusters"])
def test_interface_and_ownership(kind):
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6)
    q = X[:2].copy()
    est, args = {
        "line": (LinearRegression(0.001), [y]),
        "neighbors": (KNeighborsClassifier(1), [y]),
        "clusters": (KMeans(2, seed=7), []),
    }[kind]
    with pytest.raises(RuntimeError, match="fit"):
        est.predict(q)
    for bad in [np.empty((0, 2)), np.empty((6, 0)), [1, 2], [[np.inf]], [[np.nan]], [["1"]]]:
        with pytest.raises(ValueError):
            est.fit(bad, *args)
    assert est.fit(X, *args) is est
    predicted = est.predict(q)
    assert predicted.shape == (2,)
    for bad in [np.empty((0, 2)), [[1]], [[1, 2, 3]], [[np.nan, 2]], [[1, np.inf]]]:
        with pytest.raises(ValueError):
            est.predict(bad)
    np.testing.assert_array_equal(X, np.arange(12).reshape(6, 2))
    np.testing.assert_array_equal(q, X[:2])
    np.testing.assert_array_equal(y, np.arange(6))
    X[:] = -1
    y[:] = -1
    np.testing.assert_array_equal(est.predict(q), predicted)


@pytest.mark.parametrize("y", [[], [[1], [2]], [1, np.inf], [1, np.nan]])
@pytest.mark.parametrize("est", [LinearRegression, KNeighborsClassifier])
def test_bad_targets(est, y):
    with pytest.raises(ValueError):
        est().fit([[0], [1]], y)


def test_gradient():
    X = np.array([[1.0, 3.0], [-2.0, 0.5], [0.25, -1.0]])
    y = np.array([1.0, 2.0, -3.0])
    params = np.array([0.7, -0.3, 0.2])

    def objective(p):
        return np.mean((X @ p[:-1] + p[-1] - y) ** 2)

    eps = 1e-6
    loss, w, b = mse_gradient(X, y, params[:2], params[2])
    numeric = [(objective(params + e) - objective(params - e)) / (2 * eps) for e in eps * np.eye(3)]
    np.testing.assert_allclose(loss, objective(params), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.r_[w, b], numeric, atol=1e-8, rtol=0)


def test_regression_stops_and_gradient_failure():
    lr = LinearRegression(max_iter=1, tol=0).fit([[0], [1]], [1, 3])
    assert lr.stop_reason_ == "max_iter" and len(lr.loss_history_) == 2
    assert lr.loss_history_[-1] == pytest.approx(np.mean((lr.predict([[0], [1]]) - [1, 3]) ** 2))
    with pytest.raises(FloatingPointError):
        LinearRegression(1e200).fit([[1], [2]], [1, 2])


def test_frozen_scaler_and_constant_column():
    X = np.array([[1, 7], [3, 7]])
    scale = Standardizer().fit(X)
    np.testing.assert_array_equal(scale.transform(X), [[-1, 0], [1, 0]])
    np.testing.assert_array_equal(scale.transform([[102, 8]]), [[100, 1]])
    np.testing.assert_array_equal(scale.mean_, [2, 7])
    np.testing.assert_array_equal(scale.scale_, [1, 1])


@pytest.mark.parametrize("k", [0, -1, 1.1, True, "2"])
@pytest.mark.parametrize("est", [KNeighborsClassifier, KMeans])
def test_k(k, est):
    with pytest.raises(ValueError, match="k"):
        est(k)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LinearRegression(0),
        lambda: LinearRegression(max_iter=0),
        lambda: KMeans(tol=np.nan),
        lambda: KMeans(max_iter=-1),
        lambda: KNeighborsClassifier(batch_size=0),
    ],
)
def test_invalid_setting(factory):
    with pytest.raises(ValueError):
        factory()


def test_neighbors_extremes():
    X = [[0], [0], [2], [4]]
    with pytest.raises(ValueError, match="exceeds"):
        KNeighborsClassifier(5).fit(X, list("abcd"))
    # At 3, rows 2 and 3 tie on distance. At 0 the duplicate is tied.
    y = ["z", "a", "d", "b"]
    one = KNeighborsClassifier(1).fit(X, y)
    assert one.predict([[3], [0], [3]]).tolist() == ["d", "z", "d"]
    assert KNeighborsClassifier(2).fit(X, y).predict([[3], [0]]).tolist() == ["b", "a"]
    for batch in [1, 2, 5, 128]:
        np.testing.assert_array_equal(
            KNeighborsClassifier(3, batch).fit(X, y).predict([[0], [2], [4], [2], [0]]),
            # At x=4 the three labels are b, d, z. The later duplicate a is excluded.
            ["a", "a", "b", "a", "a"],
        )


def test_multiple_empty_clusters_keep_donors_nonempty():
    init = np.zeros((3, 1))
    points = np.array([[0.0], [0.0], [4.0], [9.0], [10.0]])
    km = KMeans(3, init).fit(points)
    assert km.reseeds_ >= 2 and np.all(np.bincount(km.labels_, minlength=3) > 0)
    np.testing.assert_array_equal(km.labels_, km.predict(points))
    np.testing.assert_array_equal(init, np.zeros_like(init))
    assert np.all(np.diff(km.inertia_history_) <= 1e-10)


def test_kmeans_ties_and_limits():
    with pytest.raises(ValueError, match="distinct"):
        KMeans(3).fit([[0], [1], [1]])
    with pytest.raises(ValueError, match="centers"):
        KMeans(2, [[0]]).fit([[0], [1]])
    km = KMeans(1).fit([[0], [0], [3]])
    np.testing.assert_array_equal(km.cluster_centers_, [[1]])
    assert km.inertia_ == 6
    centers = KMeans(2, init=[[0], [4]]).fit([[0], [4]])
    assert centers.predict([[2]]).item() == 0
    # Duplicate initial centers, tied donor distances. Row zero moves first.
    repaired = KMeans(2, init=[[0], [0]], max_iter=1).fit([[-3], [3], [0]])
    assert repaired.cluster_centers_[1, 0] == -3


def test_last_assignment_after_early_stop():
    X = np.array([[0], [2], [3], [10]])
    km = KMeans(2, init=[[0], [3]], max_iter=1, tol=0).fit(X)
    assert km.stop_reason_ == "max_iter"
    # Before the update both 2 and 3 belong to center 3. Only 2 crosses the new boundary.
    np.testing.assert_array_equal(km.cluster_centers_, [[0], [5]])
    assert km.labels_.tolist() == [0, 0, 1, 1]
    assert km.inertia_ == pytest.approx(((X - km.cluster_centers_[km.labels_]) ** 2).sum())
    np.testing.assert_array_equal(km.labels_, km.predict(X))
    for seed in [8, 27]:
        a, b = [KMeans(2, seed=seed).fit(X) for _ in range(2)]
        np.testing.assert_array_equal(a.initial_centers_, b.initial_centers_)
        np.testing.assert_array_equal(a.labels_, b.labels_)
