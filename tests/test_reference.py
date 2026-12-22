import numpy as np
import pytest

from benchmarks.run import compare, match


@pytest.fixture(scope="module")
def results():
    return compare()[0]


@pytest.mark.parametrize("kind", ["clean", "noisy", "collinear"])
def test_linear_agreement(results, kind):
    row = results[kind]
    assert row["max_gap"] <= 1e-5
    assert abs(row["numpy_rmse"] - row["reference_rmse"]) <= 1e-5


def test_neighbors_agree(results):
    assert results["knn"]["agreement"] == 1
    assert not results["knn"]["mismatches"]


def test_clusters_agree(results):
    r = results["kmeans"]
    assert not r["mismatches"] and r["max_gap"] <= 1e-6
    assert abs(r["inertia"] - r["reference_inertia"]) <= 1e-6
    assert r["alternate_inertia"] > r["inertia"]


def test_permuted_centers():
    c = np.array([[1, 0], [0, 2], [9, 8]])
    labels = np.array([0, 1, 2, 1])
    assert match(c, labels, c[[2, 0, 1]], np.array([1, 2, 0, 2])) == (0.0, [])
