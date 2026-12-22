"""Run these hand examples with only NumPy and the local package installed."""

import numpy as np

from scratchml import KMeans, KNeighborsClassifier, LinearRegression


def run():
    reg = LinearRegression().fit([[0], [1], [2]], [1, 3, 5])
    np.testing.assert_allclose(
        [reg.coef_[0], reg.intercept_, reg.predict([[3]])[0]], [2, 1, 7], atol=1e-8, rtol=0
    )
    print("Line: slope 2, intercept 1, prediction 7")
    for k, result in [(1, "B"), (3, "A")]:
        knn = KNeighborsClassifier(k).fit([[0], [2], [5]], ["A", "A", "B"])
        assert knn.predict([[4]]).tolist() == [result]
        print(f"k={k}: {result}")
    km = KMeans(2, init=[[0], [10]]).fit([[0], [2], [8], [10]])
    np.testing.assert_array_equal(km.cluster_centers_, [[1], [9]])
    assert km.inertia_ == 4
    print("Centers 1 and 9; inertia 4")


if __name__ == "__main__":
    run()
