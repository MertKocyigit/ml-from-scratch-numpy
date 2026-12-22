"""Recreate all comparisons and figures from a single seed."""

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans as ReferenceKM
from sklearn.linear_model import LinearRegression as ReferenceLR
from sklearn.metrics import root_mean_squared_error
from sklearn.neighbors import KNeighborsClassifier as ReferenceNN
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scratchml import KMeans, KNeighborsClassifier, LinearRegression, Standardizer

SEED = 1729


def scaled(train, test):
    scaler = Standardizer().fit(train)
    ref = StandardScaler().fit(train)
    x, q = scaler.transform(train), scaler.transform(test)
    np.testing.assert_allclose(x, ref.transform(train), rtol=0, atol=1e-12)
    np.testing.assert_allclose(q, ref.transform(test), rtol=0, atol=1e-12)
    return x, q


def regression(kind):
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(400, 5)) * [1, 20, 0.5, 2, 5]
    y = X @ [2, 0.1, -4, 0.7, -0.25] + 1.8
    if kind == "noisy":
        y = y + rng.normal(0, 0.7, len(y))
    if kind == "collinear":
        X = np.column_stack((X, X[:, 0] * 2, np.ones(len(X))))
    x, q = scaled(X[:300], X[300:])
    model = LinearRegression().fit(x, y[:300])
    predicted = model.predict(q)
    ref = ReferenceLR().fit(x, y[:300]).predict(q)
    return {
        "train_shape": list(x.shape),
        "test_shape": list(q.shape),
        "max_gap": float(np.max(abs(predicted - ref))),
        "numpy_rmse": float(root_mean_squared_error(y[300:], predicted)),
        "reference_rmse": float(root_mean_squared_error(y[300:], ref)),
        "steps": model.n_iter_,
        "stop": model.stop_reason_,
        "learning_rate": model.learning_rate,
        "max_iter": model.max_iter,
        "tol": model.tol,
    }, model.loss_history_


def neighbors():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(500, 4))
    y = np.array(["amber", "jade", "slate"])[np.argmax(X[:, :3], axis=1)]
    x, q = scaled(*(v * [1, 0.001, 1000, 10] for v in (X[:380], X[380:])))
    distances = np.sum((q[:, None] - x) ** 2, axis=2)
    assert (np.diff(np.sort(distances, axis=1), axis=1) > 0).all()
    pred = KNeighborsClassifier(5, batch_size=13).fit(x, y[:380]).predict(q)
    ref = (
        ReferenceNN(n_neighbors=5, weights="uniform", algorithm="brute", metric="euclidean")
        .fit(x, y[:380])
        .predict(q)
    )
    return {
        "train_shape": list(x.shape),
        "test_shape": list(q.shape),
        "agreement": float(np.mean(pred == ref)),
        "mismatches": np.flatnonzero(pred != ref).tolist(),
        "accuracy": float(np.mean(pred == y[380:])),
        "k": 5,
        "batch_size": 13,
    }


def match(centers, labels, reference, ref_labels):
    cost = np.sum((centers[:, None] - reference) ** 2, axis=2)
    row, col = linear_sum_assignment(cost)
    mapping = np.empty(len(centers), dtype=int)
    mapping[row] = col
    return float(np.max(np.abs(centers - reference[mapping]))), np.flatnonzero(
        mapping[labels] != ref_labels
    ).tolist()


def clusters():
    rng = np.random.default_rng(SEED)
    target = np.array([[-5, -2], [0, 5], [5, -2]])
    X = np.vstack([rng.normal(c, 0.54, size=(100, 2)) for c in target])
    init = np.array([[-5.0, -3.0], [-4.0, -1.0], [5.0, -3.0]])
    model = KMeans(3, init=init, seed=SEED, tol=1e-10).fit(X)
    ref = ReferenceKM(
        3, init=init.copy(), n_init=1, algorithm="lloyd", tol=1e-10, max_iter=300, random_state=SEED
    ).fit(X)
    gap, mismatches = match(
        model.cluster_centers_, model.labels_, ref.cluster_centers_, ref.labels_
    )
    alternate_init = np.array([[-5.0, -3.0], [-4.0, -1.0], [3.0, 4.0]])
    alternate = KMeans(3, init=alternate_init, seed=SEED).fit(X)
    alternate_ref = ReferenceKM(
        3, init=alternate_init, n_init=1, algorithm="lloyd", tol=1e-10, random_state=SEED
    ).fit(X)
    assert abs(alternate.inertia_ - alternate_ref.inertia_) <= 1e-6
    return {
        "shape": list(X.shape),
        "init": init.tolist(),
        "centers": model.cluster_centers_.tolist(),
        "reference_centers": ref.cluster_centers_.tolist(),
        "max_gap": gap,
        "mismatches": mismatches,
        "inertia": model.inertia_,
        "reference_inertia": float(ref.inertia_),
        "steps": model.n_iter_,
        "reassignments": model.reseeds_,
        "stop": model.stop_reason_,
        "alternate_init": alternate_init.tolist(),
        "alternate_inertia": alternate.inertia_,
        "alternate_reference_inertia": float(alternate_ref.inertia_),
    }, model.inertia_history_


def compare():
    with threadpool_limits(limits=1):
        results = {
            "seed": SEED,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
            },
        }
        curves = {}
        for case in ["clean", "noisy", "collinear"]:
            results[case], curves[case] = regression(case)
            assert results[case]["max_gap"] <= 1e-5
            assert results[case]["stop"] == "gradient"
        results["knn"] = neighbors()
        assert not results["knn"]["mismatches"]
        c, curves["kmeans"] = clusters()
        results["kmeans"] = c
        assert not c["mismatches"] and c["max_gap"] <= 1e-6
        assert abs(c["inertia"] - c["reference_inertia"]) <= 1e-6
        assert c["stop"] == "movement" and c["reassignments"] == 0
        for values in curves.values():
            assert np.all(np.diff(values) <= 1e-10)
    return results, curves


def plot(path, curves):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, key, title, ylabel, color in zip(
        axes,
        ["clean", "kmeans"],
        ["Linear regression", "Lloyd clustering"],
        ["Mean squared error", "Within-cluster sum of squares"],
        ["#006a71", "#ac481e"],
    ):
        values = curves[key]
        ax.plot(
            np.arange(len(values)),
            values,
            lw=2.6,
            color=color,
            marker="o" if key == "kmeans" else None,
        )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=14, color="#152f42", pad=12)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlabel="Completed updates", ylabel=ylabel)
        if key == "clean":
            ax.set_yscale("log")
        else:
            ax.set_xticks(np.arange(len(values)))
    fig.savefig(path, dpi=155, metadata={"Software": "scratchml"})
    plt.close(fig)


def report(directory):
    results, curves = compare()
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    with (directory / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["experiment", "update", "objective"])
        for name, values in curves.items():
            writer.writerows((name, i, loss) for i, loss in enumerate(values))
    plot(directory / "convergence.png", curves)
    lines = [
        "# Reference checks",
        "",
        "| Case | NumPy | scikit-learn | Maximum absolute gap |",
        "|---|---:|---:|---:|",
    ]
    for kind in ("clean", "noisy", "collinear"):
        r = results[kind]
        lines.append(
            f"| {kind.title()} regression, RMSE | {r['numpy_rmse']:.7g} | "
            f"{r['reference_rmse']:.7g} | {r['max_gap']:.3g} in predictions |"
        )
    c = results["kmeans"]
    n = results["knn"]
    lines += [
        (
            f"| 5-NN, matching labels | {n['test_shape'][0]} | {n['test_shape'][0]} | "
            f"{len(n['mismatches'])} disagreements |"
        ),
        (
            f"| Lloyd, inertia | {c['inertia']:.8f} | {c['reference_inertia']:.8f} | "
            f"{abs(c['inertia'] - c['reference_inertia']):.3g} in inertia |"
        ),
        "",
        (
            f"All 300 memberships match after one-to-one center assignment. "
            f"The largest coordinate difference is {c['max_gap']:.3g}. "
            f"Changing just the third initial center from (5, −3) to (3, 4) gave inertia "
            f"{c['alternate_inertia']:.6f} in both implementations. Two centers split one "
            "group and the other center merged two groups."
        ),
        "",
        (
            f"The classifiers agree on every query. Accuracy against the held-out labels is "
            f"{n['accuracy']:.1%}. Agreement only tests the implementation."
        ),
        "",
        "![Loss and inertia by update](convergence.png)",
        "",
        "See [settings and centers](comparison.json) and [full histories](history.csv).",
    ]
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    report(parser.parse_args().out)
