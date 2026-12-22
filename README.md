# ML from scratch in NumPy

Three small estimators answer one question. When the data, initialization and tie rules are controlled, how closely do direct NumPy implementations match scikit-learn?

[Implementation](src/scratchml/models.py) · [Hand calculations](examples.py) · [Comparison table](reports/comparison.md) · [Tests](tests/)

| Check | Held-out or final result | Gate |
|---|---|---|
| Linear regression | Maximum clean prediction gap 2.12 × 10⁻¹⁰. Noisy RMSE 0.688464 for both methods. | Prediction gap ≤ 10⁻⁵ |
| 5-nearest neighbors | 120 of 120 query labels matched. Accuracy against the generated classes was 90%. | Exact agreement without ties |
| Lloyd clustering | 300 of 300 assignments matched. Both runs reached inertia 157.43811738. | Identical partition, centers and inertia within 10⁻⁶ |

![Regression MSE and clustering inertia over updates](reports/convergence.png)

## Reproduce

Use Python 3.13 in the repository root. On Windows create a virtual environment with `py -3.13 -m venv .venv` and use `.\.venv\Scripts\python.exe` for the commands below. On macOS and Linux use `python3.13 -m venv .venv` and `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python examples.py
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m benchmarks.run --out build/reference
```

The hand examples run with only NumPy as a runtime dependency. The second install adds verification and plotting tools. A clean run passed 40 tests. Compare `build/reference` with [reports](reports/). The table, JSON, objective histories and chart reproduced byte for byte in two local environments using the pinned versions. Across platforms, use the numerical tolerances above. Regenerate tracked output with `python -m benchmarks.run`.

All estimators accept a nonempty, finite real matrix of shape (rows, features). Targets have shape (rows,). Regression and clustering use float64 arithmetic. The classifier supports numeric or homogeneous string labels. Fit before calling `predict`. No input array is modified. Learn scaling only from training data, then reuse those means and population deviations for evaluation. A zero deviation becomes one.

```python
from scratchml import LinearRegression

model = LinearRegression().fit([[0], [1], [2]], [1, 3, 5])
print(model.predict([[3]]))  # [7.]
```

## How the fits work

### Linear regression

For residuals r = Xw + b − y the objective is rᵀr/n. The derivatives are 2Xᵀr/n and 2 mean(r). Start w and b at zero, evaluate both derivatives, then subtract the learning rate times each derivative. Stop at a maximum absolute gradient of 10⁻¹⁰ or after 10,000 updates. The default step size is 0.1. Check `stop_reason_` and `loss_history_` on poorly scaled data. Nonfinite loss or gradients raise a divergence error.

For x = 0, 1, 2 and y = 1, 3, 5 the slope is 2 and intercept 1, so x = 3 gives 7. A centered finite-difference test uses a 10⁻⁶ step and absolute tolerance 10⁻⁸. The benchmark uses seed 1729, 300 training and 100 test rows, five features, and clean and noisy targets. The third case adds a dependent column and a constant. Predictions remain identifiable even when coefficients are ambiguous.

### Nearest neighbors

Store a copy of the training matrix. In each query batch, compute squared Euclidean distances, stably sort the training rows and count votes in the first k. Ties in distance favor earlier rows. Ties in votes favor the first sorted class. For training positions 0, 2 and 5 with labels A, A and B, a query at 4 gives B with one neighbor and A with three. Invalid k is rejected.

Four generated features span six orders of magnitude before scaling. Both classifiers use the same scaled 380 training and 120 query rows, uniform weights and k = 5. The reference uses brute force. The benchmark rules out exact distance ties, while separate tests cover duplicates, tied votes, repeated queries and batch boundaries. Neighbor search is exact, so batches bound memory without reducing search work.

### Lloyd clustering

Assign each row to its nearest center, breaking ties by center index. Average the assigned members, reassign with the new centers, and record the sum of squared distances. Stop on small maximum center movement or the iteration limit. The example 0, 2, 8, 10 with initial centers 0 and 10 ends at 1 and 9 with total error 4. Fewer than k distinct points is an error. For each empty cluster, move the farthest point from a cluster with at least two members. Equal donor distances favor the first training row. If centers are omitted the default seed 42 samples distinct points without replacement.

For the reference run, both algorithms receive the same explicit centers and 300 two-dimensional points. Scikit-learn runs Lloyd once with `n_init=1`. Minimum-cost one-to-one assignment aligns center indices before labels are checked. The [second initialization](reports/comparison.json) changes just one center and raises inertia to 3,820.41. Agreement between implementations cannot guarantee a global minimum.

## Costs and limits

Here n is training rows, d features, q query rows, k neighbors or centers, b the query batch size, c classes and t updates. Space excludes input and output arrays but includes stored samples and histories.

| Method | Time | Extra space |
|---|---|---|
| Gradient descent | O(tnd) fit, O(qd) predict | O(n + d + t) |
| Exact neighbors | O(nd + n log n) fit, O(q(nd + n log n + k + c)) predict | O(nd + bn + c) |
| Lloyd | O(dn log n) distinct rows, O(tnkd) updates, O(qkd) predict | O(nd + nk + kd + t) fit, O(qk) predict |

Float conversion can add one copy of the input. The synthetic experiments test numerical behavior, not performance on a particular industry dataset. [Settings, package versions and centers](reports/comparison.json) and [every iteration](reports/history.csv) are recorded.
