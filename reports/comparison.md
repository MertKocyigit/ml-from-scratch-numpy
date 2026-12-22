# Reference checks

| Case | NumPy | scikit-learn | Maximum absolute gap |
|---|---:|---:|---:|
| Clean regression, RMSE | 8.343119e-11 | 1.713992e-15 | 2.12e-10 in predictions |
| Noisy regression, RMSE | 0.688464 | 0.688464 | 2.06e-10 in predictions |
| Collinear regression, RMSE | 9.662827e-11 | 2.84488e-15 | 2.3e-10 in predictions |
| 5-NN, matching labels | 120 | 120 | 0 disagreements |
| Lloyd, inertia | 157.43811738 | 157.43811738 | 8.53e-14 in inertia |

All 300 memberships match after one-to-one center assignment. The largest coordinate difference is 1.78e-15. Changing just the third initial center from (5, −3) to (3, 4) gave inertia 3820.408149 in both implementations. Two centers split one group and the other center merged two groups.

The classifiers agree on every query. Accuracy against the held-out labels is 90.0%. Agreement only tests the implementation.

![Loss and inertia by update](convergence.png)

See [settings and centers](comparison.json) and [full histories](history.csv).
