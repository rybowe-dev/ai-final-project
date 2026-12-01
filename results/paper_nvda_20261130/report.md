# NVIDIA walk-forward experiment results

## Design and provenance

- Snapshot: `data/snapshots/NVDA_20261124_bc92c644.csv`; SHA-256 `bc92c644ed3029a7884ab527fcae709c2467d4a487b7ef981b0056cdb8f75842`.
- 4,250 adjusted daily price rows, 2010-01-04 to 2026-11-24; five expanding test windows; the first 50% of feature history is training-only.
- All horizons use the same snapshot and window start dates. Longer horizons lose the final unlabeled days; the common-date table below uses exactly the same 2,006 dates, 2018-11-01 to 2026-10-27, at every horizon.
- Training-only, four-fold walk-forward grid search selects hyperparameters independently within each window. Perceptron and MLP use 10 seeds; Naive Bayes and the training-majority baseline are deterministic. No settings were selected using the corresponding final test block.
- Git commit `adc4419437b573ab3225bc2dc557efa9a67d0067`; Python 3.12.3; scikit-learn 1.9.1; pandas 3.1.1; NumPy 2.5.5. Each run's manifest records the environment, grids and window boundaries.
- A full 5-day repeat (`runs/paper_nvda_20261130_h5_repeat`) exactly matched the original fit metrics, predictions and bootstrap summary.

## Pooled test results

Scores are computed over all out-of-sample test days. Precision, recall and F1 use Up as the positive class. For stochastic models, every score is the mean of the corresponding pooled per-seed score; it is not the score of a majority-vote ensemble.
The final column is a paired accuracy-minus-baseline 95% moving-block-bootstrap interval (2,000 resamples; blocks of 10, 20 and 40 test days for the 5-, 10- and 20-day horizons). Accuracy and balanced-accuracy intervals are also in `comparison.csv`.

| Horizon | Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | Accuracy − baseline | Difference 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Baseline (majority) | 0.5764 | 0.5000 | 0.5764 | 1.0000 | 0.7313 | +0.0000 | [+0.0000, +0.0000] |
| 5 | Naive Bayes | 0.5027 | 0.4838 | 0.5637 | 0.6077 | 0.5849 | -0.0737 | [-0.1193, -0.0297] |
| 5 | Perceptron | 0.5171 | 0.5035 | 0.5799 | 0.5922 | 0.5844 | -0.0594 | [-0.0953, -0.0259] |
| 5 | MLP | 0.5264 | 0.5029 | 0.5787 | 0.6565 | 0.6151 | -0.0501 | [-0.0853, -0.0158] |
| 10 | Baseline (majority) | 0.5928 | 0.5000 | 0.5928 | 1.0000 | 0.7443 | +0.0000 | [+0.0000, +0.0000] |
| 10 | Naive Bayes | 0.4945 | 0.4808 | 0.5765 | 0.5548 | 0.5655 | -0.0982 | [-0.1637, -0.0362] |
| 10 | Perceptron | 0.5258 | 0.5020 | 0.5939 | 0.6306 | 0.6098 | -0.0669 | [-0.1156, -0.0245] |
| 10 | MLP | 0.5136 | 0.4882 | 0.5839 | 0.6251 | 0.6036 | -0.0792 | [-0.1343, -0.0327] |
| 20 | Baseline (majority) | 0.6446 | 0.5000 | 0.6446 | 1.0000 | 0.7839 | +0.0000 | [+0.0000, +0.0000] |
| 20 | Naive Bayes | 0.5668 | 0.4724 | 0.6291 | 0.7989 | 0.7039 | -0.0778 | [-0.1331, -0.0304] |
| 20 | Perceptron | 0.5297 | 0.4942 | 0.6419 | 0.6169 | 0.6265 | -0.1149 | [-0.1767, -0.0653] |
| 20 | MLP | 0.5625 | 0.5155 | 0.6553 | 0.6779 | 0.6663 | -0.0821 | [-0.1447, -0.0265] |

## Confusion matrices

Rows are actual class and columns are predicted class: `[[TN, FP], [FN, TP]]`, with Down=0 and Up=1. These are counts pooled across test windows and then averaged across seeds; fractional counts are therefore expected. Because precision, recall and F1 are averaged per seed, they need not equal metrics calculated from the averaged matrix.

| Horizon | Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- |
| 5 | Baseline (majority) | 0.0 | 856.0 | 0.0 | 1165.0 |
| 5 | Naive Bayes | 308.0 | 548.0 | 457.0 | 708.0 |
| 5 | Perceptron | 355.1 | 500.9 | 475.1 | 689.9 |
| 5 | MLP | 299.0 | 557.0 | 400.2 | 764.8 |
| 10 | Baseline (majority) | 0.0 | 821.0 | 0.0 | 1195.0 |
| 10 | Naive Bayes | 334.0 | 487.0 | 532.0 | 663.0 |
| 10 | Perceptron | 306.5 | 514.5 | 441.4 | 753.6 |
| 10 | MLP | 288.4 | 532.6 | 448.0 | 747.0 |
| 20 | Baseline (majority) | 0.0 | 713.0 | 0.0 | 1293.0 |
| 20 | Naive Bayes | 104.0 | 609.0 | 260.0 | 1033.0 |
| 20 | Perceptron | 264.9 | 448.1 | 495.4 | 797.6 |
| 20 | MLP | 251.8 | 461.2 | 416.5 | 876.5 |

## Exactly aligned test dates

This sensitivity table uses the same dates at every horizon; labels still differ by horizon. Bootstrap intervals above use each run's full available test period, not this common subset.

| Horizon | Model | Accuracy | Balanced accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | Baseline (majority) | 0.5803 | 0.5000 | 0.5803 | 1.0000 | 0.7344 |
| 5 | Naive Bayes | 0.5045 | 0.4848 | 0.5683 | 0.6074 | 0.5872 |
| 5 | Perceptron | 0.5182 | 0.5041 | 0.5844 | 0.5921 | 0.5865 |
| 5 | MLP | 0.5290 | 0.5047 | 0.5838 | 0.6562 | 0.6178 |
| 10 | Baseline (majority) | 0.5957 | 0.5000 | 0.5957 | 1.0000 | 0.7466 |
| 10 | Naive Bayes | 0.4955 | 0.4815 | 0.5801 | 0.5548 | 0.5672 |
| 10 | Perceptron | 0.5262 | 0.5015 | 0.5965 | 0.6306 | 0.6112 |
| 10 | MLP | 0.5150 | 0.4889 | 0.5875 | 0.6251 | 0.6055 |
| 20 | Baseline (majority) | 0.6446 | 0.5000 | 0.6446 | 1.0000 | 0.7839 |
| 20 | Naive Bayes | 0.5668 | 0.4724 | 0.6291 | 0.7989 | 0.7039 |
| 20 | Perceptron | 0.5297 | 0.4942 | 0.6419 | 0.6169 | 0.6265 |
| 20 | MLP | 0.5625 | 0.5155 | 0.6553 | 0.6779 | 0.6663 |

## Test windows

- 5-day: W1: 2018-11-01 to 2020-06-12; W2: 2020-06-15 to 2022-01-20; W3: 2022-01-21 to 2023-08-31; W4: 2023-09-01 to 2025-04-14; W5: 2025-04-15 to 2026-11-17
- 10-day: W1: 2018-11-01 to 2020-06-12; W2: 2020-06-15 to 2022-01-20; W3: 2022-01-21 to 2023-08-31; W4: 2023-09-01 to 2025-04-14; W5: 2025-04-15 to 2026-11-10
- 20-day: W1: 2018-11-01 to 2020-06-12; W2: 2020-06-15 to 2022-01-20; W3: 2022-01-21 to 2023-08-31; W4: 2023-09-01 to 2025-04-14; W5: 2025-04-15 to 2026-10-27

## Interpretation and limitations

The majority baseline is essential because Up and Down are not necessarily equally common. Balanced accuracy of 0.5 is the majority baseline's chance-level reference even when its ordinary accuracy is higher. The difference intervals compare model accuracy with the baseline on the same resampled days; they do not establish a paired difference between horizons or models.

All three models' accuracy was below the majority baseline at each horizon; all nine paired difference intervals lie below zero. Every model's balanced-accuracy interval contains 0.5. These findings describe the chosen historical sample, not performance in every market.

MLP fits reaching the iteration cap: 5-day: 38/50, 10-day: 36/50, 20-day: 30/50. This could affect the resulting predictions. The snapshot's largest absolute daily close-to-close move is +31.5% on 2026-11-23; its source was not independently audited for errors.

The windows are historical and sequential; later training incorporates earlier periods. Overlapping future-return labels make adjacent observations dependent. Block-bootstrap intervals describe uncertainty within this observed history, conditional on the fitted predictions; they do not include future market uncertainty, uncertainty from retraining, or a correction for testing multiple models. Volatility-regime comparisons are descriptive. Inspect convergence in each `metrics.csv` and `report.txt`. These are directional predictions, not trading returns; costs, slippage and profitability are not evaluated.

## Files and reproduction

- `comparison.csv`: full precision scores and saved confidence intervals.
- `comparison_common_dates.csv`: scores recalculated on exactly the common test dates.
- `confusion_matrices.csv`: pooled per-seed average confusion counts and seed counts.
- `window_metrics.csv`: seed-averaged per-window scores.
- `figures.html`: self-contained interactive performance, confidence-interval and window charts; use the camera button on each chart to export a PNG.
- `figure_metrics.png`, `figure_baseline_ci.png`, `figure_windows.png`: high-resolution PNG exports of those charts.
- `requirements-actual.txt`: installed package versions.
- Each `runs/paper_nvda_20261130_h{5,10,20}/` folder contains configuration, manifest, predictions, fit metrics, grid results and summaries.

From the project root, after restoring the recorded environment and checking the snapshot hash, reproduce a run and rebuild this report:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiment.py repeat paper_nvda_20261130_h5 --name paper_nvda_20261130_h5_repeat_2 --n-jobs 4
python results/paper_nvda_20261130/build_paper_results.py
```

Changing the repeat name avoids overwriting saved runs. Run the same command with `h10` and `h20` to repeat the other horizons.
