# Experiment 09 Probabilistic forecasting and time calibration

## Target and fitting

Forecast source clock number of archive session starts per hour. Fit Gradient Boosting regressors for P10, P50, and P90 for 1, 3, 6, and 24h respectively, using pinball loss. Only three preset gradient boosting configurations are compared for each quantile, and the lowest corresponding pinball is selected by the advance validation label. The original quantiles are truncated to non-negative rows and then reordered; the original and corrected values are saved. Squared Error Gradient Boosting point model uses exactly the same training and earlier validation calendars, selects parameters by validation MAE, and saves the original and non-negative versions of the point results.

The last 28 days of official verification are designated as the nominal window for calibration. The last 14 days of validation for R1–R3 are designated as calibration. Label release clearing rules are enforced for training, early validation, calibration, and test neighbor boundaries. The final model only fits released training with early validation, frozen before seeing the calibration label. Cross-site use of source site fitting and calibration and target site causal history, target site labels are used only for scoring.

The original interval is [P10,P90] after reordering. CQR uses the ceil(0.80(n+1))th order statistic of max(P10−y, y−P90). Use signed adjustment with low-end 0 truncation. If the interval is inverted, save the original upper end and repair the empty interval to the lower end single point. The number of official test repairs on the main site is 0. Main site official test original cross 75/27,064, corrected 0.

## Official test point results

The table below shows MAE/RMSE, full CSV including R² vs Bias, Demand Grouping Error and Original Point GB.

| Site | h | Constant Zero | Seasonal Naive | Pre-calibration point GB | P50 |
|---|---|---|---|---|---|
| Caltech full | 1 | 0.177949 / 0.565539 | 0.278155 / 0.712417 | 0.294287 / 0.573443 | 0.177949 / 0.565539 |
| Caltech full | 3 | 0.177949 / 0.565539 | 0.278155 / 0.712417 | 0.456896 / 0.910778 | 0.177949 / 0.565539 |
| Caltech full | 6 | 0.177949 / 0.565539 | 0.278155 / 0.712417 | 0.547463 / 0.953404 | 0.177949 / 0.565539 |
| Caltech full | 24 | 0.177949 / 0.565539 | 0.278155 / 0.712417 | 0.496785 / 0.866791 | 0.177949 / 0.565539 |
| JPL matched | 1 | 0.745492 / 1.664428 | 0.665386 / 1.388586 | 0.574733 / 1.023997 | 0.745492 / 1.664428 |
| JPL matched | 3 | 0.745492 / 1.664428 | 0.665386 / 1.388586 | 0.835217 / 1.766490 | 0.745492 / 1.664428 |
| JPL matched | 6 | 0.745492 / 1.664428 | 0.665386 / 1.388586 | 0.925203 / 1.813919 | 0.745492 / 1.664428 |
| JPL matched | 24 | 0.745492 / 1.664428 | 0.665386 / 1.388586 | 0.854712 / 1.266465 | 0.745492 / 1.664428 |

Primary same-site test P50 has zero lines at 27,064/27,064. A comparison of both constant zero and positive demand errors is required to explain the low MAE of P50. The upper bound of the interval still changes from hour to hour.

## Official test intervals and quantiles

| site | h | original coverage | CQR coverage | Raw width | CQR width | CQR interval fraction | zero coverage | positive coverage | zero width | Positive-count width | P10 pinball | P50 pinball | P90 pinball |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Caltech full | 1 | 93.76% | 93.76% | 0.936796 | 0.936796 | 1.414448 | 100.00% | 52.58% | 0.839445 | 1.579533 | 0.017795 | 0.088974 | 0.123650 |
| Caltech full | 3 | 95.03% | 95.03% | 1.302876 | 1.302876 | 1.744677 | 100.00% | 62.25% | 1.192975 | 2.028471 | 0.017795 | 0.088974 | 0.156673 |
| Caltech full | 6 | 95.48% | 95.48% | 1.345042 | 1.345042 | 1.852523 | 100.00% | 65.62% | 1.213708 | 2.212145 | 0.017795 | 0.088974 | 0.167457 |
| Caltech full | 24 | 93.91% | 93.91% | 1.209685 | 1.209685 | 1.631054 | 100.00% | 53.71% | 1.109857 | 1.868772 | 0.017795 | 0.088974 | 0.145311 |
| JPL matched | 1 | 92.99% | 92.99% | 1.897584 | 1.897584 | 2.465008 | 100.00% | 76.81% | 0.921685 | 4.152081 | 0.074549 | 0.372746 | 0.171952 |
| JPL matched | 3 | 96.25% | 96.25% | 3.497811 | 3.497811 | 3.809894 | 100.00% | 87.57% | 1.657483 | 7.749292 | 0.074549 | 0.372746 | 0.306440 |
| JPL matched | 6 | 94.00% | 94.00% | 3.646552 | 3.646552 | 4.229284 | 100.00% | 80.14% | 1.983589 | 7.488290 | 0.074549 | 0.372746 | 0.348379 |
| JPL matched | 24 | 95.86% | 95.86% | 2.698832 | 2.698832 | 3.145486 | 100.00% | 86.30% | 1.745351 | 4.901539 | 0.074549 | 0.372746 | 0.239999 |

Coverage is calculated inclusive of the endpoints, and the interval fraction is the width plus 10 times the endpoint leakage coverage distance. Discrete counts and large-mass zeros can push coverage beyond 80%, especially if the zeros always fall within the interval. Group coverage is a post hoc diagnostic, and neither training nor calibration weights use test groups.

## Adjustment amount and calibration

Main Fixed Window 0/8 Co-station – Calibration adjustment for span is non-zero. Of the total 44 settings, 0 adjustments are non-zero. When the adjustment is exactly zero, the CQR completely coincides with the original interval. Even if the calibration is strictly rank-based, intervals containing discrete zeros may continue to be over-covered, making it impossible to conclude that the positive group is well calibrated. Distinguish between classmates' calibration and test performance.

| Site | h | Calibration Hour | Rank | Adjustment | Original Coverage | CQR Coverage |
|---|---|---|---|---|---|---|
| Caltech full | 1 | 672 | 539 | 0.000000 | 95.39% | 95.39% |
| Caltech full | 3 | 670 | 537 | 0.000000 | 96.12% | 96.12% |
| Caltech full | 6 | 667 | 535 | 0.000000 | 95.20% | 95.20% |
| Caltech full | 24 | 649 | 520 | 0.000000 | 95.07% | 95.07% |
| JPL matched | 1 | 672 | 539 | 0.000000 | 95.68% | 95.68% |
| JPL matched | 3 | 670 | 537 | 0.000000 | 98.36% | 98.36% |
| JPL matched | 6 | 667 | 535 | 0.000000 | 96.70% | 96.70% |
| JPL matched | 24 | 649 | 520 | 0.000000 | 97.23% | 97.23% |

## Rolling windows

| Window | Site | Calibrate CQR Coverage | Test Original Coverage | Test CQR Coverage | Test CQR Width |
|---|---|---|---|---|---|
| R1 | Caltech full | 93.75%–99.09% | 90.28%–93.25% | 90.28%–93.25% | 2.384–2.851 |
| R1 | JPL matched | 91.69%–93.66% | 89.09%–90.48% | 89.09%–90.48% | 3.576–4.528 |
| R2 | Caltech full | 90.48%–94.25% | 92.66%–94.44% | 92.66%–94.44% | 2.364–2.685 |
| R2 | JPL matched | 88.82%–91.07% | 91.87%–93.65% | 91.87%–93.65% | 3.106–4.370 |
| R3 | Caltech full | 96.43%–99.40% | 98.12%–99.70% | 98.12%–99.70% | 1.012–2.417 |
| R3 | JPL matched | 97.32%–97.90% | 97.62%–99.70% | 97.62%–99.70% | 1.103–4.163 |

24h vs. 168h blocks are averaged using 2500 moving blocks. Interval pairs were sampled in pairs from the same hour and block, and the coverage, width, and interval scores and their CQR minus raw differences were estimated respectively. The bootstrap intervals reflect correlation and sampling uncertainty within the window, and hourly dependence and site/time drift limit commutability. This research report experiences coverage.

| Official 1h | Block length | 95% CI for CQR coverage | 95% CI for CQR width |
|---|---|---|---|
| Caltech full | 168 | [92.67%, 95.03%] | [0.716423, 1.133508] |
| Caltech full | 24 | [92.91%, 94.53%] | [0.845547, 1.027243] |
| JPL matched | 168 | [92.14%, 93.91%] | [1.786237, 1.998298] |
| JPL matched | 24 | [92.14%, 93.88%] | [1.737656, 2.048121] |

## Exploratory cross-site

| Direction | h | Source-calibrated coverage | Match same-site coverage | Coverage difference | Source calibration width | Match width |
|---|---|---|---|---|---|---|
| Caltech → JPL | 1 | 93.59% | 92.99% | +0.59 pp | 1.981760 | 1.897584 |
| Caltech → JPL | 3 | 90.69% | 96.25% | -5.56 pp | 2.207758 | 3.497811 |
| Caltech → JPL | 6 | 91.78% | 94.00% | -2.22 pp | 2.344266 | 3.646552 |
| Caltech → JPL | 24 | 91.40% | 95.86% | -4.46 pp | 2.156316 | 2.698832 |
| JPL → Caltech | 1 | 92.20% | 93.70% | -1.51 pp | 0.791407 | 0.977057 |
| JPL → Caltech | 3 | 95.65% | 94.56% | +1.09 pp | 2.664524 | 1.142588 |
| JPL → Caltech | 6 | 96.10% | 95.74% | +0.35 pp | 3.158485 | 1.331332 |
| JPL → Caltech | 24 | 96.72% | 94.18% | +2.54 pp | 2.826365 | 1.201923 |

Comparable scenarios share official test time points. Source calibration cross-site results reflect interval transfer when target history is available. Coverage from homologous calibrations cannot be extrapolated to another station on the basis of nominal levels alone.

## Reproduction and scope

`experiments/09_probabilistic_forecasting/run_probabilistic_forecasting.py --verify` retrains and replaces the scoring-specific test labels in the clean process. Independently `verify_experiment.py` checks prediction keys, quantile constraints, selection parameters, calibration ranks, intervals and resampling metrics. The input is an hourly schedule via the original data contract. Time zones and actual operational coverage are unknown. Predicting continuous quantiles of integer counts can be understood as endpoint estimates, and the relative granularity of the interval and the sample distribution should be examined together.
