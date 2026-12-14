# Caltech multi-horizon charging session-start forecasting

## Experimental definition

The target is the number of session starts recorded per hour within the source clock. Let t be the starting point of the last completed hour and issue a forecast of y(t+h) at t+1h. Each h is trained separately using hourly rolling starting points and direct predictions. Using the same set of 34 columns, 4 columns of demand history anchored at t and 30 columns of calendar characteristics determined by the target hour t+h. Seasonal Naive takes y(t+h−24). The test period has been completed and real observations are available for subsequent starting points.

Reuse Phase 3 boundaries and automated verification. Filter by target hour, eliminate samples involving incomplete boundary hours, and retain the zero values and peak values of the original view. Each model trains candidates on the same initial training session, using only the untruncated validation MAE parameters. The parameters are re-selected for each advance, and the official 1h 8 Ridge alpha, 8 groups of RF and 8 groups of GB settings are used. Configuration contains original 1h preferences and fixed seed 42. The final three models were refitted with the same training and validation timestamps, and Ridge normalization was also refitted. The test label is not used for fitting or selection.

| h | Initial training | Validation | Final fit | Test | First test release time | Boundary culling Training/validation |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 15,790 | 3,385 | 19,175 | 3,383 | 2020-07-15 00:00:00 | 0 / 0 |
| 3 | 15,786 | 3,383 | 19,169 | 3,383 | 2020-07-14 22:00:00 | 2 / 2 |
| 6 | 15,780 | 3,380 | 19,160 | 3,383 | 2020-07-14 19:00:00 | 5 / 5 |
| 24 | 15,744 | 3,362 | 19,106 | 3,383 | 2020-07-14 01:00:00 | 23 / 23 |

The test target range is 2020-07-15 00:00 to 2020-12-02 22:00. After key-by-key verification, the target hours selected for each lead time are exactly the same. Please see the segmentation table for timestamp hashing, historical boundary elimination and warm-up quantity. The row-by-row maximum predicted absolute difference for the formal 1h results is 0, and the indicators, candidate selection, and final fitting timestamps all pass the reference check.

## Original predictions and model rankings

| h | Model | MAE | RMSE | R² |
|---:|---|---:|---:|---:|
| 1 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 |
| 1 | Ridge | 0.543987 | 0.814958 | -1.304751 |
| 1 | Random Forest | 0.299418 | 0.569884 | -0.127006 |
| 1 | Gradient Boosting | 0.294247 | 0.568010 | -0.119604 |
| 3 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 |
| 3 | Ridge | 0.824737 | 1.246749 | -4.394001 |
| 3 | Random Forest | 0.390595 | 0.841813 | -1.459144 |
| 3 | Gradient Boosting | 0.403004 | 0.772396 | -1.070299 |
| 6 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 |
| 6 | Ridge | 0.926026 | 1.344622 | -5.274132 |
| 6 | Random Forest | 0.417097 | 0.897348 | -1.794314 |
| 6 | Gradient Boosting | 0.480471 | 0.881842 | -1.698576 |
| 24 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 |
| 24 | Ridge | 0.795967 | 1.120351 | -3.355734 |
| 24 | Random Forest | 0.459774 | 0.771447 | -1.065213 |
| 24 | Gradient Boosting | 0.495178 | 0.817273 | -1.317861 |

| h | Raw MAE lowest | Raw RMSE lowest | With truncated MAE lowest | With truncated RMSE lowest |
|---:|---|---|---|---|
| 1 | Seasonal Naive (0.278155) | Gradient Boosting (0.568010) | Seasonal Naive | Gradient Boosting Clipped |
| 3 | Seasonal Naive (0.278155) | Seasonal Naive (0.712417) | Seasonal Naive | Seasonal Naive |
| 6 | Seasonal Naive (0.278155) | Seasonal Naive (0.712417) | Seasonal Naive | Seasonal Naive |
| 24 | Seasonal Naive (0.278155) | Seasonal Naive (0.712417) | Seasonal Naive | Seasonal Naive |

- The MAE of **Seasonal Naive** is 0.2782 → 0.2782 → 0.2782 → 0.2782, and the RMSE is 0.7124 → 0.7124 → 0.7124 → 0.7124.
- The MAE of **Ridge** is 0.5440 → 0.8247 → 0.9260 → 0.7960, and the RMSE is 0.8150 → 1.2467 → 1.3446 → 1.1204.
- The MAE of **Random Forest** is 0.2994 → 0.3906 → 0.4171 → 0.4598, and the RMSE is 0.5699 → 0.8418 → 0.8973 → 0.7714.
- The MAE of **Gradient Boosting** is 0.2942 → 0.4030 → 0.4805 → 0.4952, and the RMSE is 0.5680 → 0.7724 → 0.8818 → 0.8173.

The reference for Seasonal Naive is always the observation 24 hours before the target hour. For the same target hour, this reference value is the same for different leads and is available at each release time. Therefore its error curve remains flat. The short-term history of the learned model and the target distance change with h, and the candidate selection and available training samples also change with h.

- Random Forest's original MAE is lower than original Ridge's lead times of 1, 3, 6, 24 hours.
- The raw RMSE of Random Forest is lower than the lead of raw Ridge at 1, 3, 6, 24 hours.
- The original MAE of Gradient Boosting is lower than the advance of original Ridge at 1, 3, 6, 24 hours.
- Gradient Boosting's original RMSE is lower than original Ridge's lead at 1, 3, 6, 24 hours.

The following table subtracts the original Random Forest error from the original Gradient Boosting error. Negative values indicate lower Gradient Boosting, allowing a direct check to see whether its 1h advantage persists at longer lead times.

| h | GB − RF MAE | GB − RF RMSE |
|---:|---:|---:|
| 1 | -0.005171 | -0.001874 |
| 3 | +0.012408 | -0.069417 |
| 6 | +0.063374 | -0.015506 |
| 24 | +0.035404 | +0.045826 |

The zero point of R² is referenced to the actual mean of the test window, and a negative value indicates that the squared error is higher than this reference. This reference mean is used to define the metric and is not a deployable test period prediction rule.

## Zero counts, positive counts, and clipping

Slices are defined based on post-measurement targets and are only used to explain errors. The table below shows the sample proportions and slice winners for the original model. The full MAE, RMSE, number of samples, and proportions for each model are at `horizon_error_breakdown.csv`, including applicable truncated variants.

| h | subset | hours | proportion | lowest raw MAE | lowest raw RMSE |
|---:|---|---:|---:|---|---|
| 1 | zero | 2,938 | 86.85% | Seasonal Naive (0.147720) | Gradient Boosting (0.355937) |
| 1 | positive | 445 | 13.15% | Ridge (0.912838) | Ridge (1.238020) |
| 3 | zero | 2,938 | 86.85% | Seasonal Naive (0.147720) | Seasonal Naive (0.525717) |
| 3 | positive | 445 | 13.15% | Ridge (0.917280) | Ridge (1.338248) |
| 6 | zero | 2,938 | 86.85% | Seasonal Naive (0.147720) | Seasonal Naive (0.525717) |
| 6 | positive | 445 | 13.15% | Ridge (0.947829) | Ridge (1.359910) |
| 24 | zero | 2,938 | 86.85% | Seasonal Naive (0.147720) | Seasonal Naive (0.525717) |
| 24 | positive | 445 | 13.15% | Random Forest (0.866624) | Random Forest (1.198891) |

All leads match the same set of actual values and therefore have the same proportion of zero values. The overall MAE is the hourly weighted average of the two subset MAEs, and the overall RMSE is the weighted square root of the grouped squared errors. When the proportion of zero values is high, the zero value error has a greater weight on the overall MAE ranking. Large errors with positive values can still significantly affect the RMSE.

| h | model | negative test prediction before truncation | after truncation − raw MAE | after truncation − raw RMSE |
|---:|---|---:|---:|---:|
| 1 | Ridge | 1,202 | -0.079026 | -0.022656 |
| 1 | Gradient Boosting | 172 | -0.001184 | -0.000075 |
| 3 | Ridge | 568 | -0.046980 | -0.010413 |
| 3 | Gradient Boosting | 973 | -0.019252 | -0.002430 |
| 6 | Ridge | 542 | -0.054805 | -0.012967 |
| 6 | Gradient Boosting | 752 | -0.021756 | -0.002613 |
| 24 | Ridge | 1,065 | -0.147292 | -0.058760 |
| 24 | Gradient Boosting | 497 | -0.018741 | -0.004170 |

For non-negative measured values, truncating the negative predictions to zero reduces the absolute and squared errors at that point. Only models and leads for negative validation or test predictions are listed in the table. The row-by-row raw predictions of the Random Forest are also saved to check the number of negative values. The truncation rule is fixed and does not participate in the selection.

## Model selection and fitting windows

| h | Model | Selected parameters | Final fitting timestamp SHA-256 prefix |
|---:|---|---|---|
| 1 | Ridge | alpha=3000.0 | c5bcf9e26172 |
| 1 | Random Forest | max_depth=10、max_features=0.75、min_samples_leaf=6、min_samples_split=12、n_estimators=160 | c5bcf9e26172 |
| 1 | Gradient Boosting | learning_rate=0.05、max_depth=3、min_samples_leaf=6、min_samples_split=12、n_estimators=160、subsample=1.0 | c5bcf9e26172 |
| 3 | Ridge | alpha=10000.0 | 0e8fafec5974 |
| 3 | Random Forest | max_depth=12、max_features=1.0、min_samples_leaf=4、min_samples_split=8、n_estimators=160 | 0e8fafec5974 |
| 3 | Gradient Boosting | learning_rate=0.05、max_depth=4、min_samples_leaf=6、min_samples_split=12、n_estimators=160、subsample=0.85 | 0e8fafec5974 |
| 6 | Ridge | alpha=10000.0 | eff4841cf94e |
| 6 | Random Forest | max_depth=None、max_features=0.5、min_samples_leaf=2、min_samples_split=4、n_estimators=160 | eff4841cf94e |
| 6 | Gradient Boosting | learning_rate=0.05、max_depth=4、min_samples_leaf=6、min_samples_split=12、n_estimators=160、subsample=0.85 | eff4841cf94e |
| 24 | Ridge | alpha=3000.0 | 83edffdc67f9 |
| 24 | Random Forest | max_depth=6、max_features=0.75、min_samples_leaf=16、min_samples_split=24、n_estimators=120 | 83edffdc67f9 |
| 24 | Gradient Boosting | learning_rate=0.05、max_depth=2、min_samples_leaf=8、min_samples_split=16、n_estimators=150、subsample=0.8 | 83edffdc67f9 |

| h | Model | Selected candidate training MAE | Selected candidate validation MAE | Validation MAE of candidate with lowest training error |
|---:|---|---:|---:|---:|
| 1 | Ridge | 1.206281 | 0.660019 | 0.675247 |
| 1 | Random Forest | 0.971711 | 0.356619 | 0.442929 |
| 1 | Gradient Boosting | 1.056999 | 0.316020 | 0.355785 |
| 3 | Ridge | 1.521421 | 1.086448 | 1.239249 |
| 3 | Random Forest | 0.980300 | 0.445309 | 0.556668 |
| 3 | Gradient Boosting | 1.096237 | 0.550433 | 0.550433 |
| 6 | Ridge | 1.552937 | 1.212669 | 1.332933 |
| 6 | Random Forest | 0.748727 | 0.563496 | 0.563496 |
| 6 | Gradient Boosting | 1.146465 | 0.749528 | 0.749528 |
| 24 | Ridge | 1.363682 | 0.970932 | 1.023430 |
| 24 | Random Forest | 1.194439 | 0.605423 | 0.867678 |
| 24 | Gradient Boosting | 1.212088 | 0.689926 | 0.722671 |

If the candidate for the minimum training error is different from the candidate for the minimum verification error, it means that further reducing the in-sample error does not bring the same later benefits. The demand distributions for training, validation, and testing are different, and formal testing uses training plus validation refitting. The absolute error gap cannot be attributed to overfitting alone. The indicator covers only one test window at a site and does not provide uncertainty estimates across sites or periods. Neither the archive coverage status nor the time zone is known, a value of zero means no new sessions were logged, and the results rely on the assumption that the full hour count is available in time for publication.

## Reproduction

Dependencies continue to use the official one-hour version, and the running environment is Python 3.12.10, scikit-learn 1.8.0, pandas 3.0.2, NumPy 2.4.4, and Matplotlib 3.10.8.

```powershell
python -B experiments/04_multi_horizon/run_multi_horizon.py --verify
```

All charts are redrawn based on the predictions and statistics of the placement at this stage. In order to retain the existing one-hour pictures, the 10 pictures are placed in `results/figures/multi_horizon/`. Trend, model comparison, and grouped error plots show the four original models, and day-by-day actual vs. forecast plots also indicate the applicable truncated forecasts. The vertical axes of the two sub-graphs of the grouped chart are independent, and the value size is based on the coordinate axis and CSV. Experimental scope limited to Caltech.
