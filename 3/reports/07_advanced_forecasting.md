# Experiment 07 Hurdle and Seasonal Residual Learning of Charging Demand

## Problems and methods

Previously, Seasonal Naive's MAE was strong, with a high proportion of zero recorded hours, and model rankings were different when grouped by zero values and positive values. Hurdle estimates the occurrence probability p(x)=P(y>0|x) and the conditional mean μ(x) on the positive target respectively, and the original prediction is p(x)×μ(x). Occurrence classification uses the full range of available labels, and conditional count regression uses only positive labels. 3 classifiers and 3 conditional count models form 9 pairs of candidates, and the verification output of the candidate components is reused to avoid repeated fitting on a combination-by-combination basis. Raw output of the conditional quantity model for diagnostics. The main Hurdle prediction takes max(0,prediction) for the final product.

Seasonal residual learning is based on y(t+h−24) with Seasonal Naive. The training labels are the available ground truth minus the seasonal prediction for that sample. Ridge, Random Forest, and Gradient Boosting estimate signed residuals for each candidate. During inference, the prediction residuals are added back to the baseline, and the original and final clipped versions are saved separately. The residuals themselves remain signed. Both methods continue to use the existing 34 features and direct rolling starting points.

## Experimental controls

07A Use the official complete history of Caltech to split the same site and pass the stage verification first. 07B Use JPL's official common window. The candidate structures and parameter grids were fixed before Caltech, and JPL and cross-site reselected parameters based on the validation sets of their respective training stations. 07C uses bidirectional transfer and also fits a common window Caltech same-site comparison to match the training history length. All windows checked with official training, validation, final fit and test hashes. Each candidate is selected based on the original validation MAE only, and finally the released training and validation rows are fit from scratch. There are no category thresholds or grouped test parameters. A fixed threshold of 0.5 is used only for categorical metrics.

The targets are all from 2020-07-15 00:00 to 2020-12-02 22:00 of the original source clock, a total of 3,383 hours. Cross-site training only starts from the source-site labels, and after freezing uses the history available at the target site at that time. It is a transfer that uses target history. The official benchmark reads key-by-key from historical forecast files and recalculates indicators, without copying the original forecast files or updating old results. Partial candidate random forests are fitted in parallel, and serial prediction ensures consistent summation order.

## Main results

The first three scores are listed as MAE/RMSE. The new method column uses the final non-negative version, and the optimal column includes the original and existing clipped versions of each official model.

| Settings | h | Seasonal Naive | Hurdle | Seasonal Residual | Minimum MAE | Minimum RMSE |
|---|---:|---|---|---|---|---|
| Caltech · full | 1 | 0.2782 / 0.7124 | 0.2870 / 0.5546 | 0.3178 / 0.5627 | Seasonal Naive (0.2782) | Hurdle Clipped (0.5546) |
| Caltech · full | 3 | 0.2782 / 0.7124 | 0.3727 / 0.7445 | 0.3842 / 0.8489 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| Caltech · full | 6 | 0.2782 / 0.7124 | 0.4413 / 0.7800 | 0.4661 / 0.7560 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| Caltech · full | 24 | 0.2782 / 0.7124 | 0.3539 / 0.6651 | 0.4867 / 0.7735 | Seasonal Naive (0.2782) | Hurdle Clipped (0.6651) |
| JPL · matched | 1 | 0.6654 / 1.3886 | 0.5687 / 1.0993 | 0.5614 / 1.0393 | Seasonal Residual Truncation (0.5614) | Random Forest (1.0200) |
| JPL · matched | 3 | 0.6654 / 1.3886 | 0.6160 / 1.2729 | 0.7762 / 1.3160 | Hurdle (0.6160) | Hurdle (1.2729) |
| JPL · matched | 6 | 0.6654 / 1.3886 | 0.6418 / 1.3267 | 0.7829 / 1.3192 | Random Forest (0.6304) | Seasonal Residual Truncation (1.3192) |
| JPL · matched | 24 | 0.6654 / 1.3886 | 0.6989 / 1.1731 | 0.8242 / 1.2616 | Random Forest (0.6502) | Hurdle (1.1731) |
| Caltech · matched | 1 | 0.2782 / 0.7124 | 0.2949 / 0.5558 | 0.3050 / 0.5628 | Seasonal Naive (0.2782) | Hurdle (0.5558) |
| Caltech · matched | 3 | 0.2782 / 0.7124 | 0.3764 / 0.7610 | 0.3791 / 0.8613 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| Caltech · matched | 6 | 0.2782 / 0.7124 | 0.4166 / 0.7559 | 0.4282 / 0.9451 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| Caltech · matched | 24 | 0.2782 / 0.7124 | 0.3644 / 0.6604 | 0.4760 / 0.7056 | Seasonal Naive (0.2782) | Hurdle Clipped (0.6604) |
| Caltech → JPL | 1 | 0.6654 / 1.3886 | 0.5980 / 1.0662 | 0.6136 / 1.1129 | Hurdle (0.5980) | Hurdle (1.0662) |
| Caltech → JPL | 3 | 0.6654 / 1.3886 | 0.8968 / 1.6709 | 0.8288 / 1.7061 | Seasonal Naive (0.6654) | Seasonal Naive (1.3886) |
| Caltech → JPL | 6 | 0.6654 / 1.3886 | 0.7992 / 1.4700 | 0.7996 / 1.6001 | Seasonal Naive (0.6654) | Seasonal Naive (1.3886) |
| Caltech → JPL | 24 | 0.6654 / 1.3886 | 0.7275 / 1.2728 | 0.7356 / 1.2255 | Seasonal Naive (0.6654) | Seasonal Residual Clipped (1.2255) |
| JPL → Caltech | 1 | 0.2782 / 0.7124 | 0.3350 / 0.5805 | 0.3424 / 0.6254 | Seasonal Naive (0.2782) | Hurdle (0.5805) |
| JPL → Caltech | 3 | 0.2782 / 0.7124 | 0.7613 / 1.7182 | 0.5894 / 0.8550 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| JPL → Caltech | 6 | 0.2782 / 0.7124 | 0.7839 / 1.9017 | 0.6052 / 0.8658 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| JPL → Caltech | 24 | 0.2782 / 0.7124 | 0.8570 / 1.6347 | 0.7764 / 1.0125 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |

The following table counts the number of spans each method improves on Seasonal Naive. The grouping of positive and zero values is a post hoc diagnostic.

| Settings | New Method | Overall MAE | Overall RMSE | Zero MAE | Positive-count MAE |
|---|---|---:|---:|---:|---:|
| Caltech · full | Hurdle | 0/4 | 2/4 | 0/4 | 4/4 |
| Caltech · full | Seasonal Residual | 0/4 | 1/4 | 0/4 | 4/4 |
| JPL · matched | Hurdle | 3/4 | 4/4 | 3/4 | 4/4 |
| JPL · matched | Seasonal Residual | 1/4 | 4/4 | 0/4 | 4/4 |
| Caltech · matched | Hurdle | 0/4 | 2/4 | 0/4 | 4/4 |
| Caltech · matched | Seasonal Residual | 0/4 | 2/4 | 0/4 | 3/4 |
| Caltech → JPL | Hurdle | 1/4 | 2/4 | 0/4 | 2/4 |
| Caltech → JPL | Seasonal Residual | 1/4 | 2/4 | 0/4 | 2/4 |
| JPL → Caltech | Hurdle | 0/4 | 1/4 | 0/4 | 2/4 |
| JPL → Caltech | Seasonal Residual | 0/4 | 1/4 | 0/4 | 4/4 |

Zero and positive rankings should be interpreted separately. The probability of occurrence multiplied by the positive conditional mean is the expectation prediction. When zero values are frequent, even if the probability of occurrence is accurate, the non-zero expectation may increase the absolute error when the zero value is small. The absolute error of seasonal residuals sometimes becomes larger. The clipped version has a maximum worsening hour share of 85.25% (Caltech · full, 24h), which is compared on an hourly basis to the same season baseline. The residual table also records MAE, RMSE, and absolute deviation improvements, with positive values representing improvement.

## Hurdle occurrence and quantity diagnosis

Categorical reporting is separate from conditional count regression. PR-AUC is the trapezoidal integral, and the CSV also records the average precision AP. The last column evaluates the raw condition quantity μ at true positive demand hours, the overall Hurdle error for these hours is also shown in the grouping table. The calibration plot shows non-empty equal-width probability bins, and the observed frequencies within the bins are used to describe the calibration.

| Settings | h | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Number of conditions MAE / RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Caltech · full | 1 | 0.3261 | 0.0337 | 0.0611 | 0.7314 | 0.2654 | 0.1078 | 0.8158 / 1.1659 |
| Caltech · full | 3 | 0.2471 | 0.0472 | 0.0792 | 0.7005 | 0.2274 | 0.1140 | 0.8472 / 1.3583 |
| Caltech · full | 6 | 0.2442 | 0.1191 | 0.1601 | 0.7159 | 0.2235 | 0.1209 | 1.0195 / 1.5445 |
| Caltech · full | 24 | 0.3472 | 0.2067 | 0.2592 | 0.7112 | 0.2667 | 0.1174 | 1.2091 / 1.6306 |
| JPL · matched | 1 | 0.8013 | 0.4736 | 0.5953 | 0.9004 | 0.7879 | 0.1237 | 1.1847 / 1.6955 |
| JPL · matched | 3 | 0.7954 | 0.5744 | 0.6670 | 0.9033 | 0.7863 | 0.1182 | 1.6100 / 2.8831 |
| JPL · matched | 6 | 0.7665 | 0.4883 | 0.5965 | 0.8824 | 0.7460 | 0.1306 | 1.6938 / 2.9864 |
| JPL · matched | 24 | 0.8272 | 0.5900 | 0.6887 | 0.8958 | 0.8019 | 0.1202 | 1.6165 / 2.8704 |
| Caltech · matched | 1 | 0.3023 | 0.0292 | 0.0533 | 0.7329 | 0.2649 | 0.1077 | 0.8358 / 1.1423 |
| Caltech · matched | 3 | 0.2289 | 0.0427 | 0.0720 | 0.7015 | 0.2262 | 0.1143 | 0.8348 / 1.3515 |
| Caltech · matched | 6 | 0.2339 | 0.0899 | 0.1299 | 0.7179 | 0.2263 | 0.1175 | 1.0487 / 1.5771 |
| Caltech · matched | 24 | 0.3477 | 0.2000 | 0.2539 | 0.7097 | 0.2687 | 0.1169 | 1.1644 / 1.5161 |
| Caltech → JPL | 1 | 0.7626 | 0.7573 | 0.7599 | 0.9049 | 0.8326 | 0.1086 | 1.2292 / 1.6486 |
| Caltech → JPL | 3 | 0.6753 | 0.6106 | 0.6413 | 0.8135 | 0.7036 | 0.1504 | 2.1644 / 3.0514 |
| Caltech → JPL | 6 | 0.6729 | 0.5656 | 0.6146 | 0.7895 | 0.6467 | 0.1650 | 1.8395 / 2.5955 |
| Caltech → JPL | 24 | 0.6359 | 0.6477 | 0.6418 | 0.7768 | 0.7089 | 0.1629 | 1.4804 / 1.9150 |
| JPL → Caltech | 1 | 0.2222 | 0.0180 | 0.0333 | 0.6666 | 0.2062 | 0.1171 | 0.6365 / 0.8794 |
| JPL → Caltech | 3 | 0.1832 | 0.1124 | 0.1393 | 0.6489 | 0.1817 | 0.1354 | 1.6560 / 3.8057 |
| JPL → Caltech | 6 | 0.1423 | 0.0854 | 0.1067 | 0.6444 | 0.1769 | 0.1327 | 1.6467 / 3.6901 |
| JPL → Caltech | 24 | 0.3136 | 0.1663 | 0.2173 | 0.6765 | 0.2381 | 0.1265 | 1.9631 / 3.9916 |

## Two transfer directions

The transfer difference is the cross-site test error minus the same-site matching error at the same target station. The brackets are the relative difference percentages. The table is a clipped version of the new method, and the CSV retains the original version and official comparison of the same definition. Comparisons are only interpreted if the targets are identical.

| direction | h | method | MAE difference | RMSE difference |
|---|---:|---|---:|---:|
| Caltech → JPL | 1 | Hurdle | +0.029352 (+5.16%) | -0.033087 (-3.01%) |
| Caltech → JPL | 1 | Seasonal Residual | +0.052169 (+9.29%) | +0.073519 (+7.07%) |
| Caltech → JPL | 3 | Hurdle | +0.280868 (+45.60%) | +0.397994 (+31.27%) |
| Caltech → JPL | 3 | Seasonal Residual | +0.052657 (+6.78%) | +0.390122 (+29.64%) |
| Caltech → JPL | 6 | Hurdle | +0.157405 (+24.53%) | +0.143275 (+10.80%) |
| Caltech → JPL | 6 | Seasonal Residual | +0.016617 (+2.12%) | +0.280918 (+21.29%) |
| Caltech → JPL | 24 | Hurdle | +0.028604 (+4.09%) | +0.099687 (+8.50%) |
| Caltech → JPL | 24 | Seasonal Residual | -0.088639 (-10.75%) | -0.036163 (-2.87%) |
| JPL → Caltech | 1 | Hurdle | +0.040136 (+13.61%) | +0.024692 (+4.44%) |
| JPL → Caltech | 1 | Seasonal Residual | +0.037473 (+12.29%) | +0.062661 (+11.13%) |
| JPL → Caltech | 3 | Hurdle | +0.384863 (+102.25%) | +0.957188 (+125.78%) |
| JPL → Caltech | 3 | Seasonal Residual | +0.210309 (+55.48%) | -0.006293 (-0.73%) |
| JPL → Caltech | 6 | Hurdle | +0.367316 (+88.18%) | +1.145719 (+151.56%) |
| JPL → Caltech | 6 | Seasonal Residual | +0.176952 (+41.32%) | -0.079221 (-8.38%) |
| JPL → Caltech | 24 | Hurdle | +0.492598 (+135.19%) | +0.974312 (+147.53%) |
| JPL → Caltech | 24 | Seasonal Residual | +0.300389 (+63.11%) | +0.306871 (+43.49%) |

## Hyperparameters and fitting verification

| Settings | h | Method | Final full fit | Selected parameters | Verify original MAE |
|---|---:|---|---:|---|---:|
| Caltech · full | 1 | Hurdle | 19,175 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.321958 |
| Caltech · full | 1 | Seasonal Residual | 19,175 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.386566 |
| Caltech · full | 3 | Hurdle | 19,169 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.516539 |
| Caltech · full | 3 | Seasonal Residual | 19,169 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.477802 |
| Caltech · full | 6 | Hurdle | 19,160 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.704081 |
| Caltech · full | 6 | Seasonal Residual | 19,160 | `{"alpha": 10000.0, "family": "ridge"}` | 0.588070 |
| Caltech · full | 24 | Hurdle | 19,106 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.439738 |
| Caltech · full | 24 | Seasonal Residual | 19,106 | `{"family": "boosting", "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 6, "n_estimators": 160}` | 0.601212 |
| JPL · matched | 1 | Hurdle | 15,322 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.519601 |
| JPL · matched | 1 | Seasonal Residual | 15,322 | `{"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}` | 0.485491 |
| JPL · matched | 3 | Hurdle | 15,316 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.896727 |
| JPL · matched | 3 | Seasonal Residual | 15,316 | `{"alpha": 10000.0, "family": "ridge"}` | 0.908693 |
| JPL · matched | 6 | Hurdle | 15,307 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.870195 |
| JPL · matched | 6 | Seasonal Residual | 15,307 | `{"alpha": 10000.0, "family": "ridge"}` | 0.914687 |
| JPL · matched | 24 | Hurdle | 15,253 | `{"classifier": {"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.980914 |
| JPL · matched | 24 | Seasonal Residual | 15,253 | `{"alpha": 10000.0, "family": "ridge"}` | 1.016623 |
| Caltech · matched | 1 | Hurdle | 15,322 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.333435 |
| Caltech · matched | 1 | Seasonal Residual | 15,322 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.378892 |
| Caltech · matched | 3 | Hurdle | 15,316 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.517926 |
| Caltech · matched | 3 | Seasonal Residual | 15,316 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.453055 |
| Caltech · matched | 6 | Hurdle | 15,307 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.739531 |
| Caltech · matched | 6 | Seasonal Residual | 15,307 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.547651 |
| Caltech · matched | 24 | Hurdle | 15,253 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.451478 |
| Caltech · matched | 24 | Seasonal Residual | 15,253 | `{"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}` | 0.579208 |
| Caltech → JPL | 1 | Hurdle | 15,322 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.333435 |
| Caltech → JPL | 1 | Seasonal Residual | 15,322 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.378892 |
| Caltech → JPL | 3 | Hurdle | 15,316 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.517926 |
| Caltech → JPL | 3 | Seasonal Residual | 15,316 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.453055 |
| Caltech → JPL | 6 | Hurdle | 15,307 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.739531 |
| Caltech → JPL | 6 | Seasonal Residual | 15,307 | `{"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 160}` | 0.547651 |
| Caltech → JPL | 24 | Hurdle | 15,253 | `{"classifier": {"family": "forest", "max_depth": 8, "max_features": 0.75, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"alpha": 1000.0, "family": "ridge"}}` | 0.451478 |
| Caltech → JPL | 24 | Seasonal Residual | 15,253 | `{"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}` | 0.579208 |
| JPL → Caltech | 1 | Hurdle | 15,322 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.519601 |
| JPL → Caltech | 1 | Seasonal Residual | 15,322 | `{"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}` | 0.485491 |
| JPL → Caltech | 3 | Hurdle | 15,316 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.896727 |
| JPL → Caltech | 3 | Seasonal Residual | 15,316 | `{"alpha": 10000.0, "family": "ridge"}` | 0.908693 |
| JPL → Caltech | 6 | Hurdle | 15,307 | `{"classifier": {"C": 0.5, "family": "logistic"}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.870195 |
| JPL → Caltech | 6 | Seasonal Residual | 15,307 | `{"alpha": 10000.0, "family": "ridge"}` | 0.914687 |
| JPL → Caltech | 24 | Hurdle | 15,253 | `{"classifier": {"family": "boosting", "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 8, "n_estimators": 120}, "magnitude": {"family": "forest", "max_depth": 10, "max_features": 0.75, "min_samples_leaf": 6, "n_estimators": 120}}` | 0.980914 |
| JPL → Caltech | 24 | Seasonal Residual | 15,253 | `{"alpha": 10000.0, "family": "ridge"}` | 1.016623 |

The number of training and final fitted samples and timestamp hashes of the quantitative model are saved in single columns, and the residual target retains the sign and saves the sequential hash. Each model's actual predictions are tested against future observational perturbations. Standalone scripts reconstruct forecast formulas, indicators, candidate winners and official fitting keys. The a priori protection list covers existing files from Stage 2 and Stage 3. The two component tables are connected to the main forecast table using case, horizon_hours, partition, and target_hour to avoid duplicating actual hourly values.

## Complete metrics

| Settings | h | Model | MAE | RMSE | R² | Bias | Zero MAE | Positive-count MAE | Zero RMSE | Positive RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Caltech · full | 1 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · full | 1 | Ridge | 0.543987 | 0.814958 | -1.304751 | +0.189387 | 0.488119 | 0.912838 | 0.729798 | 1.238020 |
| Caltech · full | 1 | Ridge truncation | 0.464961 | 0.792302 | -1.178387 | +0.268412 | 0.400639 | 0.889630 | 0.707636 | 1.210863 |
| Caltech · full | 1 | Random Forest | 0.299418 | 0.569884 | -0.127006 | +0.039517 | 0.194381 | 0.992902 | 0.355962 | 1.277655 |
| Caltech · full | 1 | Gradient Boosting | 0.294247 | 0.568010 | -0.119604 | +0.042199 | 0.192087 | 0.968736 | 0.355937 | 1.271339 |
| Caltech · full | 1 | Gradient Boosting truncation | 0.293063 | 0.567935 | -0.119308 | +0.043383 | 0.190742 | 0.968614 | 0.355868 | 1.271212 |
| Caltech · full | 1 | Hurdle | 0.287098 | 0.554614 | -0.067418 | +0.028214 | 0.179896 | 0.994870 | 0.318084 | 1.292449 |
| Caltech · full | 1 | Seasonal Residual | 0.317773 | 0.562724 | -0.098863 | +0.065757 | 0.219348 | 0.967601 | 0.352266 | 1.260171 |
| Caltech · full | 1 | Hurdle truncation | 0.287023 | 0.554606 | -0.067387 | +0.028289 | 0.179814 | 0.994839 | 0.318083 | 1.292425 |
| Caltech · full | 1 | Seasonal Residual clipped | 0.317773 | 0.562724 | -0.098863 | +0.065757 | 0.219348 | 0.967601 | 0.352266 | 1.260171 |
| Caltech · full | 3 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · full | 3 | Ridge | 0.824737 | 1.246749 | -4.394001 | +0.591402 | 0.810720 | 0.917280 | 1.232298 | 1.338248 |
| Caltech · full | 3 | Ridge truncation | 0.777757 | 1.236336 | -4.304274 | +0.638383 | 0.758740 | 0.903309 | 1.222610 | 1.323389 |
| Caltech · full | 3 | Random Forest | 0.390595 | 0.841813 | -1.459144 | +0.128483 | 0.277840 | 1.135034 | 0.702335 | 1.459659 |
| Caltech · full | 3 | Gradient Boosting | 0.403004 | 0.772396 | -1.070299 | +0.120498 | 0.304270 | 1.054868 | 0.628756 | 1.387577 |
| Caltech · full | 3 | Gradient Boosting truncation | 0.383752 | 0.769966 | -1.057295 | +0.139750 | 0.282802 | 1.050248 | 0.626813 | 1.383110 |
| Caltech · full | 3 | Hurdle | 0.372654 | 0.744466 | -0.923284 | +0.114016 | 0.265125 | 1.082588 | 0.586264 | 1.394335 |
| Caltech · full | 3 | Seasonal Residual | 0.402894 | 0.858163 | -1.555599 | +0.122320 | 0.294242 | 1.120241 | 0.734377 | 1.427575 |
| Caltech · full | 3 | Hurdle truncation | 0.372654 | 0.744466 | -0.923284 | +0.114016 | 0.265125 | 1.082588 | 0.586264 | 1.394335 |
| Caltech · full | 3 | Seasonal Residual Cutoff | 0.384208 | 0.848886 | -1.500645 | +0.141005 | 0.275459 | 1.102198 | 0.727945 | 1.407011 |
| Caltech · full | 6 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · full | 6 | Ridge | 0.926026 | 1.344622 | -5.274132 | +0.694172 | 0.922724 | 0.947829 | 1.342292 | 1.359910 |
| Caltech · full | 6 | Ridge cutoff | 0.871221 | 1.331655 | -5.153701 | +0.748977 | 0.862116 | 0.931335 | 1.330129 | 1.341686 |
| Caltech · full | 6 | Random Forest | 0.417097 | 0.897348 | -1.794314 | +0.179391 | 0.312614 | 1.106916 | 0.773781 | 1.472610 |
| Caltech · full | 6 | Gradient Boosting | 0.480471 | 0.881842 | -1.698576 | +0.223054 | 0.398740 | 1.020077 | 0.774534 | 1.396835 |
| Caltech · full | 6 | Gradient Boosting truncation | 0.458715 | 0.879229 | -1.682605 | +0.244809 | 0.374343 | 1.015764 | 0.772409 | 1.392072 |
| Caltech · full | 6 | Hurdle | 0.441332 | 0.779991 | -1.111216 | +0.224094 | 0.363214 | 0.957086 | 0.668258 | 1.294892 |
| Caltech · full | 6 | Seasonal Residual | 0.531812 | 0.786290 | -1.145449 | +0.168409 | 0.452828 | 1.053288 | 0.662731 | 1.341758 |
| Caltech · full | 6 | Hurdle truncation | 0.441332 | 0.779991 | -1.111216 | +0.224094 | 0.363214 | 0.957086 | 0.668258 | 1.294892 |
| Caltech · full | 6 | Seasonal Residual Cutoff | 0.466059 | 0.756006 | -0.983369 | +0.234162 | 0.385086 | 1.000659 | 0.638909 | 1.284507 |
| Caltech · full | 24 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · full | 24 | Ridge | 0.795967 | 1.120351 | -3.355734 | +0.335248 | 0.764239 | 1.005443 | 1.083000 | 1.341097 |
| Caltech · full | 24 | Ridge cutoff | 0.648675 | 1.061591 | -2.910816 | +0.482540 | 0.603183 | 0.949025 | 1.025328 | 1.275389 |
| Caltech · full | 24 | Random Forest | 0.459774 | 0.771447 | -1.065213 | +0.263558 | 0.398151 | 0.866624 | 0.683788 | 1.198891 |
| Caltech · full | 24 | Gradient Boosting | 0.495178 | 0.817273 | -1.317861 | +0.259476 | 0.428442 | 0.935786 | 0.731071 | 1.244643 |
| Caltech · full | 24 | Gradient Boosting truncation | 0.476438 | 0.813103 | -1.294269 | +0.278216 | 0.408046 | 0.927974 | 0.727793 | 1.236539 |
| Caltech · full | 24 | Hurdle | 0.358536 | 0.665661 | -0.537658 | +0.122298 | 0.269838 | 0.944139 | 0.522509 | 1.251431 |
| Caltech · full | 24 | Seasonal Residual | 0.487229 | 0.773586 | -1.076684 | +0.287684 | 0.424397 | 0.902059 | 0.685668 | 1.202277 |
| Caltech · full | 24 | Hurdle truncation | 0.353909 | 0.665071 | -0.534931 | +0.126925 | 0.264720 | 0.942755 | 0.522151 | 1.250029 |
| Caltech · full | 24 | Seasonal Residual Cutoff | 0.486674 | 0.773537 | -1.076420 | +0.288239 | 0.423778 | 0.901926 | 0.685634 | 1.202163 |
| JPL · matched | 1 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| JPL · matched | 1 | Ridge | 0.688186 | 1.113133 | 0.440492 | +0.003430 | 0.436945 | 1.268597 | 0.719874 | 1.704215 |
| JPL · matched | 1 | Random Forest | 0.574837 | 1.020020 | 0.530183 | +0.041963 | 0.296681 | 1.217426 | 0.592984 | 1.622256 |
| JPL · matched | 1 | Gradient Boosting | 0.573236 | 1.028563 | 0.522279 | +0.053261 | 0.282337 | 1.245262 | 0.556334 | 1.669419 |
| JPL · matched | 1 | Ridge truncation | 0.585525 | 1.080418 | 0.472897 | +0.106091 | 0.300437 | 1.244126 | 0.668256 | 1.682955 |
| JPL · matched | 1 | Gradient Boosting truncation | 0.572861 | 1.028519 | 0.522321 | +0.053636 | 0.281860 | 1.245125 | 0.556324 | 1.669335 |
| JPL · matched | 1 | Hurdle | 0.568677 | 1.099326 | 0.454286 | -0.169343 | 0.224777 | 1.363148 | 0.431394 | 1.889572 |
| JPL · matched | 1 | Seasonal Residual | 0.562361 | 1.039699 | 0.511880 | +0.067484 | 0.273435 | 1.229832 | 0.583599 | 1.670746 |
| JPL · matched | 1 | Hurdle truncation | 0.568677 | 1.099326 | 0.454286 | -0.169343 | 0.224777 | 1.363148 | 0.431394 | 1.889572 |
| JPL · matched | 1 | Seasonal Residual clipped | 0.561384 | 1.039335 | 0.512221 | +0.068461 | 0.272320 | 1.229174 | 0.583245 | 1.670283 |
| JPL · matched | 3 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| JPL · matched | 3 | Ridge | 1.127534 | 1.409955 | 0.102319 | +0.713331 | 1.117377 | 1.151000 | 1.323277 | 1.592254 |
| JPL · matched | 3 | Random Forest | 0.639901 | 1.524756 | -0.049815 | +0.078555 | 0.234070 | 1.577442 | 0.633788 | 2.601499 |
| JPL · matched | 3 | Gradient Boosting | 0.683286 | 1.423590 | 0.084873 | +0.145297 | 0.296164 | 1.577607 | 0.697063 | 2.363455 |
| JPL · matched | 3 | Ridge truncation | 1.127534 | 1.409955 | 0.102319 | +0.713331 | 1.117377 | 1.151000 | 1.323277 | 1.592254 |
| JPL · matched | 3 | Gradient Boosting truncation | 0.657040 | 1.421530 | 0.087518 | +0.171543 | 0.260378 | 1.573400 | 0.693871 | 2.361522 |
| JPL · matched | 3 | Hurdle | 0.615963 | 1.272947 | 0.268301 | -0.020452 | 0.258219 | 1.442415 | 0.613944 | 2.119674 |
| JPL · matched | 3 | Seasonal Residual | 0.858870 | 1.345989 | 0.181921 | +0.180025 | 0.596752 | 1.464409 | 0.940496 | 1.988360 |
| JPL · matched | 3 | Hurdle truncation | 0.615963 | 1.272947 | 0.268301 | -0.020452 | 0.258219 | 1.442415 | 0.613944 | 2.119674 |
| JPL · matched | 3 | Seasonal Residual clipped | 0.776191 | 1.315992 | 0.217979 | +0.262705 | 0.484609 | 1.449796 | 0.887863 | 1.977769 |
| JPL · matched | 6 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| JPL · matched | 6 | Ridge | 1.140224 | 1.419664 | 0.089913 | +0.729947 | 1.136950 | 1.147787 | 1.340993 | 1.586562 |
| JPL · matched | 6 | Random Forest | 0.630426 | 1.530004 | -0.057054 | +0.098696 | 0.213835 | 1.592825 | 0.657723 | 2.597971 |
| JPL · matched | 6 | Gradient Boosting | 0.725805 | 1.450613 | 0.049800 | +0.156711 | 0.327005 | 1.647102 | 0.689975 | 2.421928 |
| JPL · matched | 6 | Ridge clipped | 1.140224 | 1.419664 | 0.089913 | +0.729947 | 1.136950 | 1.147787 | 1.340993 | 1.586562 |
| JPL · matched | 6 | Gradient Boosting truncation | 0.719612 | 1.450313 | 0.050194 | +0.162904 | 0.318297 | 1.646720 | 0.689317 | 2.421765 |
| JPL · matched | 6 | Hurdle | 0.641787 | 1.326688 | 0.205215 | -0.009667 | 0.258732 | 1.526712 | 0.572731 | 2.251324 |
| JPL · matched | 6 | Seasonal Residual | 0.863909 | 1.348115 | 0.179336 | +0.194249 | 0.606492 | 1.458589 | 0.944296 | 1.988966 |
| JPL · matched | 6 | Hurdle truncation | 0.641787 | 1.326688 | 0.205215 | -0.009667 | 0.258732 | 1.526712 | 0.572731 | 2.251324 |
| JPL · matched | 6 | Seasonal Residual clipped | 0.782934 | 1.319231 | 0.214125 | +0.275224 | 0.496672 | 1.444250 | 0.894067 | 1.978454 |
| JPL · matched | 24 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| JPL · matched | 24 | Ridge | 0.976893 | 1.345590 | 0.182407 | +0.483474 | 0.865157 | 1.235023 | 1.147323 | 1.718267 |
| JPL · matched | 24 | Random Forest | 0.650248 | 1.556716 | -0.094285 | +0.117881 | 0.287761 | 1.487658 | 0.830297 | 2.535575 |
| JPL · matched | 24 | Gradient Boosting | 0.700083 | 1.330272 | 0.200915 | +0.188400 | 0.418709 | 1.350106 | 0.789257 | 2.102070 |
| JPL · matched | 24 | Ridge truncation | 0.906398 | 1.329178 | 0.202229 | +0.553969 | 0.767852 | 1.226463 | 1.123827 | 1.711845 |
| JPL · matched | 24 | Gradient Boosting truncation | 0.695715 | 1.330070 | 0.201158 | +0.192768 | 0.412657 | 1.349628 | 0.789043 | 2.101833 |
| JPL · matched | 24 | Hurdle | 0.698942 | 1.173123 | 0.378560 | +0.160658 | 0.440696 | 1.295535 | 0.695590 | 1.854118 |
| JPL · matched | 24 | Seasonal Residual | 0.888689 | 1.281468 | 0.258472 | +0.341022 | 0.709297 | 1.303116 | 0.979469 | 1.794310 |
| JPL · matched | 24 | Hurdle truncation | 0.698942 | 1.173123 | 0.378560 | +0.160658 | 0.440696 | 1.295535 | 0.695590 | 1.854118 |
| JPL · matched | 24 | Seasonal Residual clipped | 0.824244 | 1.261636 | 0.281246 | +0.405467 | 0.621525 | 1.292559 | 0.948377 | 1.786359 |
| Caltech · matched | 1 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · matched | 1 | Ridge | 0.528943 | 0.809011 | -1.271235 | +0.171502 | 0.468800 | 0.926028 | 0.718188 | 1.253103 |
| Caltech · matched | 1 | Random Forest | 0.299593 | 0.576286 | -0.152469 | +0.039076 | 0.194181 | 0.995546 | 0.366466 | 1.279876 |
| Caltech · matched | 1 | Gradient Boosting | 0.299338 | 0.567104 | -0.116036 | +0.044780 | 0.199498 | 0.958504 | 0.355953 | 1.268231 |
| Caltech · matched | 1 | Ridge clipped | 0.451240 | 0.786070 | -1.144248 | +0.249206 | 0.383346 | 0.899492 | 0.696463 | 1.222694 |
| Caltech · matched | 1 | Gradient Boosting truncation | 0.295897 | 0.566566 | -0.113918 | +0.048221 | 0.195757 | 0.957050 | 0.355611 | 1.267037 |
| Caltech · matched | 1 | Hurdle | 0.294880 | 0.555800 | -0.071988 | +0.038427 | 0.190032 | 0.987109 | 0.324492 | 1.285788 |
| Caltech · matched | 1 | Seasonal Residual | 0.304976 | 0.562774 | -0.099058 | +0.045804 | 0.200576 | 0.994252 | 0.343239 | 1.276679 |
| Caltech · matched | 1 | Hurdle truncation | 0.294880 | 0.555800 | -0.071988 | +0.038427 | 0.190032 | 0.987109 | 0.324492 | 1.285788 |
| Caltech · matched | 1 | Seasonal Residual clipped | 0.304976 | 0.562774 | -0.099058 | +0.045804 | 0.200576 | 0.994252 | 0.343239 | 1.276679 |
| Caltech · matched | 3 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · matched | 3 | Ridge | 0.764051 | 1.205695 | -4.044611 | +0.371933 | 0.718997 | 1.061505 | 1.167311 | 1.433547 |
| Caltech · matched | 3 | Random Forest | 0.387317 | 0.839770 | -1.447222 | +0.125160 | 0.272741 | 1.143774 | 0.696984 | 1.467623 |
| Caltech · matched | 3 | Gradient Boosting | 0.389585 | 0.786718 | -1.147787 | +0.116509 | 0.284500 | 1.083383 | 0.641203 | 1.410944 |
| Caltech · matched | 3 | Ridge clipped | 0.658849 | 1.178529 | -3.819855 | +0.477135 | 0.603028 | 1.027393 | 1.141810 | 1.396944 |
| Caltech · matched | 3 | Gradient Boosting truncation | 0.377204 | 0.785413 | -1.140668 | +0.128890 | 0.270694 | 1.080413 | 0.640594 | 1.407241 |
| Caltech · matched | 3 | Hurdle | 0.376406 | 0.761020 | -1.009766 | +0.117478 | 0.269027 | 1.085349 | 0.608367 | 1.399749 |
| Caltech · matched | 3 | Seasonal Residual | 0.392987 | 0.870196 | -1.627772 | +0.117980 | 0.280396 | 1.136336 | 0.747031 | 1.439554 |
| Caltech · matched | 3 | Hurdle truncation | 0.376406 | 0.761020 | -1.009766 | +0.117478 | 0.269027 | 1.085349 | 0.608367 | 1.399749 |
| Caltech · matched | 3 | Seasonal Residual clipped | 0.379078 | 0.861320 | -1.574438 | +0.131889 | 0.266751 | 1.120684 | 0.740884 | 1.419810 |
| Caltech · matched | 6 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · matched | 6 | Ridge | 0.846574 | 1.275604 | -4.646568 | +0.428595 | 0.813453 | 1.065244 | 1.249038 | 1.438736 |
| Caltech · matched | 6 | Random Forest | 0.415923 | 0.897682 | -1.796394 | +0.179088 | 0.311405 | 1.105972 | 0.773570 | 1.474887 |
| Caltech · matched | 6 | Gradient Boosting | 0.455874 | 0.888723 | -1.740853 | +0.205774 | 0.361723 | 1.077485 | 0.770383 | 1.444333 |
| Caltech · matched | 6 | Ridge clipped | 0.720148 | 1.240060 | -4.336275 | +0.555022 | 0.673914 | 1.025394 | 1.214728 | 1.395816 |
| Caltech · matched | 6 | Gradient Boosting truncation | 0.444325 | 0.887562 | -1.733696 | +0.217323 | 0.348860 | 1.074611 | 0.769690 | 1.441341 |
| Caltech · matched | 6 | Hurdle | 0.416559 | 0.755936 | -0.983000 | +0.191980 | 0.332219 | 0.973390 | 0.631421 | 1.308416 |
| Caltech · matched | 6 | Seasonal Residual | 0.440875 | 0.952434 | -2.147915 | +0.174436 | 0.327726 | 1.187910 | 0.838127 | 1.502809 |
| Caltech · matched | 6 | Hurdle truncation | 0.416559 | 0.755936 | -0.983000 | +0.191980 | 0.332219 | 0.973390 | 0.631421 | 1.308416 |
| Caltech · matched | 6 | Seasonal Residual clipped | 0.428249 | 0.945054 | -2.099318 | +0.187062 | 0.315178 | 1.174774 | 0.833116 | 1.485686 |
| Caltech · matched | 24 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| Caltech · matched | 24 | Ridge | 0.696845 | 0.929312 | -1.996927 | +0.458348 | 0.680752 | 0.803093 | 0.893760 | 1.136456 |
| Caltech · matched | 24 | Random Forest | 0.456589 | 0.788806 | -1.159204 | +0.258064 | 0.389849 | 0.897226 | 0.697212 | 1.233227 |
| Caltech · matched | 24 | Gradient Boosting | 0.485217 | 0.793623 | -1.185652 | +0.240266 | 0.422245 | 0.900973 | 0.703069 | 1.234764 |
| Caltech · matched | 24 | Ridge cutoff | 0.655820 | 0.919472 | -1.933797 | +0.499373 | 0.635484 | 0.790079 | 0.884934 | 1.121109 |
| Caltech · matched | 24 | Gradient Boosting truncation | 0.458866 | 0.788061 | -1.155124 | +0.266617 | 0.393557 | 0.890055 | 0.699222 | 1.222038 |
| Caltech · matched | 24 | Hurdle | 0.365485 | 0.660498 | -0.513894 | +0.137381 | 0.277914 | 0.943655 | 0.516811 | 1.246240 |
| Caltech · matched | 24 | Seasonal Residual | 0.485609 | 0.707549 | -0.737265 | +0.250324 | 0.419217 | 0.923946 | 0.596382 | 1.207331 |
| Caltech · matched | 24 | Hurdle truncation | 0.364383 | 0.660414 | -0.513510 | +0.138483 | 0.276685 | 0.943382 | 0.516777 | 1.245996 |
| Caltech · matched | 24 | Seasonal Residual clipped | 0.475987 | 0.705599 | -0.727704 | +0.259946 | 0.409075 | 0.917760 | 0.595622 | 1.201120 |
| Caltech → JPL | 1 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| Caltech → JPL | 1 | Ridge | 0.686405 | 1.107445 | 0.446195 | +0.071640 | 0.450989 | 1.230258 | 0.711279 | 1.700281 |
| Caltech → JPL | 1 | Random Forest | 0.631230 | 1.137351 | 0.415882 | +0.165293 | 0.328914 | 1.329633 | 0.638405 | 1.827675 |
| Caltech → JPL | 1 | Gradient Boosting | 0.611827 | 1.081693 | 0.471652 | +0.101242 | 0.325036 | 1.274367 | 0.598770 | 1.744950 |
| Caltech → JPL | 1 | Ridge truncation | 0.636215 | 1.098370 | 0.455235 | +0.121831 | 0.380149 | 1.227772 | 0.692589 | 1.698619 |
| Caltech → JPL | 1 | Gradient Boosting truncation | 0.610852 | 1.081662 | 0.471682 | +0.102217 | 0.323667 | 1.274300 | 0.598738 | 1.744911 |
| Caltech → JPL | 1 | Hurdle | 0.598029 | 1.066239 | 0.486641 | +0.130223 | 0.316020 | 1.249519 | 0.616076 | 1.698940 |
| Caltech → JPL | 1 | Seasonal Residual | 0.613553 | 1.112854 | 0.440773 | +0.150556 | 0.312300 | 1.309502 | 0.629777 | 1.784154 |
| Caltech → JPL | 1 | Hurdle truncation | 0.598029 | 1.066239 | 0.486641 | +0.130223 | 0.316020 | 1.249519 | 0.616076 | 1.698940 |
| Caltech → JPL | 1 | Seasonal Residual Cutoff | 0.613553 | 1.112854 | 0.440773 | +0.150556 | 0.312300 | 1.309502 | 0.629777 | 1.784154 |
| Caltech → JPL | 3 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| Caltech → JPL | 3 | Ridge | 0.939029 | 1.452627 | 0.047160 | +0.156713 | 0.679011 | 1.539716 | 0.988949 | 2.173819 |
| Caltech → JPL | 3 | Random Forest | 0.967513 | 1.922099 | -0.668258 | +0.339489 | 0.380883 | 2.322732 | 0.965880 | 3.173973 |
| Caltech → JPL | 3 | Gradient Boosting | 0.959690 | 1.828280 | -0.509375 | +0.311488 | 0.416204 | 2.215241 | 0.933417 | 3.008627 |
| Caltech → JPL | 3 | Ridge truncation | 0.868169 | 1.438791 | 0.065225 | +0.227572 | 0.579620 | 1.534769 | 0.962923 | 2.170349 |
| Caltech → JPL | 3 | Gradient Boosting truncation | 0.953131 | 1.828097 | -0.509073 | +0.318048 | 0.406939 | 2.214931 | 0.933143 | 3.008455 |
| Caltech → JPL | 3 | Hurdle | 0.896831 | 1.670941 | -0.260765 | +0.219672 | 0.397251 | 2.050949 | 0.813117 | 2.777547 |
| Caltech → JPL | 3 | Seasonal Residual | 0.857344 | 1.717507 | -0.332014 | +0.369329 | 0.382249 | 1.954895 | 1.080439 | 2.658509 |
| Caltech → JPL | 3 | Hurdle truncation | 0.896831 | 1.670941 | -0.260765 | +0.219672 | 0.397251 | 2.050949 | 0.813117 | 2.777547 |
| Caltech → JPL | 3 | Seasonal Residual Cutoff | 0.828848 | 1.706115 | -0.314402 | +0.397824 | 0.345701 | 1.945004 | 1.060431 | 2.652833 |
| Caltech → JPL | 6 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| Caltech → JPL | 6 | Ridge | 0.991245 | 1.472030 | 0.021535 | +0.181638 | 0.761197 | 1.522695 | 1.037768 | 2.164430 |
| Caltech → JPL | 6 | Random Forest | 0.946056 | 1.782929 | -0.435423 | +0.250613 | 0.456680 | 2.076599 | 0.946080 | 2.907703 |
| Caltech → JPL | 6 | Gradient Boosting | 0.937479 | 1.647612 | -0.225807 | +0.237779 | 0.514339 | 1.915008 | 0.902345 | 2.665499 |
| Caltech → JPL | 6 | Ridge truncation | 0.911083 | 1.453833 | 0.045577 | +0.261800 | 0.649164 | 1.516164 | 1.004671 | 2.159787 |
| Caltech → JPL | 6 | Gradient Boosting truncation | 0.929675 | 1.647261 | -0.225284 | +0.245583 | 0.503329 | 1.914610 | 0.901760 | 2.665238 |
| Caltech → JPL | 6 | Hurdle | 0.799192 | 1.469963 | 0.024282 | +0.049199 | 0.390694 | 1.742895 | 0.694973 | 2.456993 |
| Caltech → JPL | 6 | Seasonal Residual | 0.824406 | 1.614233 | -0.176641 | +0.272266 | 0.384822 | 1.839922 | 1.017362 | 2.496876 |
| Caltech → JPL | 6 | Hurdle truncation | 0.799192 | 1.469963 | 0.024282 | +0.049199 | 0.390694 | 1.742895 | 0.694973 | 2.456993 |
| Caltech → JPL | 6 | Seasonal Residual Cutoff | 0.799551 | 1.600149 | -0.156200 | +0.297121 | 0.354175 | 1.828446 | 0.994587 | 2.488051 |
| Caltech → JPL | 24 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | +0.000887 | 0.268530 | 1.582192 | 0.862411 | 2.159718 |
| Caltech → JPL | 24 | Ridge | 0.836336 | 1.250237 | 0.294175 | +0.194316 | 0.641659 | 1.286076 | 0.835880 | 1.886798 |
| Caltech → JPL | 24 | Random Forest | 0.788365 | 1.343044 | 0.185497 | +0.226205 | 0.468755 | 1.526719 | 0.818216 | 2.103373 |
| Caltech → JPL | 24 | Gradient Boosting | 0.723255 | 1.226819 | 0.320370 | +0.170365 | 0.443580 | 1.369355 | 0.763905 | 1.906302 |
| Caltech → JPL | 24 | Ridge truncation | 0.820473 | 1.248715 | 0.295894 | +0.210180 | 0.619080 | 1.285727 | 0.832802 | 1.886604 |
| Caltech → JPL | 24 | Gradient Boosting truncation | 0.719015 | 1.225753 | 0.321550 | +0.174605 | 0.438091 | 1.368001 | 0.763218 | 1.904668 |
| Caltech → JPL | 24 | Hurdle | 0.728831 | 1.272925 | 0.268327 | +0.121194 | 0.406057 | 1.474495 | 0.758355 | 2.008735 |
| Caltech → JPL | 24 | Seasonal Residual | 0.742584 | 1.225968 | 0.321312 | +0.108057 | 0.466377 | 1.380671 | 0.764129 | 1.904282 |
| Caltech → JPL | 24 | Hurdle truncation | 0.727546 | 1.272810 | 0.268459 | +0.122479 | 0.404295 | 1.474314 | 0.758191 | 2.008637 |
| Caltech → JPL | 24 | Seasonal Residual Cutoff | 0.735604 | 1.225474 | 0.321859 | +0.115036 | 0.456812 | 1.379665 | 0.763586 | 1.903732 |
| JPL → Caltech | 1 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| JPL → Caltech | 1 | Ridge | 0.577956 | 0.838291 | -1.438612 | -0.005397 | 0.484313 | 1.196206 | 0.684026 | 1.501067 |
| JPL → Caltech | 1 | Random Forest | 0.358207 | 0.645801 | -0.447272 | +0.112650 | 0.256178 | 1.031830 | 0.476983 | 1.291699 |
| JPL → Caltech | 1 | Gradient Boosting | 0.376165 | 0.630365 | -0.378914 | +0.119901 | 0.281686 | 0.999942 | 0.456268 | 1.283110 |
| JPL → Caltech | 1 | Ridge truncation | 0.417554 | 0.741504 | -0.908006 | +0.155005 | 0.320050 | 1.061293 | 0.599230 | 1.345071 |
| JPL → Caltech | 1 | Gradient Boosting truncation | 0.374759 | 0.630209 | -0.378230 | +0.121307 | 0.280157 | 0.999341 | 0.456224 | 1.282630 |
| JPL → Caltech | 1 | Hurdle | 0.335016 | 0.580492 | -0.169352 | +0.072241 | 0.234148 | 1.000973 | 0.362182 | 1.302182 |
| JPL → Caltech | 1 | Seasonal Residual | 0.342449 | 0.625435 | -0.357430 | +0.095529 | 0.242990 | 0.999098 | 0.449354 | 1.280876 |
| JPL → Caltech | 1 | Hurdle truncation | 0.335016 | 0.580492 | -0.169352 | +0.072241 | 0.234148 | 1.000973 | 0.362182 | 1.302182 |
| JPL → Caltech | 1 | Seasonal Residual Cutoff | 0.342449 | 0.625435 | -0.357430 | +0.095529 | 0.242990 | 0.999098 | 0.449354 | 1.280876 |
| JPL → Caltech | 3 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| JPL → Caltech | 3 | Ridge | 1.275645 | 1.620943 | -8.117773 | +1.173094 | 1.341508 | 0.840807 | 1.674902 | 1.205538 |
| JPL → Caltech | 3 | Random Forest | 0.923744 | 2.644406 | -23.266626 | +0.648218 | 0.787333 | 1.824360 | 2.546330 | 3.217766 |
| JPL → Caltech | 3 | Gradient Boosting | 0.879935 | 2.004686 | -12.945878 | +0.584029 | 0.787616 | 1.489445 | 1.973643 | 2.198666 |
| JPL → Caltech | 3 | Ridge truncation | 1.275635 | 1.620943 | -8.117772 | +1.173105 | 1.341495 | 0.840807 | 1.674902 | 1.205538 |
| JPL → Caltech | 3 | Gradient Boosting truncation | 0.858858 | 2.003012 | -12.922592 | +0.605106 | 0.764746 | 1.480210 | 1.972981 | 2.190975 |
| JPL → Caltech | 3 | Hurdle | 0.761268 | 1.718208 | -9.244827 | +0.525333 | 0.677896 | 1.311715 | 1.679822 | 1.952796 |
| JPL → Caltech | 3 | Seasonal Residual | 0.687583 | 0.911092 | -1.880564 | +0.293308 | 0.642973 | 0.982104 | 0.831868 | 1.319756 |
| JPL → Caltech | 3 | Hurdle truncation | 0.761268 | 1.718208 | -9.244827 | +0.525333 | 0.677896 | 1.311715 | 1.679822 | 1.952796 |
| JPL → Caltech | 3 | Seasonal Residual Cutoff | 0.589387 | 0.855028 | -1.536959 | +0.391503 | 0.541340 | 0.906604 | 0.783893 | 1.225068 |
| JPL → Caltech | 6 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| JPL → Caltech | 6 | Ridge | 1.301315 | 1.647834 | -8.422799 | +1.201027 | 1.368769 | 0.855972 | 1.703357 | 1.219378 |
| JPL → Caltech | 6 | Random Forest | 1.039756 | 2.971405 | -29.639154 | +0.759321 | 0.920864 | 1.824707 | 2.949545 | 3.111880 |
| JPL → Caltech | 6 | Gradient Boosting | 1.009764 | 2.523122 | -21.091720 | +0.738788 | 0.929266 | 1.541237 | 2.520405 | 2.540985 |
| JPL → Caltech | 6 | Ridge truncation | 1.301315 | 1.647834 | -8.422799 | +1.201027 | 1.368769 | 0.855972 | 1.703357 | 1.219378 |
| JPL → Caltech | 6 | Gradient Boosting Cutoff | 0.997135 | 2.522528 | -21.081328 | +0.751417 | 0.915319 | 1.537300 | 2.520061 | 2.538759 |
| JPL → Caltech | 6 | Hurdle | 0.783875 | 1.901654 | -11.549207 | +0.541355 | 0.702366 | 1.322019 | 1.877905 | 2.051569 |
| JPL → Caltech | 6 | Seasonal Residual | 0.698659 | 0.917292 | -1.919903 | +0.317332 | 0.658056 | 0.966732 | 0.842537 | 1.307666 |
| JPL → Caltech | 6 | Hurdle truncation | 0.783875 | 1.901654 | -11.549207 | +0.541355 | 0.702366 | 1.322019 | 1.877905 | 2.051569 |
| JPL → Caltech | 6 | Seasonal Residual Cutoff | 0.605201 | 0.865833 | -1.601482 | +0.410790 | 0.561516 | 0.893621 | 0.799295 | 1.217027 |
| JPL → Caltech | 24 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | -0.002069 | 0.147720 | 1.139326 | 0.525717 | 1.426081 |
| JPL → Caltech | 24 | Ridge | 1.099967 | 1.495699 | -6.763211 | +0.792217 | 1.117261 | 0.985785 | 1.511334 | 1.388060 |
| JPL → Caltech | 24 | Random Forest | 1.187172 | 2.890692 | -27.997247 | +1.002285 | 1.130943 | 1.558415 | 2.904300 | 2.799194 |
| JPL → Caltech | 24 | Gradient Boosting | 1.177938 | 2.540093 | -21.389908 | +0.990655 | 1.155262 | 1.327649 | 2.562820 | 2.384611 |
| JPL → Caltech | 24 | Ridge truncation | 1.018159 | 1.473975 | -6.539338 | +0.874025 | 1.031313 | 0.931316 | 1.494738 | 1.328772 |
| JPL → Caltech | 24 | Gradient Boosting truncation | 1.172289 | 2.539674 | -21.382516 | +0.996304 | 1.149047 | 1.325738 | 2.562492 | 2.383544 |
| JPL → Caltech | 24 | Hurdle | 0.856980 | 1.634726 | -8.273486 | +0.675940 | 0.823430 | 1.078489 | 1.621403 | 1.720100 |
| JPL → Caltech | 24 | Seasonal Residual | 0.832966 | 1.035039 | -2.717634 | +0.560596 | 0.830379 | 0.850044 | 1.007116 | 1.203242 |
| JPL → Caltech | 24 | Hurdle truncation | 0.856980 | 1.634726 | -8.273486 | +0.675940 | 0.823430 | 1.078489 | 1.621403 | 1.720100 |
| JPL → Caltech | 24 | Seasonal Residual Cutoff | 0.776376 | 1.012470 | -2.557277 | +0.617185 | 0.772476 | 0.802130 | 0.991143 | 1.143339 |

## Limitations, conclusions and possible extensions

Hurdle's strengths focus on specific sites and metrics. Caltech 1h has an RMSE of 0.554606, but its MAE is 0.287023, which is higher than Seasonal Naive. JPL 3h’s Hurdle simultaneously achieved 0.615963 MAE and 1.272947 RMSE. The Hurdle of Caltech→JPL 1h reaches 0.598029/1.066239, relative to JPL matching the Hurdle of the same station, the MAE difference is +0.029352 and the RMSE difference is -0.033087. The Hurdle RMSE for JPL→Caltech 1h is 0.580492, with the longer span still led by Seasonal Naive.

Seasonal Residual improves the RMSE of Seasonal Naive in all four horizons at the same site in JPL, but only improves the overall MAE at 1h. The clipped residual RMSE of Caltech→JPL 24h is 1.225474, which is 0.000279 different from the previous optimal 1.225753. The difference is small and lacks evidence of stability across windows.

Conclusions apply to both archive sites and the current time window. Time zone and operational coverage are unknown, and a value of zero means no new session records are archived. The rolling origin assumes that the count is available in time. There are limited candidate meshes for both models. The classification probability has not been calibrated twice, and the model discrimination and probability reliability still need to be judged separately. There is no cross-window uncertainty interval for the current score. The main comparison of the chart uses the existing original baseline and the new model cutoff values. All original and official cutoffs are in the table. Examples of probabilistic calibration and residual distribution plots are 1h and 24h, and actual vs. forecast plots are daily averages over the full 1h test window.

- Extension C to train gated or non-negative ensemble weights with time-ordered out-of-sample predictions and constrain weight selection using a validation window. Compare stability and failure scenarios span-by-span.
- Extended D can use quantile regression and pinball loss, and allow time-independent calibration segments for conformal intervals. In the presence of timing dependencies and distribution changes, span coverage and interval width should be reported and coverage guarantees interpreted with caution.

None of the above extensions are implemented. The running environment is Python 3.12.10, scikit-learn 1.8.0, pandas 3.0.2, NumPy 2.4.4, Matplotlib 3.10.8.

```powershell
python -B experiments/07_advanced_forecasting/verify_experiment.py
python -B experiments/07_advanced_forecasting/evaluate_models.py --verify
```

The second command refits in a clean process and perturbs the evaluation-only test label buffer, preserving the available history. The expected output is the same as the formal experiment, except for the time-consuming fields.
