# Stage 3 Final Research Report

## 1. Executive summary

This stage freezes the prediction of the number of hourly archived session starts for two sites and four horizons. Different rankings can be given for the model's overall absolute error, positive value identification, and interval coverage. The low MAE of the Caltech constant-zero benchmark holds simultaneously with zero positive value recall. JPL's adaptive gating has fixed-window MAE gains, and simple mixing also has advantages in RMSE or other periods. The probabilistic forecast shows the difference between the overall coverage of the interval and the positive hourly coverage. Test coverage needs to be explained by site, period and demand group.

## 2. Background and motivation

EV charging stations have calendar regularity, short-term observation dependence, and large zero counts. Scoring multiple forecast horizons and sites separately enables testing whether these patterns are site-specific or transferable. A single error mean cannot express the handling of rare positive counts, nor can it describe forecast uncertainty.

## 3. Research objectives

RQ1 compares four horizons of direct predictions. RQ2 compares simple benchmarks and model complexity. RQ3 quantifies the error between zero and positive values. RQ4 compares bidirectional transfer and matched same-site control at the same target point in time. RQ5 examines adaptive combination and simplification schemes. RQ6 examines quantile and calibration interval coverage, width, and their robustness.

## 4. Data and Processing

Stage 3 reads the reconciled `hourly_counts_v1.csv`. Caltech 22,728 hours, JPL 18,875 hours. Each archived source record contributes one start to the hour containing its filename timestamp. Keep zero values, peak values, and first and last boundary markers, and check SHA-256 and site range according to the original data contract. Formal models exclude boundary targets and histories that may be incomplete. This ending only enumerates the original archive metadata and does not open the archive content.

## 5. Problem definition

The target y(t) for the tth calendar hour is the archive start number. Taking the most recently completed hour o as the origin, directly predict y(o+h), h∈{1,3,6,24}. The release clock is o+1h, allowing the history completed by that time to be used. The unit of statistics is logged starts/hour.

## 6. Features and availability

The 34 column inputs are 30 calendar indicators for the target time point, and 4 historical demand characteristics y(o), y(o−23), y(o−167) at the origin and the past 24-hour average as of o. Seasonal Naive uses y(o+h−24), available at release time for all spans. Constructed from independent target and completed observation indexes, retaining label release time and predicted release time.

## 7. Experimental Calendar and Protocol

All fixed window comparisons are aligned to source clocks 2020-07-15 00:00:00 to 2020-12-02 22:00:00, with 3,383 test targets each. The check clock is based on the recorded time and the tag is released at the end of the target hour. The unified point model is finally fit using training parameter candidates, validating MAE selection, and releasable training plus validation. Experiment 09 leaves the calibration period alone, and P50 shares an earlier fitting window with point GB. Cross-site matched groups use overlapping history; Caltech full retains the full history. The original comparisons for all teams remain intact.

## 8. Experiments 01–03 Traditional Benchmark

The research questions are reproducible one-hour performance and training set fairness. The current scores were refitted using a unified final refit, and the original train-only Ridge protocol with different length histories was retained under historical review. MAE wins and RMSE wins are reported separately. The 3,384 sample size of the early history package is used only for regression checks, with the formal window excluding end hours.

| Method | Version | MAE | RMSE | R² |
|---|---|---|---|---|
| Seasonal Naive | raw | 0.278155 | 0.712417 | -0.761252 |
| Ridge Regression | raw | 0.543987 | 0.814958 | -1.304751 |
| Ridge Regression | nonnegative | 0.464961 | 0.792302 | -1.178387 |
| Random Forest | raw | 0.299418 | 0.569884 | -0.127006 |
| Gradient Boosting | raw | 0.294247 | 0.568010 | -0.119604 |
| Gradient Boosting | nonnegative | 0.293063 | 0.567935 | -0.119308 |

## 9. Experiment 04 Multi-Horizon Forecasting

The 34 columns, MAE parameters, and final refitting protocol are reused, and the models are trained separately by horizon. Record the error as a function of span and use the same key to avoid the target sample composition becoming an explanation. The table below shows the minimum scores for the original experimental candidates, constant zero and late models in Section 14.

| Horizon (h) | lowest MAE model | MAE | lowest RMSE model | RMSE |
|---|---|---|---|---|
| 1 | Seasonal Naive (raw) | 0.278155 | Gradient Boosting (nonnegative) | 0.567935 |
| 3 | Seasonal Naive (raw) | 0.278155 | Seasonal Naive (raw) | 0.712417 |
| 6 | Seasonal Naive (raw) | 0.278155 | Seasonal Naive (raw) | 0.712417 |
| 24 | Seasonal Naive (raw) | 0.278155 | Seasonal Naive (raw) | 0.712417 |

## 10. Experiments 05–06 Bidirectional transfer

Experiment 05 Independently verifies common source clocks, release constraints, and site isolation. Experiment 06 applies the Ridge, Random Forest and Gradient Boosting trained on the source station to another station. The rolling completion history of the target station can be used as input. The same calendar method is used to match the same station to isolate the target distribution and comparison time window. The following table calculates the difference ranges for the original untruncated learning model and the four horizons. A positive difference indicates poor performance across sites. Differences in means, zero ratios and equipment archives between the two sites provide clues to transfer difficulties, the archives being unable to determine the cause.

| Direction | Number of comparisons | MAE difference range | RMSE difference range | Cross-site deviation range | Cases with higher MAE | Cases with higher RMSE |
|---|---|---|---|---|---|---|
| Caltech → JPL | 12 | -0.1885–+0.3276 | -0.2137–+0.4047 | +0.0716–+0.3395 | 8 | 8 |
| JPL → Caltech | 12 | +0.0490–+0.7306 | +0.0293–+2.1019 | -0.0054–+1.2010 | 12 | 12 |

## 11. Experiment 07 Two types of mixed experts

Hurdle predicts expectations by multiplying the probability of occurrence by the number of conditional positive values, and the seasonal residual method estimates signed seasonal differences using machine learning. The table below counts the number of spans at which the final truncated model has a lower error than Seasonal Naive. Gains in the positive value group may be offset by losses in the zero value group. Class probability and number of positives are scored separately, and the 0.5 threshold for occurrence of classification is independent of the point prediction positivity rule of Section 14.

| Site | Model | Overall MAE | Overall RMSE | Zero MAE | Positive-count MAE |
|---|---|---|---|---|---|
| Caltech full | Hurdle | 0/4 | 2/4 | 0/4 | 4/4 |
| Caltech full | Seasonal Residual | 0/4 | 1/4 | 0/4 | 4/4 |
| JPL matched | Hurdle | 3/4 | 4/4 | 3/4 | 4/4 |
| JPL matched | Seasonal Residual | 1/4 | 4/4 | 0/4 | 4/4 |

## 12. Experiment 08 Adaptive Combination

Archival prediction uses extended temporal OOF to obtain gated training inputs, followed by formal validation to select static weights, probabilistic thresholds, or linear/small tanh softmax gates. The final fit covers the released training and validation labels and freezes the gate weight function. Fixed window single column calibration before source station transfer and target station testing. The lower error count comparison method in the table below does not use target test tuning.

| Site | Metrics | Complete Gatewin Optimized Static | Complete Gatewin Rules | Complete Gatewin Median |
|---|---|---|---|---|
| Caltech full | MAE | 4/4 | 3/4 | 0/4 |
| Caltech full | RMSE | 2/4 | 4/4 | 0/4 |
| JPL matched | MAE | 4/4 | 3/4 | 1/4 |
| JPL matched | RMSE | 0/4 | 0/4 | 4/4 |

## 13. Experiment 09 Probabilistic Forecasting

For P10, P50, and P90, independent parameter selection and non-negative rearrangement were performed by pinball, and CQR was fitted using the independent calibration set of the last 28 days and limited sample sequential rank. Rolling testing uses the last 14 days for calibration, leaving earlier validation optional. Among the eight settings of P50 in the main fixed window, 7 MAEs are lower than the homogeneous period point GB and 0 are lower than constant zero. 100.00% output P50=0 for primary station test line. The relationship between low MAE and constant zero control can be checked directly. P50, point GB, zero value, and seasonal benchmarks are aligned key by key.

| site | raw overall coverage | CQR overall coverage | CQR width | zero value CQR coverage | positive value CQR coverage |
|---|---|---|---|---|---|
| Caltech full | 93.76%–95.48% | 93.76%–95.48% | 0.9368–1.3450 | 100.00%–100.00% | 52.58%–65.62% |
| JPL matched | 92.99%–96.25% | 92.99%–96.25% | 1.8976–3.6466 | 100.00%–100.00% | 76.81%–87.57% |

[Official test interval](../results/figures/probabilistic_forecasting/02_prediction_intervals.png) · [Group coverage and width](../results/figures/probabilistic_forecasting/07_demand_regime_intervals.png) · [Source calibration cross-site interval](../results/figures/probabilistic_forecasting/10_cross_site_coverage.png)

## 14. Final comparison on matched test keys

The retrospective minimum scores per station for the fixed window are as follows, with constant zero, published model variants, and Experiment 09 point predictions. Cutting off isokey comparisons did not change the fitting window for each experiment. See CSV original precision for parallel and corresponding protocols. The minimum training model column excludes only two fitting-free benchmarks.

| Site | Span | Minimum MAE | MAE | Minimum RMSE | RMSE | Minimum MAE Train Model | Train Model MAE |
|---|---|---|---|---|---|---|---|
| Caltech full | 1 | Constant Zero (raw) | 0.177949 | Static optimized (published) | 0.552388 | P50 | 0.177949 |
| Caltech full | 3 | Constant Zero (raw) | 0.177949 | Constant Zero (raw) | 0.565539 | P50 | 0.177949 |
| Caltech full | 6 | Constant Zero (raw) | 0.177949 | Constant Zero (raw) | 0.565539 | P50 | 0.177949 |
| Caltech full | 24 | Constant Zero (raw) | 0.177949 | Constant Zero (raw) | 0.565539 | P50 | 0.177949 |
| JPL matched | 1 | Adaptive full (published) | 0.528661 | Static optimized (published) | 1.009598 | Adaptive full | 0.528661 |
| JPL matched | 3 | Adaptive without Residual (published) | 0.553876 | Adaptive without calendar (published) | 1.005448 | Adaptive without Residual | 0.553876 |
| JPL matched | 6 | Adaptive without calendar (published) | 0.552628 | Adaptive without calendar (published) | 1.026465 | Adaptive without calendar | 0.552628 |
| JPL matched | 24 | Hurdle median (published) | 0.533550 | Rule gate (published) | 1.118536 | Hurdle median | 0.533550 |

Comparisons of Constant Zero and Seasonal Naive are saved with the test key on all spans and transfer targets. Two station 1h example gives the difference between positive value recognition and counting errors.

| site | n | zero scale | constant zero MAE | seasonal MAE | constant zero RMSE | seasonal RMSE | constant zero positive MAE | seasonal positive MAE | constant zero positive recall |
|---|---|---|---|---|---|---|---|---|---|
| Caltech full | 3383 | 86.85% | 0.177949 | 0.278155 | 0.565539 | 0.712417 | 1.352809 | 1.139326 | 0.00% |
| JPL matched | 3383 | 69.79% | 0.745492 | 0.665386 | 1.664428 | 1.388586 | 2.467710 | 1.582192 | 0.00% |

Constant Zero outputs zero every hour, and the mean deviation is equal to the negative average archiving demand. It has a recall of 0 when there is a positive label. Point prediction occurrence diagnostics use a uniform threshold strictly greater than 0, with no test threshold optimization. When there is no predicted positive class at constant zero, the accuracy adopts the recording convention of 0 and is marked as undefined. A low overall MAE does not support operating forecasts that treat constant zero as identifying activity.

[Zero and positive value benchmark plot](../results/figures/stage3_final/constant_zero_demand_regimes.png) · [Full model comparison CSV](../results/metrics/stage3_final/consolidated_point_comparison.csv)

## 15. Ablation and temporal robustness

The gated input ablation of Experiment 08 observed improvements in calendar removal at Caltech, and removal of Hurdle in JPL impaired performance. The three-section preset rolling window confirms that the results change over time. The point model column in the table below calculates MAE wins relative to Seasonal Naive based on four horizons per station, and the CQR column gives the coverage of the classmate's four horizons. The training time windows of the two types of analysis overlap, and the 24h and 168h intervals of block resampling only reflect the observed period.

| Window | Site | Hurdle | Seasonal Residuals | Full Gate | CQR Overall Coverage |
|---|---|---|---|---|---|
| R1 | Caltech full | 4/4 | 3/4 | 4/4 | 90.28%–93.25% |
| R1 | JPL matched | 4/4 | 4/4 | 4/4 | 89.09%–90.48% |
| R2 | Caltech full | 4/4 | 2/4 | 4/4 | 92.66%–94.44% |
| R2 | JPL matched | 3/4 | 4/4 | 4/4 | 91.87%–93.65% |
| R3 | Caltech full | 0/4 | 0/4 | 0/4 | 98.12%–99.70% |
| R3 | JPL matched | 0/4 | 0/4 | 0/4 | 97.62%–99.70% |

## 16. Summary of research questions

- **RQ1** The optimal model and error ranking of the four horizons will change, and the span size cannot determine the error alone. Identical test keys preserve comparability across spans.
- **RQ2** Mean class, quantile class, gate and seasonal benchmark each optimize different goals. The advantages of complex models focus on specific sites, spans, or losses.
- **RQ3** Archive zeros are very common and methods that drive down the overall MAE may sacrifice activity recognition. Positive error, recall, prediction bias, and grouping intervals should be looked at together.
- **RQ4** The source site and target site are distributed differently, and the cross-site deviation is inconsistent with the direction of loss. Using target history enables testing of limited parameter transfer, and unknown time zones limit the interpretation of calendar portability.
- **RQ5** Dynamic weights can take advantage of expert complementarity in certain demand groups, but simple weights often achieve better RMSE, and there is no MAE advantage in the third window. Median diagnostics further indicate that component targets influence ranking.
- **RQ6** Quantiles give hourly intervals, and CQR maps calibration scores to unambiguous adjustments. Discrete zeros, time dependence, and transfer enable empirical coverage to vary across windows and groupings. Width, interval fraction, and positive value coverage should be judged jointly.

## 17. Research contributions

1. Construct a two-stop, four-span direct rolling forecast process with verifiable archiving targets and forecast issue times.
2. Systematic comparison of models and cross-site transfer through common target keys, matched controls, and homologous fit isolation.
3. Put constant zero, demand grouping, Hurdle, seasonal correction and temporal OOF combinations into a re-examineable experimental framework, demonstrating periods of gain and failure.
4. Record forecast uncertainty with time-isolated CQR, homogeneous period point models, block intervals, and group coverage.

## 18. Limitations and validation

| Topic | Evidence | Impact | Follow-up Verification |
|---|---|---|---|
| Archive coverage and zero values | Only confirm that archive grid and filename sessions can be reconciled hour by hour | Cannot distinguish between non-operational, non-archived and true low demand | Get operational and archive coverage logs |
| Source clock | The file name has no time zone, and the minimum historical spot check found telemetry delays and time differences | Cross-site calendar tags are only comparable under the source clock | Reconcile with trusted connectionTime and device logs |
| Sites and Periods | Two archived sites, same official test window, overlapping rolling training windows | Unable to extrapolate to all charging stations or treat rolling scores as independent samples | Third station and later windows frozen external evaluation |
| Occurrence diagnosis | The overall MAE is affected by a large number of true zero values | A low MAE of constant zero and a positive value recall of zero can be established at the same time | Pre-freeze the positive value loss and the actual alarm threshold |
| Window and gating | Rolling window ranking changes, mean shift from OOF to formal test input | Gating returns and expert weights may be sensitive to periods and features | Measure drift according to more preset windows and perform external revalidation |
| Prediction intervals | Point mass zeros, discrete counts, correlation hours, and distribution changes | In-calibration set coverage does not guarantee test nominal coverage, and overall values can mask grouping failures | Separate monitoring of zero/positive values and cross-site coverage |
| Modeling Goals and Latencies | Tags are archive start times, use completion hours to obtain immediate assumptions | Results cannot be directly interpreted as performance under energy, occupancy, or rollout delays | Obtain business goals and actual data arrival times |
| Same key ranking and different fitting windows | Experiment 09 retains separate calibration labels, and the unified point model uses the original protocol | The final ranking is used to describe frozen predictions and cannot be attributed to the model architecture alone among protocols | Another design of control comparison under the same fitting window and the complete common test set |

| Experiment | Verification Method | Status | Scope |
|---|---|---|---|
| 01 | Archived baseline and unified hourly line-by-line comparison | passed | Data source is consistent with hourly table SHA-256, baseline and official hourly shared forecasts and metrics |
| 01–08 | Unified readback of archive point indicators | passed | Recalculate 1,052 lines of official verification and test scores key by key, old files remain unwritten |
| 02 | Feature/time independent rerun | passed | Future Ridge rerun with tags perturbation, history column, availability and history |
| 03 | Numerical tolerance training rerun | passed | The original strict comparison shows a floating point mantissa difference. 6 tables passed, the maximum absolute difference is 2.49e-14, 5/5 image bytes are the same |
| 04 | Numerical tolerance training rerun | passed | The original strict comparison shows floating point mantissa difference. 8 tables passed, the maximum absolute difference is 3.02e-14, 10/10 image bytes are the same |
| 05 | Common window and transfer audit run as is | passed | Same byte hashes for all CSV, four graphs, and DOE report |
| 06 | Numerical tolerance training rerun | passed | The original strict comparison shows floating point mantissa difference. 12 tables passed, the maximum absolute difference is 4.55e-13, 11/11 picture bytes are the same |
| 07 | Save independent verification of predictions | passed | 270,420 rows, recalculating point values, occurrences, magnitudes, fits and time keys |
| 07 Supplements / 08 | Save predictions independent verification | passed | 183,414 rows, weights, rolling scores, paired resampling and training hashes |
| 09 | Independent readback and clean process rerun | passed | Full replay of 11 results files, perturbing labels for scoring only, verifying composite bounds for positive and negative CQR adjustments |

## 19. Conclusion

The project completed the closed loop from hourly file input, point prediction, cross-site, demand grouping to probability interval. Model selection depends on the loss of business concern; the empirical coverage of the concern group, time period and site should be confirmed before applying the interval. The final ranking describes the current two-station window, and still retains the experimental differences of each study.

## 20. Follow-up research

Prioritize access to trusted session times and operational metadata, and conduct frozen assessments of more sites and periods. A subsequent session-level stage verifies the raw telemetry and associated keys before comparing a simple model with short prefixes to a small sequence encoder. See [Stage 4 Readiness Assessment](STAGE4_READINESS_ASSESSMENT.md) for specific dependencies and first trial recommendations.
