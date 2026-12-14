# Caltech and JPL cross-site prediction and matched same-site comparison

## Findings

- Among the original combinations of 12 learning models for **Caltech → JPL**, 4 MAEs were lower than the same-site control, and 4 RMSE were lower than the same-site control. The MAE difference ranges from -0.1885 to +0.3276, and the RMSE difference ranges from -0.2137 to +0.4047.
- Among the original combinations of 12 learning models from **JPL → Caltech**, 0 MAEs were lower than the same-site control and 0 RMSE were lower than the same-site control. The MAE difference ranges from +0.0490 to +0.7306, and the RMSE difference ranges from +0.0293 to +2.1019.

In the raw variant, the maximum MAE loss is Random Forest (+0.730583) for JPL → Caltech 24h, and the lowest difference occurs in Ridge (-0.188505) for Caltech → JPL 3h. The largest RMSE loss is JPL → Caltech 24h’s Random Forest (+2.101886, relative +266.46%). The two directions present different transfer costs. Negative values indicate that this index of transfer in this target window is lower than the matched same-site error.

## Experimental controls

Both directions and two sets of matched same-site controls use a common source clock history from 2018-10-08 13:00 to 2020-12-02 23:00, and the exact same 3,383 test target hours, ranging from 2020-07-15 00:00 to 2020-12-02 22:00. The models were fitted independently at 1, 3, 6, and 24 hours, and the final sample numbers were 15,322, 15,316, 15,307, and 15,253. Each group of three learning models fit eight candidates in the training section of the same station, select parameters according to the original validation MAE of the station, and then fit the available training and validation data from scratch. The two same-site comparisons independently selected parameters and fit, and did not feed their results back to the transfer model. Because some settings use the same samples, grids, and seeds from the same site, independent training with the same parameters is expected.

Migrated training labels only come from the source site. After the model is frozen, the completed history of the target station at the time of release is used as input. The Seasonal Naive of the target station takes the station record of the target hour minus 24 hours, and reuses it in the transfer of the target and the comparison with the same station. The calendar feature always uses the target source clock. Ridge normalization is learned only within the fitted row corresponding to the training station, and the tree model preserves the count scale. The test labels is connected only after the prediction is frozen. This experiment uses a rolling starting point of target history, a strictly zero-shot without target history would require an additional protocol.

Verified the available samples in the audit, each cutoff by horizon 0/2/5/23 hours, final fit timestamp and label hash, target key, and 34-column schema. By perturbing the first target test observation, the predictions of the 48 frozen models were unchanged row-by-row until that observation became available, and the actual impact on subsequent predictions was recorded. Both official same-site references use the same common history as the transfer, and the full published Caltech same-site results provide context only.

## Original results in both directions

| Orientation | h | Model | Transfer MAE | Transfer RMSE | Transfer R² | Same-site MAE | Same-site RMSE | Same-site R² |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Caltech → JPL | 1 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | 0.665386 | 1.388586 | 0.129323 |
| Caltech → JPL | 1 | Ridge | 0.686405 | 1.107445 | 0.446195 | 0.688186 | 1.113133 | 0.440492 |
| Caltech → JPL | 1 | Random Forest | 0.631230 | 1.137351 | 0.415882 | 0.574837 | 1.020020 | 0.530183 |
| Caltech → JPL | 1 | Gradient Boosting | 0.611827 | 1.081693 | 0.471652 | 0.573236 | 1.028563 | 0.522279 |
| Caltech → JPL | 3 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | 0.665386 | 1.388586 | 0.129323 |
| Caltech → JPL | 3 | Ridge | 0.939029 | 1.452627 | 0.047160 | 1.127534 | 1.409955 | 0.102319 |
| Caltech → JPL | 3 | Random Forest | 0.967513 | 1.922099 | -0.668258 | 0.639901 | 1.524756 | -0.049815 |
| Caltech → JPL | 3 | Gradient Boosting | 0.959690 | 1.828280 | -0.509375 | 0.683286 | 1.423590 | 0.084873 |
| Caltech → JPL | 6 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | 0.665386 | 1.388586 | 0.129323 |
| Caltech → JPL | 6 | Ridge | 0.991245 | 1.472030 | 0.021535 | 1.140224 | 1.419664 | 0.089913 |
| Caltech → JPL | 6 | Random Forest | 0.946056 | 1.782929 | -0.435423 | 0.630426 | 1.530004 | -0.057054 |
| Caltech → JPL | 6 | Gradient Boosting | 0.937479 | 1.647612 | -0.225807 | 0.725805 | 1.450613 | 0.049800 |
| Caltech → JPL | 24 | Seasonal Naive | 0.665386 | 1.388586 | 0.129323 | 0.665386 | 1.388586 | 0.129323 |
| Caltech → JPL | 24 | Ridge | 0.836336 | 1.250237 | 0.294175 | 0.976893 | 1.345590 | 0.182407 |
| Caltech → JPL | 24 | Random Forest | 0.788365 | 1.343044 | 0.185497 | 0.650248 | 1.556716 | -0.094285 |
| Caltech → JPL | 24 | Gradient Boosting | 0.723255 | 1.226819 | 0.320370 | 0.700083 | 1.330272 | 0.200915 |
| JPL → Caltech | 1 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | 0.278155 | 0.712417 | -0.761252 |
| JPL → Caltech | 1 | Ridge | 0.577956 | 0.838291 | -1.438612 | 0.528943 | 0.809011 | -1.271235 |
| JPL → Caltech | 1 | Random Forest | 0.358207 | 0.645801 | -0.447272 | 0.299593 | 0.576286 | -0.152469 |
| JPL → Caltech | 1 | Gradient Boosting | 0.376165 | 0.630365 | -0.378914 | 0.299338 | 0.567104 | -0.116036 |
| JPL → Caltech | 3 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | 0.278155 | 0.712417 | -0.761252 |
| JPL → Caltech | 3 | Ridge | 1.275645 | 1.620943 | -8.117773 | 0.764051 | 1.205695 | -4.044611 |
| JPL → Caltech | 3 | Random Forest | 0.923744 | 2.644406 | -23.266626 | 0.387317 | 0.839770 | -1.447222 |
| JPL → Caltech | 3 | Gradient Boosting | 0.879935 | 2.004686 | -12.945878 | 0.389585 | 0.786718 | -1.147787 |
| JPL → Caltech | 6 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | 0.278155 | 0.712417 | -0.761252 |
| JPL → Caltech | 6 | Ridge | 1.301315 | 1.647834 | -8.422799 | 0.846574 | 1.275604 | -4.646568 |
| JPL → Caltech | 6 | Random Forest | 1.039756 | 2.971405 | -29.639154 | 0.415923 | 0.897682 | -1.796394 |
| JPL → Caltech | 6 | Gradient Boosting | 1.009764 | 2.523122 | -21.091720 | 0.455874 | 0.888723 | -1.740853 |
| JPL → Caltech | 24 | Seasonal Naive | 0.278155 | 0.712417 | -0.761252 | 0.278155 | 0.712417 | -0.761252 |
| JPL → Caltech | 24 | Ridge | 1.099967 | 1.495699 | -6.763211 | 0.696845 | 0.929312 | -1.996927 |
| JPL → Caltech | 24 | Random Forest | 1.187172 | 2.890692 | -27.997247 | 0.456589 | 0.788806 | -1.159204 |
| JPL → Caltech | 24 | Gradient Boosting | 1.177938 | 2.540093 | -21.389908 | 0.485217 | 0.793623 | -1.185652 |

The table below includes applicable truncation variants in their respective comparisons, ranked separately by MAE and RMSE.

| Direction | h | Migrate the lowest MAE | Migrate the lowest RMSE | Match the lowest MAE on the same site | Match the lowest RMSE on the same site |
|---|---:|---|---|---|---|
| Caltech → JPL | 1 | Gradient Boosting truncation (0.6109) | Gradient Boosting truncation (1.0817) | Gradient Boosting truncation (0.5729) | Random Forest (1.0200) |
| Caltech → JPL | 3 | Seasonal Naive (0.6654) | Seasonal Naive (1.3886) | Random Forest (0.6399) | Seasonal Naive (1.3886) |
| Caltech → JPL | 6 | Seasonal Naive (0.6654) | Seasonal Naive (1.3886) | Random Forest (0.6304) | Seasonal Naive (1.3886) |
| Caltech → JPL | 24 | Seasonal Naive (0.6654) | Gradient Boosting Cutoff (1.2258) | Random Forest (0.6502) | Ridge Cutoff (1.3292) |
| JPL → Caltech | 1 | Seasonal Naive (0.2782) | Gradient Boosting truncation (0.6302) | Seasonal Naive (0.2782) | Gradient Boosting truncation (0.5666) |
| JPL → Caltech | 3 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| JPL → Caltech | 6 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |
| JPL → Caltech | 24 | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) | Seasonal Naive (0.2782) | Seasonal Naive (0.7124) |

The 1h transfer of Caltech→JPL can outperform the target station Seasonal Naive, and the 24h Gradient Boosting also leads the seasonal benchmark in RMSE. The overall winner for both 3h and 6h was destination station Seasonal Naive. JPL→Caltech’s 1h Gradient Boosting outperforms Seasonal Naive in RMSE while still having a higher MAE. Both indicators on the longer horizon are led by Seasonal Naive. The raw RMSE of 1h for the three learning models is lower than that of 3h and 6h in both directions. The 24h original RMSE of the three Caltech→JPL learning models are all lower than their respective 6h, and the error changes with the span are not monotonic.

## Transfer cost

The difference is the transfer minus the same station, a positive value indicates an increase in error, and the percentage uses the same station error as the denominator. The following table lists the raw variants. The CSV additionally contains truncated pairs of the three learned models. The difference between Seasonal Naive and the two protocols at the corresponding target station is zero.

| Orientation | h | Model | ΔMAE | Relative MAE | ΔRMSE | Relative RMSE |
|---|---:|---|---:|---:|---:|---:|
| Caltech → JPL | 1 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| Caltech → JPL | 1 | Ridge | -0.001781 | -0.26% | -0.005688 | -0.51% |
| Caltech → JPL | 1 | Random Forest | +0.056393 | +9.81% | +0.117331 | +11.50% |
| Caltech → JPL | 1 | Gradient Boosting | +0.038592 | +6.73% | +0.053130 | +5.17% |
| Caltech → JPL | 3 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| Caltech → JPL | 3 | Ridge | -0.188505 | -16.72% | +0.042672 | +3.03% |
| Caltech → JPL | 3 | Random Forest | +0.327612 | +51.20% | +0.397342 | +26.06% |
| Caltech → JPL | 3 | Gradient Boosting | +0.276404 | +40.45% | +0.404690 | +28.43% |
| Caltech → JPL | 6 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| Caltech → JPL | 6 | Ridge | -0.148979 | -13.07% | +0.052367 | +3.69% |
| Caltech → JPL | 6 | Random Forest | +0.315630 | +50.07% | +0.252925 | +16.53% |
| Caltech → JPL | 6 | Gradient Boosting | +0.211674 | +29.16% | +0.196999 | +13.58% |
| Caltech → JPL | 24 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| Caltech → JPL | 24 | Ridge | -0.140557 | -14.39% | -0.095352 | -7.09% |
| Caltech → JPL | 24 | Random Forest | +0.138117 | +21.24% | -0.213671 | -13.73% |
| Caltech → JPL | 24 | Gradient Boosting | +0.023172 | +3.31% | -0.103454 | -7.78% |
| JPL → Caltech | 1 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| JPL → Caltech | 1 | Ridge | +0.049012 | +9.27% | +0.029280 | +3.62% |
| JPL → Caltech | 1 | Random Forest | +0.058614 | +19.56% | +0.069515 | +12.06% |
| JPL → Caltech | 1 | Gradient Boosting | +0.076828 | +25.67% | +0.063261 | +11.16% |
| JPL → Caltech | 3 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| JPL → Caltech | 3 | Ridge | +0.511595 | +66.96% | +0.415249 | +34.44% |
| JPL → Caltech | 3 | Random Forest | +0.536427 | +138.50% | +1.804637 | +214.90% |
| JPL → Caltech | 3 | Gradient Boosting | +0.490350 | +125.86% | +1.217968 | +154.82% |
| JPL → Caltech | 6 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| JPL → Caltech | 6 | Ridge | +0.454741 | +53.72% | +0.372230 | +29.18% |
| JPL → Caltech | 6 | Random Forest | +0.623833 | +149.99% | +2.073723 | +231.01% |
| JPL → Caltech | 6 | Gradient Boosting | +0.553890 | +121.50% | +1.634399 | +183.90% |
| JPL → Caltech | 24 | Seasonal Naive | +0.000000 | +0.00% | +0.000000 | +0.00% |
| JPL → Caltech | 24 | Ridge | +0.403122 | +57.85% | +0.566387 | +60.95% |
| JPL → Caltech | 24 | Random Forest | +0.730583 | +160.01% | +2.101886 | +266.46% |
| JPL → Caltech | 24 | Gradient Boosting | +0.692721 | +142.77% | +1.746470 | +220.06% |

When judging which model transfer is more robust, you should look at both the absolute error and the matching difference. Smaller transfer differences may also result from higher same-site errors. The distribution of target stations in the two directions is different, and directly comparing the absolute MAE in the two directions will mix the count sizes of the two stations. Comparing differences and relative changes can answer the question of the impact of changing training sources at the respective target stations. Negative differences may reflect pattern differences, limited samples, or window-specific effects during the training periods of the two stations, and the specific reasons cannot be determined with the existing design.

## Deviation and distribution

Caltech averaged 0.1779 beats/hour during the co-testing period and JPL was 0.7455. The standard deviations are 0.5369 and 1.4884 respectively. Under this count difference, Caltech→JPL underestimation and JPL→Caltech overestimation are testable directional hypotheses. The table below reports the signed bias for each learned model, with positive values indicating overestimation. The direction of the deviation is based on the results of each row, and the difference in data size itself does not constitute a causal explanation.

| Orientation | Model | 1h | 3h | 6h | 24h |
|---|---|---:|---:|---:|---:|
| Caltech → JPL | Ridge | +0.071640 | +0.156713 | +0.181638 | +0.194316 |
| Caltech → JPL | Random Forest | +0.165293 | +0.339489 | +0.250613 | +0.226205 |
| Caltech → JPL | Gradient Boosting | +0.101242 | +0.311488 | +0.237779 | +0.170365 |
| JPL → Caltech | Ridge | -0.005397 | +1.173094 | +1.201027 | +0.792217 |
| JPL → Caltech | Random Forest | +0.112650 | +0.648218 | +0.759321 | +1.002285 |
| JPL → Caltech | Gradient Boosting | +0.119901 | +0.584029 | +0.738788 | +0.990655 |

- In the learning model of **Caltech → JPL**, 12/12 combinations are overestimated and 0/12 combinations are underestimated. Raw deviations range from +0.0716 to +0.3395 times/hour.
- In the learning model of **JPL → Caltech**, 11/12 combinations are overestimated and 1/12 combinations are underestimated. Raw deviation range is -0.0054 to +1.2010 times/hour.

The Caltech→JPL underestimation hypothesis was not supported by this set of original forecasts. JPL→Caltech Most combinations are overvalued, especially the 3h and 6h Ridge. The model uses both site history and calendar, there is no separate intervention scale in this experiment, and these deviations cannot be directly attributed to the difference in means between the two sites.

## Zero-count and positive-count hours

The four horizons of each target station share the same physical label. The grouping is used for post-mortem explanation and does not participate in the selection of arguments. The complete error grouping table includes migrated, same-site and clipped versions.

| direction | h | measured group | hours vs. scale | lowest raw MAE | lowest raw RMSE |
|---|---:|---|---|---|---|
| Caltech → JPL | 1 | zero | 2,361 (69.79%) | Seasonal Naive (0.2685) | Gradient Boosting (0.5988) |
| Caltech → JPL | 1 | positive | 1,022 (30.21%) | Ridge (1.2303) | Ridge (1.7003) |
| Caltech → JPL | 3 | zero | 2,361 (69.79%) | Seasonal Naive (0.2685) | Seasonal Naive (0.8624) |
| Caltech → JPL | 3 | positive | 1,022 (30.21%) | Ridge (1.5397) | Seasonal Naive (2.1597) |
| Caltech → JPL | 6 | zero | 2,361 (69.79%) | Seasonal Naive (0.2685) | Seasonal Naive (0.8624) |
| Caltech → JPL | 6 | positive | 1,022 (30.21%) | Ridge (1.5227) | Seasonal Naive (2.1597) |
| Caltech → JPL | 24 | zero | 2,361 (69.79%) | Seasonal Naive (0.2685) | Gradient Boosting (0.7639) |
| Caltech → JPL | 24 | positive | 1,022 (30.21%) | Ridge (1.2861) | Ridge (1.8868) |
| JPL → Caltech | 1 | zero | 2,938 (86.85%) | Seasonal Naive (0.1477) | Gradient Boosting (0.4563) |
| JPL → Caltech | 1 | positive | 445 (13.15%) | Gradient Boosting (0.9999) | Gradient Boosting (1.2831) |
| JPL → Caltech | 3 | zero | 2,938 (86.85%) | Seasonal Naive (0.1477) | Seasonal Naive (0.5257) |
| JPL → Caltech | 3 | positive | 445 (13.15%) | Ridge (0.8408) | Ridge (1.2055) |
| JPL → Caltech | 6 | zero | 2,938 (86.85%) | Seasonal Naive (0.1477) | Seasonal Naive (0.5257) |
| JPL → Caltech | 6 | positive | 445 (13.15%) | Ridge (0.8560) | Ridge (1.2194) |
| JPL → Caltech | 24 | zero | 2,938 (86.85%) | Seasonal Naive (0.1477) | Seasonal Naive (0.5257) |
| JPL → Caltech | 24 | positive | 445 (13.15%) | Ridge (0.9858) | Ridge (1.3881) |

The overall MAE is the two group MAE weighted by the sample proportions. The number of positive hours is smaller, but the contribution of large errors to RMSE can be higher. The meaning of a zero value is that there is no archived new session start record, and the zero value table cannot confirm whether the device is online.

Seasonal Naive has the lowest MAE at zero values for all spans in both directions. The MAE winners at the right hour are different, each horizon of Caltech→JPL is led by Ridge, 1h of JPL→Caltech is led by Gradient Boosting, and the remaining spans are led by Ridge. These results explain that a model may be more accurate at positive hours, but lag behind in the overall ranking due to errors at zero hours.

## Non-nonnegative clipping

The following table shows the total number of negative predictions before truncation and the error range for four lead quantities in the same direction. For non-negative targets, moving negative predictions to zero reduces the absolute sum-squared error for that hour, and already non-negative predictions remain at their original values. The original value and the truncated value are stored in the hourly prediction table at the same time.

| Direction | Model | Total number of negative predictions | Truncated minus raw MAE | Truncated minus raw RMSE |
|---|---|---:|---|---|
| Caltech → JPL | Ridge | 2,360 | -0.080161 to -0.015863 | -0.018197 to -0.001523 |
| Caltech → JPL | Random Forest | 0 | +0.000000 to +0.000000 | +0.000000 to +0.000000 |
| Caltech → JPL | Gradient Boosting | 1,206 | -0.007804 to -0.000976 | -0.001066 to -0.000031 |
| JPL → Caltech | Ridge | 2,318 | -0.160402 to +0.000000 | -0.096787 to +0.000000 |
| JPL → Caltech | Random Forest | 0 | +0.000000 to +0.000000 | +0.000000 to +0.000000 |
| JPL → Caltech | Gradient Boosting | 1,897 | -0.021077 to -0.001406 | -0.001674 to -0.000156 |

## Limitations and Reproduction

Conclusions are limited to two archive sites and this testing window. The time zone is unknown, the common source clock label cannot prove to be in the same local time, and calendar distribution differences need to be interpreted accordingly. Ongoing operational coverage is unknown, and archived counts do not equate to actual vehicle arrivals or electricity usage. Rolling reasoning assumes that full hour counts are available in time. No scale conversion or calibration was done with the target test mean. R² is defined by the target test mean, with negative values indicating a higher squared error compared to that reference. All results are single-window point estimates.

There are 4 groups of Ridge independent parameter selections that hit the upper bound of the α grid of 30,000. The results correspond to the predetermined grid at this stage, and it cannot be concluded that stronger regularization is unhelpful. 16/24 of the original cross-site learning model combinations had negative test R².

Charts are recalculated by placement forecasts and indicators. The Actual vs. Forecast chart shows both directions as daily averages over 1h and 24h, with hourly results covering all four horizons. Python 3.12.10, scikit-learn 1.8.0, pandas 3.0.2, NumPy 2.4.4. Re-execute and check non-timing data with chart hash:

```powershell
python -B experiments/06_cross_site_training/run_cross_site.py --verify
```
