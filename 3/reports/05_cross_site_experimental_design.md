# Cross-site generalization experiment design and verification

**It is recommended to enter the training stage.** Caltech→JPL and JPL→Caltech both have the same set of hourly paired targets, sufficient warm-up history, and time-trimmed origin samples. At this stage, data and interface verification are completed, the model is not fitted, and cross-site prediction indicators are not calculated.

## Common timeline and boundaries

The common range is independently obtained from the two site indexes of the processed data **2018-10-08 13:00:00 to 2020-12-02 23:00:00**, a total of**18,875 hours** inclusive. There are no missing or repeated times in the full range and common range of each station, the hour grid is continuous, and the requirements are all non-negative integers. Caltech totaled 22,728 hours and JPL totaled 18,875 hours. The common start is marked by JPL only as the original first hour, and both stations mark the common end as the original last hour. Two common boundaries are treated as joint markers. Formal samples exclude situations where these boundaries are targets or necessary historical inputs. The original view retains all values and markers.

The official test target is **2020-07-15 00:00:00 to 2020-12-02 22:00:00**, each station, each direction, and each horizon is the same**3,383 hours**, which is consistent with the published Caltech same-site experiment key by key. The common history is sufficient to construct three lags, 24-hour windows, and seasonal benchmarks. The first available training target moves with the span, and the earliest common hour used to construct the history does not span the common range. The identified head and tail markers indicate that there may only be partial coverage, with operational coverage for the remaining hours of the site still unknown.

## Bidirectional temporal partitioning

The times in the table below are the starting point of the target hour, and the last hour is included in the interval. Training and validation come from the left side of the arrow, testing comes from the right side. Inherit the verification starting point 2020-02-24 23:00 and the testing starting point 2020-07-15 00:00, and use the same calendar in each direction. When publishing, tap the target hour minus h−1 hour. The source station training label must be available before or at the same time as the first verification release time, and the source site parameter selection and final fitting labels must be available before or at the same time as the first target test release time.

| Direction | h | Source site training | Source site verification | Target site test |
|---|---:|---|---|---|
| Caltech->JPL | 1 | 2018-10-15 14:00:00 to 2020-02-24 22:00:00 (11,937) | 2020-02-24 23:00:00 to 2020-07-14 23:00:00 (3,385) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| JPL->Caltech | 1 | 2018-10-15 14:00:00 to 2020-02-24 22:00:00 (11,937) | 2020-02-24 23:00:00 to 2020-07-14 23:00:00 (3,385) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| Caltech->JPL | 3 | 2018-10-15 16:00:00 to 2020-02-24 20:00:00 (11,933) | 2020-02-24 23:00:00 to 2020-07-14 21:00:00 (3,383) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| JPL->Caltech | 3 | 2018-10-15 16:00:00 to 2020-02-24 20:00:00 (11,933) | 2020-02-24 23:00:00 to 2020-07-14 21:00:00 (3,383) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| Caltech->JPL | 6 | 2018-10-15 19:00:00 to 2020-02-24 17:00:00 (11,927) | 2020-02-24 23:00:00 to 2020-07-14 18:00:00 (3,380) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| JPL->Caltech | 6 | 2018-10-15 19:00:00 to 2020-02-24 17:00:00 (11,927) | 2020-02-24 23:00:00 to 2020-07-14 18:00:00 (3,380) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| Caltech->JPL | 24 | 2018-10-16 13:00:00 to 2020-02-23 23:00:00 (11,891) | 2020-02-24 23:00:00 to 2020-07-14 00:00:00 (3,362) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |
| JPL->Caltech | 24 | 2018-10-16 13:00:00 to 2020-02-23 23:00:00 (11,891) | 2020-02-24 23:00:00 to 2020-07-14 00:00:00 (3,362) | 2020-07-15 00:00:00 to 2020-12-02 22:00:00 (3,383) |

| Direction | h | Source station final fitting | Boundary elimination training/validation | Last fitting label available time point | First target test release | Final timestamp hash prefix |
|---|---:|---:|---:|---|---|---|
| Caltech->JPL | 1 | 15,322 | 0 / 0 | 2020-07-15 00:00:00 | 2020-07-15 00:00:00 | ad4e0cbd369f |
| JPL->Caltech | 1 | 15,322 | 0 / 0 | 2020-07-15 00:00:00 | 2020-07-15 00:00:00 | ad4e0cbd369f |
| Caltech->JPL | 3 | 15,316 | 2 / 2 | 2020-07-14 22:00:00 | 2020-07-14 22:00:00 | 588b6e716a68 |
| JPL->Caltech | 3 | 15,316 | 2 / 2 | 2020-07-14 22:00:00 | 2020-07-14 22:00:00 | 588b6e716a68 |
| Caltech->JPL | 6 | 15,307 | 5 / 5 | 2020-07-14 19:00:00 | 2020-07-14 19:00:00 | 1c00ec712bf9 |
| JPL->Caltech | 6 | 15,307 | 5 / 5 | 2020-07-14 19:00:00 | 2020-07-14 19:00:00 | 1c00ec712bf9 |
| Caltech->JPL | 24 | 15,253 | 23 / 23 | 2020-07-14 01:00:00 | 2020-07-14 01:00:00 | 5fa653f4d1be |
| JPL->Caltech | 24 | 15,253 | 23 / 23 | 2020-07-14 01:00:00 | 2020-07-14 01:00:00 | 5fa653f4d1be |

Each plan only constructs one final fitting sample of the source site, which is shared by Ridge, Random Forest and Gradient Boosting. The full hash is calculated with one ISO string per row of ordered timestamps and is stored in row `final_refit` of the shard table. The final fitted samples for Caltech's existing same-site experiments are 19,175, 19,169, 19,160, 19,106, which are longer than the cross-site co-period due to their earlier history. If the transfer cost is subsequently quantified, the target station's own reference should be fitted in the same common training window, and then compared with the same target. Original Caltech published scores provide context.

## Features, isolation and model schemes

- Use existing 34 columns and existing missing handling. The four columns of demand history take y(t), y(t−23), y(t−167) and the average value of the past 24 hours as of t respectively. A 30-column source clock calendar of target hours generated from a known time index. The fields and order, types and definitions of the two sites are consistent, there are no missing available rows, and site IDs are not used.
- The source station provides X and y for training, validation and final fitting separately. The target station prediction portal only receives feature, release time, and independent seasonal benchmarks. When predicting the current target, only the target station requirements that have been completed and reached at the time of release participate in the historical features. A rolling starting point allows earlier test observations to be used for later predictions; a fixed starting point freezes history at the same cutoff point. This solution is a cross-site transfer using target history. Strict zero-shot without target history requires a separate protocol with only inputs known in advance.
- Target station Seasonal Naive uses y_target(t+h−24). The references of 1/3/6/24h are target stations t−23, t−21, t−18, t respectively. Synchronously replace the reference history source when the direction changes.
- The next stage can reuse the candidate selection and refitting components from the formal unified pipeline, using existing parameter candidates and the same seeds. All learning models only use the source site to verify MAE parameters, and are finally refitted only on the released source site for training and verification. Ridge's StandardScaler learns from the corresponding source station fitting samples and freezes them for transforming target features. The tree model retains the original units. No new normalization is currently added, and any target station test statistics may not be used for scaling, feature selection, parameter adjustment, or calibration.
- After candidate selection and final fit, freeze the model, target keys and predictions before concatenating the target ground truth and use `src/evaluation.py` to calculate MAE, RMSE, R². Delivering 32 primary combinations of a 2 direction × 4 lead × 4 model, with non-nonnegative clipping of negative predictions as the secondary variant. Actual fit keys were recorded model by model and compared to SHA-256 for this review. Use the same target key for the target historical baseline.

## Record distribution between two stations

Standard deviation is defined using the sample. Quantiles use linear interpolation, and the full CSV also includes P10/P25/P50/P75/P90, hourly and weekly groupings, weekend groupings, and count interval frequencies. Commonly archived descriptions containing bounded raw rows, formal tests and 1h fit statistics by available key. Descriptive test statistics are used only to record distributions and do not feed back into model design or normalization.

| Scope | Site | Hourly | Mean | Median | Standard Deviation | Maximum | Zero Value | Positive Value | P95 / P99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_archive | Caltech | 22,728 | 1.4018 | 0 | 3.1461 | 193 | 58.87% | 41.13% | 7 / 13 |
| full_archive | JPL | 18,875 | 1.4688 | 0 | 4.0737 | 35 | 66.62% | 33.38% | 6 / 24 |
| common_archive | Caltech | 18,875 | 1.0144 | 0 | 2.6481 | 193 | 65.85% | 34.15% | 5 / 11 |
| common_archive | JPL | 18,875 | 1.4688 | 0 | 4.0737 | 35 | 66.62% | 33.38% | 6 / 24 |
| common_refit_1h | Caltech | 15,322 | 1.1693 | 0 | 2.8342 | 193 | 61.68% | 38.32% | 6 / 11 |
| common_refit_1h | JPL | 15,322 | 1.6252 | 0 | 4.4304 | 35 | 65.98% | 34.02% | 7 / 24 |
| test_targets | Caltech | 3,383 | 0.1779 | 0 | 0.5369 | 10 | 86.85% | 13.15% | 1 / 2 |
| test_targets | JPL | 3,383 | 0.7455 | 0 | 1.4884 | 11 | 69.79% | 30.21% | 4 / 7 |

Within the common filing, JPL has a higher mean than Caltech (1.4688 vs. 1.0144) and a higher proportion of zero values (66.62% vs. 65.85%). This suggests that looking only at averages misses distributional differences. The average values for the common test period are 0.7455 for JPL and 0.1779 for Caltech, and the proportions of zero values are 69.79% and 86.85% respectively. Maximum, quantile, and standard deviation provide different magnitude information. Both peak and long zero periods are retained, and the source and true operating status cannot be confirmed by these statistics.

| Scope | Site | Source clock highest daily average | highest weekly average | weekday average | weekend average |
|---|---|---|---|---:|---:|
| common_archive | Caltech | 16:00 (4.276) | Four (1.305) | 1.236 | 0.459 |
| common_archive | JPL | 14:00 (9.457) | Two (2.159) | 1.995 | 0.147 |
| test_targets | Caltech | 23:00 (0.429) | Two (0.198) | 0.187 | 0.154 |
| test_targets | JPL | 13:00 (2.922) | Three (1.133) | 1.010 | 0.078 |

Historical input may also be offset. The table below shows an example of 1h demand lag and rolling mean, corresponding to the final fitting input of the source station and the test input of the target station in each direction. The full table covers four historical characteristics, four horizons, two-way, and two sample roles. This comparison varied both site and time, and the entire difference cannot be attributed to site. The common filing and matching test windows above can aid in this determination.

| Direction | Role | Site | Features | Mean | Standard Deviation | Zero Value |
|---|---|---|---|---:|---:|---:|
| Caltech->JPL | historical_source_refit | Caltech | lag_1 | 1.1695 | 2.8342 | 61.67% |
| Caltech->JPL | historical_source_refit | Caltech | rolling_mean_24 | 1.1713 | 0.9624 | 9.17% |
| Caltech->JPL | historical_target_test | JPL | lag_1 | 0.7455 | 1.4884 | 69.79% |
| Caltech->JPL | historical_target_test | JPL | rolling_mean_24 | 0.7456 | 0.5013 | 6.56% |
| JPL->Caltech | historical_source_refit | JPL | lag_1 | 1.6259 | 4.4309 | 65.98% |
| JPL->Caltech | historical_source_refit | JPL | rolling_mean_24 | 1.6252 | 1.3125 | 8.27% |
| JPL->Caltech | historical_target_test | Caltech | lag_1 | 0.1779 | 0.5369 | 86.85% |
| JPL->Caltech | historical_target_test | Caltech | rolling_mean_24 | 0.1773 | 0.1482 | 17.09% |

## Automated verification

| Test | Verify content | Pass plan |
|---|---|---:|
| A | Perturbs all current test labels of the target station, and the three sets of fitting inputs of the source station remain unchanged line by line. | 8/8 |
| B | Check the values and completion times of the target station lag and rolling window line by line, and perform future perturbations and label perturbations on the representative starting point. | 8/8 |
| C | Verify the release time constraints of training and validation labels and the number of eliminations in each horizon. | 8/8 |
| D | Both directions and the official station 1/3/6/24h test calendar are the same key by key. | 8/8 |
| E | The fitting data structure only receives supervised input from the source site, and checks the source of labels and features line by line. The estimator has not been called yet. | 8/8 |
| F | The baseline for target-by-target verification is the record of the previous day at the target station, and it is verified that there are actual differences in the references between the two stations. | 8/8 |
| G | Exactly identical 34-column schema, type, and calendar definitions for both sites, no site ID or non-limited input. | 8/8 |

A total of 56 items were verified. A and E demonstrate data routing and isolation in the preparation phase, the actual training phase still has to record the samples received by the estimator and re-enforce the constraints. Plan-by-plan evidence, feature offsets, and split hashes are delivered with CSV. Here's how to run it.

```powershell
python -B experiments/05_cross_site_audit/audit_common_window.py --verify
```

## Unresolved matters

Both stations still use `source_clock`, and the time zone and operational coverage are unknown. Identical source clock labels cannot prove being at the same local time, and calendar feature transfer may be affected by unidentified clock differences. The hourly tag represents the number of session starts for archived records. The rolling forecast assumes that the last completed hour's count has arrived at the time of publication; if reporting delays are discovered, feature and tag availability times for both sites need to be re-validated, including a reference to 24h Seasonal Naive being available at the time of publication. Distribution differences may affect transfer performance, and actual generalization performance requires training and set aside evaluation for confirmation.
