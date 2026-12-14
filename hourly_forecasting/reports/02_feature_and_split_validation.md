# Stage 3 feature and temporal partitioning verification

## Prediction time point and information boundary

Following the source clock, time zone and operational coverage remain unknown. The target is Hourly Recorded Session-Start Counts. Define `y(s)` as the number of session starts recorded within `[s,s+1h)`. Let `t` be the starting point of the last completed hour, the actual release time `o=t+1h`. Assuming no reporting delay, `y(t)` is available in `o`. The label `y(t+h)` is constructed separately for each `h∈{1,3,6,24}`, with the target hour starting from `t+h` and ending at `o+h`. Recording `forecast_origin=t`, `forecast_issued_at=o`. For example, the last observation is 09:00–10:00 and is released at 10:00. The four target starting points are 10:00, 12:00, 15:00 and 09:00 the next day.

Rolling-Origin is updated hourly at the time of publication, using history that has ended and been observed at this time, including previous test hours. Fixed-Origin fixes the history at a release time, and does not get the true value revealed over time in this batch of predictions. This framework uses Rolling-Origin.

## 34 column input and Seasonal Naive

Reviewed the `make_features` implementation of Stage 2. The row index for Stage 2 is the start of the target interval `s`. Its `shift(1/24/168)` is `y(s−1)`, `y(s−24)`, `y(s−168)` respectively, and the rolling-mean column is `shift(1).rolling(24, min_periods=24)`. Rewritten in one-hour `s=t+1`, the four histories are listed below.

| Input columns | History definition shared across four horizons | Read offset by target index |
|---|---|---|
| `lag_1` | `y(t)` | `shift(h)` |
| `lag_24` | `y(t−23)` | `shift(h+23)` |
| `lag_168` | `y(t−167)` | `shift(h+167)` |
| `rolling_mean_24` | 24-hour average of `y(t−23)…y(t)` | `shift(h).rolling(24)` |

Preserve historical naming for reproducibility. After anchoring by `t`, `lag_24` actually refers to `t−23`, which means the starting point of the interval 24 hours from the real release time. This group maintains the four requirement characteristics of the historical protocol. The remaining 30 columns are calendar information for known target hours, including 23 hour indication columns, 6 week indication columns and weekend markers, all reading the source clock of `t+h`. Labels, temporal metadata and independent baseline predictions are saved separately, and `X` has only 34 columns for use by the model.

Seasonal Naive independently takes `y(t+h−24)`. 1/3/6/24 hours reference `t−23`, `t−21`, `t−18`, `t` respectively. These intervals all end at the time of publication or earlier. The reference hour for the 24-hour basis ends exactly at the time of publication.

## Temporal partitioning and first and last hours

Target times are allocated uniformly across Stage 2 Caltech calendar boundaries. The candidate training period is `[2018-05-08 00:00:00, 2020-02-24 23:00:00)`, the validation period is `[2020-02-24 23:00:00, 2020-07-15 00:00:00)`, and the testing period is `[2020-07-15 00:00:00, 2020-12-03 00:00:00)`. Actual input coverage and warm-up of each station shortens the available range. The training label must be completed before or at the same time as the first verification release time, and the validation label must be completed before or at the same time as the first test release time. Calibrate by subtracting `h−1` hours from the starting point of the next partition, and remove 0/2/5/23 tail targets of the previous partition at each boundary of 1/3/6/24 hours. Hours completed earlier within the test are available for subsequent rolling history entry.

Master strategy `exclude_partial` excludes candidates for marked target hours, as well as historical features or Seasonal Naive references to either boundary hour. The first and last rows remain in the original view. Samples without sufficient history are counted as warm-ups; hours beyond the specified target calendar are available for history but do not go into either target partition. Sensitivity policy `retain_sensitivity` allows marked boundary hours, otherwise consistent. The following table excludes statistics accumulated by four horizons with corresponding partitions, and the count is the number of candidate samples.

| Range | Site or Direction | Excluded Boundary Targets | Excluded Boundary History |
|---|---|---:|---:|
| same_site | Caltech | 4 | 4 |
| same_site | JPL | 8 | 4 |
| cross_site | Caltech->JPL | 8 | 4 |
| cross_site | JPL->Caltech | 8 | 4 |

## Cross-site common window

The common hour range is **2018-10-08 13:00:00 to 2020-12-02 23:00:00 (including the last hour, a total of 18,875 hours)**. Candidate training, validation, and testing of bidirectional schemes use the above common calendar. Training and verification are returned to the source site, and testing is returned to the target site. History is limited to the common sphere. When the original boundary of any station falls within a common range, both stations mark the hour together to ensure that the same target date is used in both directions under the main strategy. The common target test window of the main scheme is**2020-07-15 00:00:00 to 2020-12-02 22:00:00**, and the sensitivity window of the preserved boundary extends to 2020-12-02 23:00:00. Actual training, validation, and testing dates, release times, and label availability by horizon are shown in the summary CSV. Interfaces that use target history across sites can follow this framework, and strictly zero-shot futures should be limited to calendar input. At this stage, only the segmentation is verified.

| range | site or direction | h | train | validate | test |
|---|---|---:|---:|---:|---:|
| same_site | Caltech | 1 | 15,790 | 3,385 | 3,383 |
| same_site | JPL | 1 | 11,937 | 3,385 | 3,383 |
| same_site | Caltech | 3 | 15,786 | 3,383 | 3,383 |
| same_site | JPL | 3 | 11,933 | 3,383 | 3,383 |
| same_site | Caltech | 6 | 15,780 | 3,380 | 3,383 |
| same_site | JPL | 6 | 11,927 | 3,380 | 3,383 |
| same_site | Caltech | 24 | 15,744 | 3,362 | 3,383 |
| same_site | JPL | 24 | 11,891 | 3,362 | 3,383 |
| cross_site | Caltech->JPL | 1 | 11,937 | 3,385 | 3,383 |
| cross_site | JPL->Caltech | 1 | 11,937 | 3,385 | 3,383 |
| cross_site | Caltech->JPL | 3 | 11,933 | 3,383 | 3,383 |
| cross_site | JPL->Caltech | 3 | 11,933 | 3,383 | 3,383 |
| cross_site | Caltech->JPL | 6 | 11,927 | 3,380 | 3,383 |
| cross_site | JPL->Caltech | 6 | 11,927 | 3,380 | 3,383 |
| cross_site | Caltech->JPL | 24 | 11,891 | 3,362 | 3,383 |
| cross_site | JPL->Caltech | 24 | 11,891 | 3,362 | 3,383 |

## Automated testing and one-hour regression

Test A perturbs each partition to represent all true values after the starting point, and the characteristics and baseline remain unchanged. Test B checks the source and availability time of each input on 628,696 included sample rows, and recalculates values independently by timestamp. Test C fully checks the target partition, boundaries and label release time. Test D perturbs the target alone and checks that label changes are isolated from the predicted input. A–D covers two stations, four forecast horizons, two boundary strategies, and same-site and common-window plans. Test E fully checks 34 columns in one hour and the verified Stage 2 formula, reuses historical hyperparameters and replays Caltech Ridge without re-adjusting parameters. The maximum difference between the hourly original forecast and the saved baseline is Seasonal Naive 0, Ridge 0.

| Forecast version | Test range | n | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| seasonal_naive | Complete history split | 3,384 | 0.278664 | 0.713141 | -0.759365 |
| seasonal_naive | historical boundary sensitivity | 3,383 | 0.278155 | 0.712417 | -0.761252 |
| ridge_raw | Complete history segmentation | 3,384 | 0.670978 | 0.990752 | -2.395749 |
| ridge_raw | Historical boundary sensitivity | 3,383 | 0.670864 | 0.990732 | -2.406164 |
| ridge_nonnegative | Complete history split | 3,384 | 0.556070 | 0.956368 | -2.164141 |
| ridge_nonnegative | Historical boundary sensitivity | 3,383 | 0.555922 | 0.956337 | -2.173768 |

This table is a Stage 2 historical regression audit. The sensitivity row excludes testing the last hour on the frozen historical forecast. For the current one-hour indicator, see [Unified Training Experiment](03_tree_models_1h.md). The unified experiment will refit all learning models.

Run the following command in the Stage 3 root directory to review. The dependency follows `experiments/01_baseline_and_ridge/requirements.txt`.

```powershell
python -B experiments/02_feature_validation/run_validation.py --check-only
```

`config/feature_validation.yaml` references existing hourly data and one-hour configuration. A new script is added to construct an in-memory data set on demand and output two small review tables. No duplicate signature files are generated or the original hourly view is modified.
