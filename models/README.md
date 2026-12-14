# Historical One-Hour Baselines

Completed Caltech's Seasonal Naive and Ridge Regression single-hour rolling forecasts. Results are from actual runs, with original data unmodified; no other models, multiple forecast horizons, or cross-site migrations are included in this phase.

## Results overview

On Caltech's common test set (2020-07-15 to 2020-12-02, 3,384 hours in total), Seasonal Naive's MAE/RMSE is 0.2787/0.7131, which is better than Ridge's 0.6710/0.9908. Ridge has a lower MAE on non-zero hours (0.9683 vs. 1.1413), but has a larger error on zero-valued hours, which account for 86.82% of the test set, and thus performs worse overall. Ridge produces 1,233 negative predictions (36.44%, lowest −0.9147), this time without truncation or rounding, and recorded as a limit of the linear model prediction count. The average count between training and testing dropped from 1.9006 to 0.1785 times/hour, and the observation completeness of long zero-value intervals, source timestamp semantics, and abnormal peaks still need to be verified, so these results only support preliminary comparisons under the current input and period.

## Check file list and usage

The archived input directory was an extracted `ACN-Data-Static-main` snapshot. It contained seven files across the two component output directories, a raw `time series data` directory, and system `.DS_Store` files. The original extraction and aggregation scripts, field documentation, and source README were absent from that input package.

| Original document | Actual content and inspection | This purpose |
|---|---|---|
| member1_outputs/session_start_times.csv | 59,583 rows; site, garage, session_start, file_name, file_path; no missing, no duplicate rows or duplicate paths | Recalculate the hourly count of each site, all match Member 2 |
| member1_outputs/data_summary.csv | 2 lines; Caltech 31,860, JPL 27,723, failed_files are all 0 | Check the number of sessions, number of files, start and end time |
| member1_outputs/unparsed_files.csv | Only site, file_path, reason headers, 0 rows | No reported time parsing failure; not equivalent to complete observation coverage |
| member2_outputs/hourly_counts.csv | 41,603 rows; hour, session_starts, site | Primary modeling input |
| member2_outputs/hourly_summary.csv | 2 rows; sample size, time, zero/non-zero, total, peak all agree with recalculation | Check hourly grid and scale |
| member2_outputs/long_zero_runs.csv | 97 lines; is_zero, start_hour, end_hour, hours, site; segment by segment recalculation is consistent | Mark the continuous zero count for at least 24 hours, and cannot directly identify shutdown or zero demand |
| member2_outputs/hourly_demand_profile.png | Viewed, Caltech reaches average peak at ~16h input clock, ~14h JPL | Support for introducing time-of-day features; not a verified local hour |

Also check that the original paths referenced by all session records exist, and the numbers of original `.csv.gz` files are 31,860 and 27,723 respectively. Only the contents of a small number of original compressed timing files were randomly checked, and all original sensor records were not re-parsed one by one; the object of this complete consistency check is the output of Member 1 and Member 2.

## Data quality and processing decisions

| site | hour range (input clock) | number of hours | zero hours | total number of sessions | ≥24h zero interval | longest zero interval |
|---|---|---:|---:|---:|---:|---:|
| Caltech | 2018-05-01 00:00—2020-12-02 23:00 | 22,728 | 13,379 | 31,860 | 53 | 287h |
| JPL | 2018-10-08 13:00—2020-12-02 23:00 | 18,875 | 12,575 | 27,723 | 44 | 550h |

- `hour` is initially read as a string, and the code is strictly parsed as time; `session_starts` is a non-negative integer, and `site` is a site string. There are no missing values in the three fields; there are no duplicate site/hour keys; the hour grid of each site is continuous and the values are not filled in by themselves.
- "No missing rows" only shows that Member 2's hourly grid is complete, but does not prove that there are valid observations every hour. No collection online log, missing mark or completeness description is provided, and the cause of zero values cannot be identified; the main experiment retains all zero values, does not interpolate, and does not filter out training or test samples with future zero intervals.
- Caltech’s longest zero interval is 2020-07-19 18:00—2020-07-31 16:00. 1,015 hours in the test set fell within a continuous zero interval of at least 24 hours; this marker is a post hoc diagnostic and is never used as input to the model.
- The total number of Caltech monthly sessions dropped from 722 in 2020-02 to 29 in April and 15 in May; the data shows obvious distribution changes that cannot be attributed to real demand changes or observation interruptions based on existing documentation alone. For monthly statistics, see `monthly_quality_summary.csv`.
- There were 193 peaks at 2018-12-06 06:00 and 99 peaks at 2018-09-24 22:00. 193 times correspond to 193 different file paths, which are not hourly aggregated repetitions; a spot check of the original records also revealed short-interval files with the same device prefix. This cannot be regarded as the arrival of 193 independent vehicles. This is retained and disclosed. The session split semantics should be verified later.
- CSV has no time zone; the original timing spot check shows `+00:00`, but there is no complete source description, so the input clock is retained and no local time zone conversion or daylight saving time correction is allowed. The filename time of a JPL sample is different from the first visible record time, so `session_start` is the session start agent amount defined by the existing stage and cannot be considered an independently verified actual arrival time.
- The first and last hours may only cover part of the observation time, and the main experiment is also retained; the current results are for the "number of recorded session starts" and are not equivalent to the true values of energy requirements or vehicle arrivals. JPL audit only, reserved for subsequent experiments.

## Experimental setup and leakage controls

Define `y[t]` as the number of sessions starting from the interval `[t,t+1h)`. A forecast is issued at time `t`, assuming that the count for `[t−1h,t)` has arrived in time: the latest available observation is `y[t−1h]`, and the forecast horizon predicted to the end of the interval is 1 hour. For example, if you predict 10:00–11:00 today at 10:00 today, Seasonal Naive takes the count from 10:00–11:00 yesterday, which is `y[t−24h]`; it does not predict the whole day in advance at once.

Ridge uses 34 features: hour one-hot encoding (23 columns), weekday one-hot encoding (6 columns), weekend or not, lag 1/24/168 hours, and the average of the past 24 completed hours `shift(1).rolling(24).mean()`. The set of categories is fixed in advance; the encoding is not learned with the full data. Targets, rolling averages, and lags are all aligned to target hours; the first 168 hours serve only as a historical warm-up, with both models evaluating from a common available target.

According to the chronological order of the 22,560 available targets, divided by `floor(0.70*n)` and `floor(0.85*n)` as boundaries without disturbing:

| Collection | Start Target Hour | Last Target Hour | Number of Samples | Average Count |
|---|---|---|---:|---:|
| Training | 2018-05-08 00:00 | 2020-02-24 22:00 | 15,791 | 1.9006 |
| Verification | 2020-02-24 23:00 | 2020-07-14 23:00 | 3,385 | 0.2151 |
| Test | 2020-07-15 00:00 | 2020-12-02 23:00 | 3,384 | 0.1785 |

Ridge's objective function is the sum of squared errors plus `alpha * ||w||²`, with no penalty for the intercept. For the candidate `alpha=[0.1,1,10,100,1000]`, only the training set is used to fit `StandardScaler` and Ridge to verify the minimum MAE selection of `alpha=1000` (validation MAE 0.665812); this parameter is located at the upper boundary of the candidate, and the search will not continue to be expanded at this stage and cannot be called the global optimal. The test set is only used for final evaluation; after selecting parameters, it is still only fitted on the training set, and the validation set is not incorporated into training.

Model parameters and normalizers were fixed during testing, and as the hour progressed, both models were able to use the then-revealed real observations of the previous hour. This is a rolling one-step estimate hour by hour, not a multi-step forecast from a fixed starting point. It is assumed that there is no data reporting delay; if there is actual delay, the lag of available data needs to be increased.

## Results and interpretation

| Model | MAE (times/hour) | RMSE (times/hour) | Number of negative forecasts | Forecast range |
|---|---:|---:|---:|---|
| Seasonal Naive, 24h period | 0.278664 | 0.713141 | 0 | 0—10 |
| Ridge，alpha=1000 | 0.670978 | 0.990752 | 1,233 | −0.914730—3.590471 |

MAE is the mean absolute error; RMSE is the square root of the mean square error and is more sensitive to larger errors. All indicators use untruncated, unrounded forecasts, and the test goals are exactly the same; negative numbers are not silently changed to zero.

The indicators inside and outside the `error_diagnostics.csv` non-zero hour, zero hour, and long zero intervals are only used for subsequent explanation and cannot be regarded as pre-identified groups during deployment. Even looking only at the 2,369 hours outside the long zero interval, the MAE/RMSE is still 0.3622/0.7989 for Seasonal Naive and 0.7026/1.0275 for Ridge; this is not a "clean test set" after removing unknown outages, nor does it eliminate coverage uncertainty. In the follow-up, priority will be given to verifying the collection coverage and time semantics, and then consideration will be given to non-negative prediction processing, normal operation period evaluation, and other models.

## Reproduction

The archived baseline run used Python 3.12.14. From the repository root, create an environment and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe models/train_baselines.py --data-root data/processed --output-dir rerun/stage2
```

The six required CSV inputs are included in `data/processed/`; the raw compressed telemetry archive is not required for this baseline. Dependencies are listed in the root `requirements.txt`. Use a separate output directory to preserve the archived results. Floating-point values may differ slightly across numerical-library builds.

After running, `model_results.csv`, `predictions.csv`, `model_comparison.png`, `validation_results.csv`, `error_diagnostics.csv`, `monthly_quality_summary.csv` and `data_audit.json` are generated. Missing data, illegal values, duplicate hours, broken hours, mismatched summaries will report errors, and will not make up or fill in the data on its own. `data_audit.json` saves the input SHA-256, fields, missing conditions, versions, characteristics and partition information.

`forecast_origin_last_observed_hour` of `predictions.csv` is the starting point of the last completed hour, `forecast_issued_at` is the actual issuing time, `target_hour` is the starting point of the target hour, `target_end` is the end of the target interval; `actual` is the real count, `seasonal_naive` and `ridge` is the original forecast, and the last column is a post hoc zero interval marker for diagnostic purposes only.

It has been independently checked that future target perturbations will not change previous features, that lag/rolling indexes are correct, and that predicted targets are consistent; MAE/RMSE is independently recalculated from saved predictions, and Ridge is recalculated using NumPy normal equations, with errors within 1e-9 tolerance. Model comparison diagrams were visually inspected.
