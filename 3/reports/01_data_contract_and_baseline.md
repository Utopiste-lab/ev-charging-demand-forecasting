# Stage 3 data definition and unified one-hour benchmark

## Data definition

The target is **Hourly Recorded Session-Start Counts**. Based on the session start time of the archive file name, count the number of records for each site in the left-closed-right-open hour interval. Each archived CSV contains multiple pieces of telemetry for a source session. Independent evidence of operational coverage and physical vehicle arrival is required.

`data/processed/hourly_counts_v1.csv` maintains original site, timestamp, count and row order. The fields are `site`, `timestamp`, `session_start_count`, `clock_basis`, `timezone_status`, `coverage_status`, `is_first_hour` and `is_last_hour`. The time is `source_clock`, and the time zone and operational coverage are `unknown`. All zero values and peak values remain in the original view. The first and last hours may only cover part of the period, and the proven boundary strategy only limits the experimental sample.

| site | hour | start | last hour | zero hour | peak |
|---|---:|---|---|---:|---:|
| Caltech | 22,728 | 2018-05-01 00:00:00 | 2020-12-02 23:00:00 | 13,379 | 193 |
| JPL | 18,875 | 2018-10-08 13:00:00 | 2020-12-02 23:00:00 | 12,575 | 35 |

`data/processed/data_provenance.json` records input and configuration fingerprints when v1 was created. The current experiment uses the configuration of the unified protocol, and the hourly view and its original traceability files remain intact.

## Official one hour benchmark

Caltech uses the same 3,383 test targets as the full comparison, ranging from 2020-07-15 00:00:00 to 2020-12-02 22:00:00. Ridge first fits each candidate on 15,790 training samples, selects the best ones according to the original MAE on 3,385 validation samples, and then fits StandardScaler and Ridge from scratch to the same set of 19,175 final samples that match the time series. Select alpha as **3000**. Seasonal Naive takes the corresponding count of the previous 24 hours. The clipped version is retained as an independent prediction version.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE | Test R² | Negative test predictions |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 0.241950 | 0.882624 | 0.278155 | 0.712417 | -0.761252 | 0 |
| Ridge | 0.660019 | 1.047654 | 0.543987 | 0.814958 | -1.304751 | 1,202 |
| Ridge Clipped | 0.579314 | 1.029747 | 0.464961 | 0.792302 | -1.178387 | 0 |

The official benchmark files are [baseline_1h_unified.csv](../results/metrics/baseline_1h_unified.csv) and [baseline_predictions.csv](../results/tables/baseline_predictions.csv)], both filtered out by the results of [complete unified experiment](03_tree_models_1h.md). Old Stage 2 metrics are subject to historical review only. The benchmark entry calls the unified runner:

```powershell
python -B experiments/01_baseline_and_ridge/run_baseline.py --verify
```
