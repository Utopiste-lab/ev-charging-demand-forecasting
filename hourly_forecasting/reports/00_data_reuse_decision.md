# Stage 2 data reuse decision

**Select Option B (Reuse After Fixing).** The session and hour counts of both sites cover all listed records in the local static snapshot and can be directly used as read-only input for Stage 3. Fixes focus on Stage 3 source and time metadata, predictive features, slicing and scoring. There is currently no evidence requiring rewriting of session starting points or hour counts. Limited spot checks of Option C have been completed for this review.

## Reusable output

| Question | Decision and basis |
|---|---|
| Is Caltech complete? | Yes, according to the local static snapshot definition. 31,860 unique source files, 31,860 line sessions, 22,728 continuous target hours. The first hour is 2018-05-01 00:00, and the last hour is 2020-12-02 23:00. |
| Is JPL complete | **Yes, there is already JPL hourly data that can be read directly.** In the same `member2_outputs/hourly_counts.csv`, `site=JPL` has 18,875 consecutive hours, from 2018-10-08 13:00 to 2020-12-02 23:00, totaling 27,723. Session tables are fully reproducible hour by hour, with complete site rebuilds. |
| Does it mean that the site coverage is complete | The two stations only confirmed that static snapshots and continuous grids have been recorded. Separate data is required for pre-snapshot filtering, acquisition omissions, site operations, and first and last hour coverage. |
| Direct reuse | `member1_outputs/session_start_times.csv` and two session summaries, `member2_outputs/hourly_counts.csv` and summary. Referring to the top-level file, the internal `inputs` copy is byte-for-byte identical. Long zero tables are used for post-event quality reporting. |
| Reusable code and results | Reuse validation logic from `audit_inputs`, MAE/RMSE formulas from `scores`, fixed calendar categories, Ridge Pipeline, and one-hour Seasonal Naive. Original Caltech forecasts, partitions, and indicators are retained for regression baseline. Multi-forecast horizon rewrite demand feature index, cross-site reconstruction and joint segmentation. |
| Are there reusable features or split files? | No independent feature table or line-by-line train/validation/test list. Caltech hourly boundaries can be restored from JSON, saved test keys and scripts. Stage 3 derives features and segmentation from hourly table by frozen configuration. |

## Stage 3 data revisions

1. Generate a small, versioned hourly view at `hourly_forecasting/data/processed/`. Keep the original hour key and count, and add the minimum necessary fields such as `clock_basis`, boundary hour, and coverage status. The coverage status without external evidence is `unknown`, which also records whether the origin is observed. Save source paths, count definitions, input SHA-256, and evidence levels separately. Keep zero values and peak values. The old session path is retained as a traceback field, with the configuration location specifying the original root.
2. Conditional time revision. The telemetry of the existing 10 samples is in UTC, the file names have no time zone and the first telemetry is delayed. By default, the source clock common to both stations continues to be used. Versioning is mapped to UTC and `America/Los_Angeles` only after obtaining a trusted publisher statement or session reconciliation with time zone `connectionTime`. If you only need to clarify the time zone or rebuild calendar characteristics, reuse the existing session name or hour data. When reconciliation reveals that the actual times are different and re-bucketing is necessary, the affected window will be recalculated using the confirmed session starting point.
3. Save the regression control of the original one-hour forecast, and Stage 3 outputs a single column or separate version of `prediction_raw` and `prediction_nonnegative`. Record the reason for repair, verification results and differences before and after. Multi-forecast horizon, cross-site and R² are generated using new code, the original Caltech MAE/RMSE was only a known Stage 2 protocol.

## Raw-data spot checks

Only enumerate the file name list to do full two-way reconciliation, and stream the following 10 gzip CSV contents. Not decompressed on disk, the number of raw content reads required for subsequent main experiments is **0**. Each file is located at the corresponding `raw_data/caltech/California_Garage_01` or `raw_data/jpl/Arroyo_Garage_01`.

| Site | File Name | Why Check |
|---|---|---|
| Caltech | `2-39-92-442-2018-05-01T00-31-55-766923.csv.gz` | First archive session, checking time column, UTC and normal multi-row telemetry. |
| Caltech | `2-39-138-29-2020-07-19T17-09-48-236780.csv.gz` | The last start record before the zero interval of 287 hours, check whether the telemetry crosses the interval. |
| Caltech | `2-39-131-30-2020-07-31T17-57-59-470037.csv.gz` | The first start record after the 287-hour zero interval, check the recovery and telemetry time difference. |
| Caltech | `2-39-78-365-2018-12-06T06-38-14-263524.csv.gz` | 193 One of the dense files on the same equipment in Peak, checking status, power and interval length. |
| Caltech | `2-39-78-365-2018-12-06T06-38-19-138732.csv.gz` | Adjacent records of the previous file, check if time overlaps. |
| Caltech | `2-39-78-364-2018-09-24T22-00-32-895673.csv.gz` | 99 Representative files of devices with the highest proportion of peaks. |
| Caltech | `2-39-78-364-2018-09-24T22-00-46-965841.csv.gz` | Adjacent records from the previous file, checking if short events are repeated. |
| JPL | `1-1-179-797-2018-10-08T13-01-33-541148.csv.gz` | The earliest record, verifying the difference between the field of another station and the source starting point and the first telemetry. |
| JPL | `1-1-193-819-2020-04-08T14-43-36-029073.csv.gz` | The last file before the 550-hour zero interval, checking if there is still in-interval telemetry. |
| JPL | `1-1-193-827-2020-05-01T13-24-44-384802.csv.gz` | First file after the 550-hour zero interval, checking recovery for time alignment. |

Spot checks support counting session starts by archived records and discover source files with short events, empty fields, and telemetry delays. The sample was not used for census anomaly rates. Larger decompression also cannot make up for files that were missed before the snapshot was released, or prove that the long-term device is online. If the cause of the zero value needs to be confirmed later, priority is given to requesting the device/ETL coverage logs of these two windows, or obtaining trusted session records that can be reconciled. If there is a lack of validation for a site or window, a time parsing error, or a new target definition, then consider Option D, and be limited to the affected site, date, or device.

## Selection basis

Option A is sufficient to reproduce historical one-hour results. The target clock, data quality semantics, multi-span features and cross-site temporal partitioning need to be adjusted later, so Option B is adopted overall. Option C supplements this evidence and clarifies the questions that the sample can answer. Both sites have complete snapshot derivation, and the available evidence does not support Option D.

[Review Report](00_stage2_audit.md) · [Implementation Plan](00_stage3_implementation_plan.md)
