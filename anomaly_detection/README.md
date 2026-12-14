# Session-Level Current Anomaly Detection

This experiment screens the first 10 minutes of charging-session current for records that warrant review. Inputs use the existing strict-prefix protocol on a 5-second grid. Both sites retain their chronological partitions and linked-record groups. A frozen TCN produces a 64-dimensional representation for each record.

## Experimental design

- **Primary cohort (`strict_prefix`).** Compare current statistics, masked-reconstruction TCN embeddings, and missingness-only features. Each input uses the same Isolation Forest configuration, fitted separately at each site. Current statistics describe directly measured current levels, quantiles, whole-window and final-segment trends, zero-current frequency, adjacent-sample jumps, curvature, and consecutive low-current duration. The missingness control uses the fraction without direct observations, interpolation fraction, longest missing run, and leading/trailing missing-run lengths.
- **Matched cohort (`matched_h10`).** Add a forecasting-pretrained TCN on the common cohort used for the pretraining-objective comparison. Refit detectors and recalibrate thresholds for all four inputs on this cohort. Inclusion requires sufficient telemetry during the subsequent 10 minutes so that methods can be compared on identical records; scoring still uses only the initial 10-minute prefix.
- **Exploratory local waveform score (`Local waveform`).** This baseline was added after inspecting the first results. It scans segments of 10, 20, 40, and 60 seconds. Direct current measurements in the 30 seconds on either side estimate the reference level. The numerator is the segment RMSE relative to that level; the denominator is 1 A plus within-flank variation and the difference between flank means. Each flank requires at least five direct observations, and at least 75% of the segment must be directly observed. The maximum score and its location are retained. Thresholds use original validation records only. Results are exploratory because this baseline was added after the initial test analysis.
- **Thresholds.** Set an approximately 1% validation alert budget separately for every site and method. Test alerts use the fixed threshold and a strict greater-than comparison; ties can yield a validation alert rate below 1%. Alerts identify review candidates. Recorded-test alert rates use all included test records as the denominator.
- **Paired synthetic evaluation.** Select at most one test record per known linked group, with a stable segment containing at least 22 consecutive direct observations, a minimum current of 4 A, and a range no greater than 1.5 A. Sample up to 1,000 records per site. All methods use the same records and perturbation locations, and only directly measured samples are changed. Interruptions multiply 40 seconds of current by 0.4 or 0.05. Upward pulses add 3 A or 8 A for 10 seconds. Oscillations introduce 10-second dips at offsets 0, 20, and 40 seconds, multiplying the affected current by 0.65 or 0.2. Observation masks remain fixed, and modified signals are rescored with the same frozen encoder.
- **Case review.** At each site, sample up to three records from each group: agreement between the two signal-based Isolation Forests, disagreement between them, missingness-only alerts, local-waveform-only alerts, and random unflagged records. Avoid repeated linked groups across categories. Orange shading indicates missing direct observations, gray crosses indicate existing interpolations, and purple marks the segment selected by the local waveform score. Time is measured from the first telemetry timestamp.

## Reproduction

Run from the repository root in the existing experiment environment:

```powershell
& 'session_modeling/experiments/04_self_supervised_benchmark/.venv_cuda/Scripts/python.exe' -B -X utf8 'anomaly_detection/run_experiment.py'
& 'session_modeling/experiments/04_self_supervised_benchmark/.venv_cuda/Scripts/python.exe' -B -X utf8 'anomaly_detection/run_budget_analysis.py'
```

The scripts require Python 3.12, NumPy, pandas, SciPy, scikit-learn, Matplotlib, PyYAML, and PyTorch, together with the strict-prefix caches, pretraining configuration, and frozen models from `session_modeling/`. These supporting assets are not all included in this repository. If archived embeddings cannot be reproduced at the current numerical precision, the scripts recompute embeddings for the same records using the frozen weights, so that original and perturbed inputs share the same inference precision. See the experiment manifest for the environment, cohort hashes, and model-file hashes.

## Results

| File | Contents |
| --- | --- |
| [Results report](RESULTS.md) | Findings, case review, and limitations |
| [Recorded-test summary](tables/real_alert_summary.csv) | Thresholds, validation/test alert rates, and score–missingness correlations by site and method |
| [Record rankings](tables/real_scores.csv) | Scores, validation percentiles, rankings, and alerts for each test record |
| [Synthetic evaluation summary](tables/synthetic_summary.csv) | Detection and newly flagged rates by site, method, perturbation, and severity |
| [Paired synthetic results](tables/synthetic_pairs.csv) | Scores, alerts, and perturbation locations before and after modification |
| [Alert-budget sensitivity](tables/alert_budget_tradeoff.csv) | Simulated-anomaly detection and recorded-test review workload at different validation alert budgets |
| [Review sample](tables/review_sample.csv) | Record IDs, rankings, missingness, and method-specific alerts for the plotted cases |
| [Figures](figures/) | Case waveforms, perturbation detection rates, and recorded-test alert rates |
| [Experiment manifest](experiment_manifest.json) | Environment, training/test cohorts, and source-file fingerprints |

Metrics are computed per record. Synthetic detection rates apply to the selected stable prefixes and the specified perturbations. Estimating equipment-fault detection accuracy requires independently supported fault labels.
