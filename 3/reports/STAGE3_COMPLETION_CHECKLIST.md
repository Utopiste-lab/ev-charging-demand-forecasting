# Stage 3 Completion Checklist

- [x] The constant zero benchmark covers two stations, four horizons, and same-site and cross-station targets, and saves zero/positive value grouping and occurrence indicators.
- [x] Experiment 09 Quantile versus point comparison overlays the main fixed window and uses the same target time points.
- [x] Separate partitioning of calibrations, strict purging of unreleased tags, frozen models and limited sample adjustments.
- [x] Point, quantile, interval and zero/positive indicators can all be recalculated from saved forecasts.
- [x] Three valid historical rolling tests, 24h and 168h block statistics.
- [x] Review Experiments 01–09, including key-by-key scoring readback of historical point predictions and important training reruns.
- [x] Independent computational verification and clean process replay of saved probability results.
- [x] Complete final research report, research index and Stage 4 readiness assessment.
- [x] Review 242 historical Stage 2/3 files SHA-256, old indicators and predictions are retained.
- [x] Review of path, size and nanosecond modification time of 59,585 original tree files, archive content not opened.
- [x] Save configurations, versions, reviewable split hashes and freeze lists.
- [x] Document time zone, coverage, group coverage, data range and time dependent constraints.

See `results/tables/stage3_final/experiment_replay_audit.csv` for reproduction review status and floating point tolerance. The final listing is `results/tables/stage3_final/final_artifact_manifest.csv`. Verification of the original archive is at the metadata level. Freeze for file manifest and SHA-256 verification, no change to file permissions.
