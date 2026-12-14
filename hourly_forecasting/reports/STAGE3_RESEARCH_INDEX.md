# Stage 3 Research Index

The data entry is `data/processed/hourly_counts_v1.csv`. For time and label convention, see `config/data_contract.yaml`. The whole process takes source_clock, and the time zone and actual coverage are unknown. The official results and reproduction entry are as follows.

| Stage | Research Report | Run or Review Entry |
|---|---|---|
| Archive Review | [Stage 2 Review](00_stage2_audit.md) · [Reuse Decision](00_data_reuse_decision.md) | Stage 2 Read-Only Source vs. Stage 3 Data Source JSON |
| 01–03 | [Data Contract](01_data_contract_and_baseline.md) · [Features/Segmentation](02_feature_and_split_validation.md) · [Unity 1h](03_unified_1h_revision.md) · [Traditional Model](03_tree_models_1h.md) | `experiments/02_feature_validation/run_validation.py --check-only` · `experiments/03_tree_models_1h/run_comparison.py --verify` |
| 04 | [Four-span direct forecast](04_multi_horizon_analysis.md) | `experiments/04_multi_horizon/run_multi_horizon.py --verify` |
| 05–06 | [Transfer design](05_cross_site_experimental_design.md) · [Two-way transfer](06_cross_site_analysis.md) | `experiments/05_cross_site_audit/audit_common_window.py --verify` · `experiments/06_cross_site_training/run_cross_site.py --verify` |
| 07 | [Hurdle with residuals](07_advanced_forecasting.md) · [Rolling supplement](07_robustness_supplement.md) | `experiments/07_advanced_forecasting/verify_experiment.py` |
| 08 | [Adaptive Hybrid](08_adaptive_hybrid.md) | `experiments/08_adaptive_hybrid/verify_experiment.py` |
| 09 | [Probability prediction](09_probabilistic_forecasting.md) | `experiments/09_probabilistic_forecasting/run_probabilistic_forecasting.py --verify` · `verify_experiment.py` same directory |
| Closing | [Final Academic Report](STAGE3_FINAL_REPORT.md) · [Completion Checklist](STAGE3_COMPLETION_CHECKLIST.md) · [Follow-up Stage Readiness Assessment](STAGE4_READINESS_ASSESSMENT.md) | `experiments/09_probabilistic_forecasting/integrate_stage3.py --verify` · `verify_frozen_inputs.py` Same Contents |

The above entry is called with `python -X utf8 -B` under the Stage 3 root. When the bit-by-bit comparison of individual historical point models is affected by floating point mantissas, `replay_legacy_point.py 03|04|06` can be used to verify them separately at this stage. It preserves non-floating point exact comparisons, has numerical tolerances of 2e−11 both absolute and relative, and single-column graph hash results.

**Original accuracy results.** `results/metrics/stage3_final/` provides constant zero comparison, all key point results for each setting, best MAE/RMSE, match transfer difference, adaptive control, probability indicator copy, rolling comparison and limitations. Hourly constant zero, historical metric review, input SHA-256, raw metadata inventory, reproduction review and freeze list at `results/tables/stage3_final/`.

**Probability details.** `results/metrics/probabilistic_forecasting/` is the original precision point, quantile, interval, block bootstrap and constraint frequency; `results/tables/probabilistic_forecasting/` is the row-by-row quantile, calibration score, candidate prediction, configuration and each time key hash. Figures are located at `results/figures/probabilistic_forecasting/` and `results/figures/stage3_final/` respectively. Execution records are centered on `logs/phase10_probabilistic_forecasting.log`.

## GitHub release scope

The original revalidation order for this index was against the complete local research archive. Please read the GitHub subset first [Stage 3 release entrance](../README.md) and [data and reproduction instructions](../../docs/data-and-repro.md). Use `python -B -X utf8 verify_release.py --features` to check published data, 1h scores, and two-stop four-span causality without the need for the old `2/` catalog. Large hourly forecasts, calibration details, and raw inventory files are not uploaded; full verification commands that require them cannot yet be run independently on this subset.
