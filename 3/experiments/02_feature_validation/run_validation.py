"""Validate feature causality and common chronological splits without expanding experiments."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import re
import sys

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from src.feature_engineering import HOUR, feature_catalog
from src.forecasting_dataset import build_dataset, load_hourly
from src.temporal_split import PARTITIONS, calendar_windows, common_view, split_dataset
from test_feature_validation import (test_a_future_perturbation, test_b_feature_availability,
                                     test_c_temporal_split, test_d_target_leakage,
                                     test_e_historical_replay)


def summarize(ledger, windows, context):
    for partition, (start, stop) in windows.items():
        part = ledger.loc[ledger.partition.eq(partition)]
        used = part.loc[part.status.eq("eligible")]
        counts = part.status.value_counts()
        yield {**context, "partition": partition, "policy_window_start": start,
               "policy_window_end_inclusive": stop - HOUR, "candidate_targets": len(part),
               "warmup": counts.get("warmup", 0), "excluded_partial_target": counts.get("boundary_target", 0),
               "excluded_partial_history": counts.get("boundary_history", 0),
               "excluded_label_release": counts.get("label_release_purge", 0),
               "eligible_n": len(used), "eligible_target_start": used.index.min(),
               "eligible_target_end_inclusive": used.index.max(),
               "first_issue": used.forecast_issued_at.min(), "last_issue": used.forecast_issued_at.max(),
               "last_label_available_at": used.target_end.max()}


def render_report(summary, windows, first, last, n_overlap, replay, results, accepted, checked_rows, configs):
    main = summary.query("boundary_policy == 'exclude_partial'")
    lines = []
    for key, group in main.groupby(["scope", "direction", "horizon_hours"], sort=False):
        scope, direction, h = key
        n = group.set_index("partition").eligible_n
        lines.append(f"| {scope} | {direction} | {h} | {n.train:,} | {n.validation:,} | {n.test:,} |")
    removed = []
    for key, group in main.groupby(["scope", "direction"], sort=False):
        counts = group[["excluded_partial_target", "excluded_partial_history"]].sum()
        removed.append(f"| {key[0]} | {key[1]} | {counts.iloc[0]:,} | {counts.iloc[1]:,} |")
    score_rows = []
    for model, (full, subset) in results.items():
        for note, s, count in [("Complete history segmentation", full, configs["split"]["test"]["n"]),
                               ("historical boundary sensitivity", subset, accepted)]:
            score_rows.append(f"| {model} | {note} | {count:,} | {s['MAE']:.6f} | {s['RMSE']:.6f} | {s['R2']:.6f} |")
    train, validation, test = (windows[name] for name in PARTITIONS)
    return f"""# Stage 3 feature and temporal partitioning verification

## Prediction time point and information boundary

Following the source clock, time zone and operational coverage remain unknown. The target is Hourly Recorded Session-Start Counts. Define `y(s)` as the number of session starts recorded within `[s,s+1h)`. Let `t` be the starting point of the last completed hour, the actual release time `o=t+1h`. Assuming no reporting delay, `y(t)` is available in `o`. The label `y(t+h)` is constructed separately for each `h∈{{1,3,6,24}}`, with the target hour starting from `t+h` and ending at `o+h`. Recording `forecast_origin=t`, `forecast_issued_at=o`. For example, the last observation is 09:00–10:00 and is released at 10:00. The four target starting points are 10:00, 12:00, 15:00 and 09:00 the next day.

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

Target times are allocated uniformly across Stage 2 Caltech calendar boundaries. The candidate training period is `[{train[0]}, {train[1]})`, the validation period is `[{validation[0]}, {validation[1]})`, and the testing period is `[{test[0]}, {test[1]})`. Actual input coverage and warm-up of each station shortens the available range. The training label must be completed before or at the same time as the first verification release time, and the validation label must be completed before or at the same time as the first test release time. Calibrate by subtracting `h−1` hours from the starting point of the next partition, and remove 0/2/5/23 tail targets of the previous partition at each boundary of 1/3/6/24 hours. Hours completed earlier within the test are available for subsequent rolling history entry.

Master strategy `exclude_partial` excludes candidates for marked target hours, as well as historical features or Seasonal Naive references to either boundary hour. The first and last rows remain in the original view. Samples without sufficient history are counted as warm-ups; hours beyond the specified target calendar are available for history but do not go into either target partition. Sensitivity policy `retain_sensitivity` allows marked boundary hours, otherwise consistent. The following table excludes statistics accumulated by four horizons with corresponding partitions, and the count is the number of candidate samples.

| Range | Site or Direction | Excluded Boundary Targets | Excluded Boundary History |
|---|---|---:|---:|
{chr(10).join(removed)}

## Cross-site common window

The common hour range is **{first} to {last} (including the last hour, a total of {n_overlap:,} hours)**. Candidate training, validation, and testing of bidirectional schemes use the above common calendar. Training and verification are returned to the source site, and testing is returned to the target site. History is limited to the common sphere. When the original boundary of any station falls within a common range, both stations mark the hour together to ensure that the same target date is used in both directions under the main strategy. The main scenario common target test window is**{test[0]} to {last-HOUR}**, and the boundary-preserving sensitivity window extends to {last}. Actual training, validation, and testing dates, release times, and label availability by horizon are shown in the summary CSV. Interfaces that use target history across sites can follow this framework, and strictly zero-shot futures should be limited to calendar input. At this stage, only the segmentation is verified.

| range | site or direction | h | train | validate | test |
|---|---|---:|---:|---:|---:|
{chr(10).join(lines)}

## Automated testing and one-hour regression

Test A perturbs each partition to represent all true values after the starting point, and the characteristics and baseline remain unchanged. Test B checks the source and available time of each input for {checked_rows:,} included sample rows, and recalculates values independently by timestamp. Test C fully checks the target partition, boundaries and label release time. Test D perturbs the target alone and checks that label changes are isolated from the predicted input. A–D covers two stations, four forecast horizons, two boundary strategies, and same-site and common-window plans. Test E fully checks 34 columns in one hour and the verified Stage 2 formula, reuses historical hyperparameters and replays Caltech Ridge without re-adjusting parameters. The maximum difference between the hourly original prediction and the saved benchmark is Seasonal Naive {replay['Seasonal Naive']:.3g} and Ridge {replay['Ridge Regression']:.3g}.

| Forecast version | Test range | n | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
{chr(10).join(score_rows)}

This table is a Stage 2 historical regression audit. The sensitivity row excludes testing the last hour on the frozen historical forecast. For the current one-hour indicator, see [Unified Training Experiment](03_tree_models_1h.md). The unified experiment will refit all learning models.

Run the following command in the Stage 3 root directory to review. The dependency follows `experiments/01_baseline_and_ridge/requirements.txt`.

```powershell
python -B experiments/02_feature_validation/run_validation.py --check-only
```

`config/feature_validation.yaml` references existing hourly data and one-hour configuration. A new script is added to construct an in-memory data set on demand and output two small review tables. No duplicate signature files are generated or the original hourly view is modified.
"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-only", action="store_true", help="Run all tests without writing output")
    args = cli.parse_args()
    output_paths = [
        ROOT / "results/tables/feature_availability.csv", ROOT / "results/tables/temporal_split_summary.csv",
        ROOT / "reports/02_feature_and_split_validation.md", ROOT / "logs/phase3_feature_validation.log",
    ]
    if not args.check_only and any(path.exists() for path in output_paths):
        raise FileExistsError("Phase 3 output already exists. Use --check-only to rerun validations.")
    cfg = yaml.safe_load((ROOT / "config/feature_validation.yaml").read_text("utf-8"))
    historical = yaml.safe_load((ROOT / cfg["legacy_config"]).read_text("utf-8"))
    view_path = ROOT / cfg["data_view"]
    hourly, provenance = load_hourly(view_path, ROOT / cfg["provenance"])
    horizons = cfg["horizons_hours"]
    features = historical["features"]
    period = historical["models"]["seasonal_naive"]["period_hours"]
    windows = calendar_windows(historical["split"])
    common, first, last, partial = common_view(hourly)
    stats = []
    checked_rows, plans = 0, 0
    baseline = {}
    for scope, frame in [("same_site", hourly), ("cross_site", common)]:
        for policy in cfg["boundary_policies"]:
            for horizon in horizons:
                ledgers = {}
                for site, rows in frame.groupby("site", sort=True):
                    data = build_dataset(rows, features, horizon, period, policy=policy,
                                         shared_partial_hours=partial if scope == "cross_site" else None)
                    ledger = split_dataset(data, windows)
                    counts = rows.set_index("timestamp").session_start_count.sort_index()
                    test_a_future_perturbation(counts, data, ledger, features, period)
                    test_b_feature_availability(counts, data, ledger, features, period)
                    test_c_temporal_split(data, ledger, windows, policy)
                    test_d_target_leakage(counts, data, ledger, features, period)
                    checked_rows += ledger.status.eq("eligible").sum()
                    plans += 1
                    ledgers[site] = ledger
                    if scope == "same_site" and site == historical["site"] and horizon == 1:
                        if policy == "retain_sensitivity":
                            baseline.update(data=data, ledger=ledger, counts=counts)
                        else:
                            baseline["main_ledger"] = ledger
                if scope == "same_site":
                    for site, ledger in ledgers.items():
                        stats.extend(summarize(ledger, windows, dict(scope=scope, direction=site,
                            source_site=site, target_site=site, horizon_hours=horizon, boundary_policy=policy)))
                else:
                    one, two = sorted(ledgers)
                    for src, tgt in [(one, two), (two, one)]:
                        source = ledgers[src]
                        target = ledgers[tgt]
                        pd.testing.assert_frame_equal(source, target)
                        selected = pd.concat([source.loc[~source.partition.eq("test")],
                                              target.loc[target.partition.eq("test")]]).sort_index()
                        rows = summarize(selected, windows, dict(scope=scope, direction=f"{src}->{tgt}",
                            source_site=src, target_site=tgt, horizon_hours=horizon, boundary_policy=policy))
                        for row in rows:
                            row["partition_site"] = tgt if row["partition"] == "test" else src
                            stats.append(row)
    replay, metrics, accepted = test_e_historical_replay(
        ROOT, historical, baseline["counts"],
        baseline["data"], baseline["ledger"], baseline["main_ledger"])
    summary = pd.DataFrame(stats)
    summary["partition_site"] = summary.partition_site.fillna(summary.source_site)
    counts = summary[["warmup", "excluded_partial_target", "excluded_partial_history",
                      "excluded_label_release", "eligible_n"]].sum(axis=1)
    assert counts.eq(summary.candidate_targets).all()
    availability = pd.DataFrame([
        {"horizon_hours": h, "field": name, "kind": kind, "included_in_model_X": kind in {"history", "calendar"},
         "first_hour_offset_from_t": first_offset, "last_hour_offset_from_t": last_offset,
         "earliest_available_offset_from_t": (last_offset + 1) if kind != "calendar" else None,
         "available_at_issue": kind != "label", "validation": "pass"}
        for h in horizons
        for name, kind, first_offset, last_offset in feature_catalog(features, h, period)
    ])
    availability["earliest_available_offset_from_t"] = availability.earliest_available_offset_from_t.astype("Int64")
    with view_path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == provenance["view"]["sha256"]
    timestamp = datetime.now(timezone(timedelta(hours=8))).isoformat()
    log = "\n".join([
        f"{timestamp} Stage 3 Phase 3 feature and split validation",
        f"Hourly view SHA-256 verified before and after: {provenance['view']['sha256']}",
        f"Source-clock hours: {hourly.groupby('site').size().to_dict()}",
        f"Cross-site overlap: {first} to {last}, {common.timestamp.nunique()} hours",
        f"PASS A Future perturbation and D direct target perturbation across {plans} plans",
        f"PASS B Timestamp and numerical feature availability across {checked_rows} eligible rows",
        "PASS C Exact target windows, per-horizon release purge and shared cross-site calendar",
        f"PASS E All historical 34 Caltech columns and 3,384 aligned predictions: {replay}",
        f"Published {len(availability)} feature rows and {len(summary)} split rows.",
        "Raw content reads: 0. Stage 2 archived forecasting source and predictions read only for test E.",
        "Replayed one historical Ridge fit with frozen settings. No new model fits or transfer training.",
        "",
    ])
    report = render_report(summary, windows, first, last, common.timestamp.nunique(),
                           replay, metrics, accepted, checked_rows, historical)
    if not args.check_only:
        for path, text in zip(output_paths, [availability.to_csv(index=False), summary.to_csv(index=False), report, log]):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as destination:
                destination.write(text)
    print(log, end="")


if __name__ == "__main__":
    main()
