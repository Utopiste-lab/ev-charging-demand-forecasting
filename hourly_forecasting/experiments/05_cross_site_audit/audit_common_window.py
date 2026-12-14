"""Cross-site preparation: inspect, validate, and report. No estimator fit."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/02_feature_validation")]

from compare_site_distributions import FIGURE_NAMES, describe_demand, describe_features, plot_distributions
from src.feature_engineering import HOUR, feature_catalog
from src.forecasting_dataset import load_hourly
from src.temporal_split import calendar_windows, common_view
from validate_cross_site_features import validate_transfer
from validate_cross_site_splits import site_ledger, summarize_direction, timestamp_hash


COMMON = "results/tables/cross_site_common_window.csv"
SPLIT = "results/tables/cross_site_split_summary.csv"
FEATURES = "results/tables/cross_site_feature_compatibility.csv"
DISTRIBUTION = "results/tables/cross_site_distribution_comparison.csv"
CHECKS = "results/tables/cross_site_audit_checks.csv"
REPORT = "reports/05_cross_site_experimental_design.md"
LOG = "logs/phase6_cross_site_audit.log"
CHART_DIR = "results/figures/cross_site"
FIGURES = tuple(f"{CHART_DIR}/{name}" for name in FIGURE_NAMES)
TABLES = (COMMON, SPLIT, FEATURES, DISTRIBUTION, CHECKS)
OUTPUT = (*TABLES, *FIGURES, REPORT, LOG)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_yaml(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def independent_window(hourly, expected_common, expected_test):
    by_site = {site: group.sort_values("timestamp") for site, group in hourly.groupby("site")}
    assert set(by_site) == {"Caltech", "JPL"}
    indices = {site: pd.DatetimeIndex(frame.timestamp) for site, frame in by_site.items()}
    first = max(keys.min() for keys in indices.values())
    last = min(keys.max() for keys in indices.values())
    common_keys = pd.date_range(first, last, freq=HOUR)
    test_keys = pd.date_range(expected_test["start"], expected_test["end"], freq=HOUR, name="timestamp")
    common, start, end, shared_partial = common_view(hourly)
    assert (first, last) == (start, end)
    assert (str(first), str(last), len(common_keys)) == (
        expected_common["start"], expected_common["end"], expected_common["hours"])
    assert len(test_keys) == expected_test["hours"]
    out = []
    for site, frame in by_site.items():
        index = indices[site]
        restrict = index[(index >= first) & (index <= last)]
        assert index.is_unique and index.equals(pd.date_range(index.min(), index.max(), freq=HOUR))
        assert restrict.equals(common_keys) and test_keys.difference(restrict).empty
        assert test_keys.intersection(shared_partial).empty
        counts = frame.session_start_count
        assert np.isfinite(counts).all() and counts.ge(0).all() and counts.mod(1).eq(0).all()
        assert frame.is_first_hour.eq(frame.timestamp.eq(index.min())).all()
        assert frame.is_last_hour.eq(frame.timestamp.eq(index.max())).all()
        flags = frame.set_index("timestamp")
        out.append({
            "site": site, "full_hours": len(index), "full_start": index.min(), "full_end_inclusive": index.max(),
            "full_missing_hours": 0, "full_duplicate_hours": 0, "common_start": first, "common_end_inclusive": last,
            "common_hours": len(restrict), "common_missing_hours": 0, "common_duplicate_hours": 0,
            "counts_valid": True, "common_start_site_flagged": bool(flags.at[first, "is_first_hour"]),
            "common_end_site_flagged": bool(flags.at[last, "is_last_hour"]),
            "shared_partial_hours": "|".join(map(str, sorted(shared_partial))),
            "test_start": test_keys.min(), "test_end_inclusive": test_keys.max(), "test_hours": len(test_keys),
            "test_missing_hours": len(test_keys.difference(index)),
            "common_timestamps_sha256": timestamp_hash(restrict), "test_timestamps_sha256": timestamp_hash(test_keys),
            "clock_basis": frame.clock_basis.iloc[0], "timezone_status": frame.timezone_status.iloc[0],
            "coverage_status": frame.coverage_status.iloc[0],
        })
    assert indices["Caltech"].intersection(indices["JPL"]).equals(common_keys)
    return common, first, last, shared_partial, test_keys, pd.DataFrame(out)


def check_existing_summary(splits, prior, single_site, training, test_keys):
    assert len(prior) == 24 and len(single_site) == len(training) == 12
    cut = splits.loc[splits.partition.ne("final_refit")]
    keyed = cut.merge(prior, on=["direction", "horizon_hours", "partition"], suffixes=("", "_previous"),
                      validate="one_to_one")
    assert len(keyed) == 24
    assert keyed.eligible_n.eq(keyed.eligible_n_previous).all()
    assert pd.to_datetime(keyed.target_start).eq(pd.to_datetime(keyed.eligible_target_start)).all()
    assert pd.to_datetime(keyed.target_end_inclusive).eq(pd.to_datetime(keyed.eligible_target_end_inclusive)).all()
    assert single_site.loc[single_site.partition.eq("test"), "eligible_n"].eq(len(test_keys)).all()
    assert single_site.loc[single_site.partition.eq("test"), "target_timestamps_sha256"].eq(timestamp_hash(test_keys)).all()
    full = training.groupby("horizon_hours").n_final_refit.agg(["min", "max"])
    assert full["min"].eq(full["max"]).all()
    for h, rows in splits.loc[splits.partition.eq("final_refit")].groupby("horizon_hours"):
        assert rows.eligible_n.nunique() == 1 and rows.eligible_n.iat[0] < full.at[h, "min"]


def research_report(common, splits, distribution, checks, refit_reference):
    both = common.iloc[0]
    boundaries, refits, data, rhythms, historical = [], [], [], [], []
    for (direction, h), block in splits.groupby(["direction", "horizon_hours"], sort=False):
        parts = block.set_index("partition")
        train, val, test, fit = (parts.loc[key] for key in ("train", "validation", "test", "final_refit"))
        formatted = [f"{r.target_start} to {r.target_end_inclusive} ({r.eligible_n:,})" for r in (train, val, test)]
        boundaries.append(f"| {direction} | {h} | " + " | ".join(formatted) + " |")
        refits.append(f"| {direction} | {h} | {fit.eligible_n:,} | {train.excluded_label_release} / "
                      f"{val.excluded_label_release} | {fit.last_label_available_at} | {test.first_issue} | "
                      f"{fit.target_timestamps_sha256[:12]} |")
    overview = distribution.loc[distribution.scope.isin(["full_archive", "common_archive", "common_refit_1h",
                                                        "test_targets"]) & distribution.group_type.eq("overall")]
    for row in overview.itertuples():
        data.append(f"| {row.scope} | {row.site} | {row.n:,} | {row.mean:.4f} | {row.median:g} | "
                    f"{row.std_ddof1:.4f} | {row.max:g} | {row.zero_fraction:.2%} | "
                    f"{row.positive_fraction:.2%} | {row.p95:g} / {row.p99:g} |")
    for (scope, site), block in distribution.loc[distribution.scope.isin(["common_archive", "test_targets"])].groupby(["scope","site"]):
        hour = block.loc[block.group_type.eq("hour")].sort_values("mean", ascending=False).iloc[0]
        weekday = block.loc[block.group_type.eq("weekday")].sort_values("mean", ascending=False).iloc[0]
        groups = block.loc[block.group_type.eq("day_type")].set_index("group")
        rhythms.append(f"| {scope} | {site} | {int(hour.group):02d}:00 ({hour['mean']:.3f}) | "
                       f"{('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')[int(weekday.group)]} ({weekday['mean']:.3f}) | "
                       f"{groups.at['weekday','mean']:.3f} | {groups.at['weekend','mean']:.3f} |")
    examples = distribution.loc[distribution.horizon_hours.eq(1)
        & distribution.variable.isin(["lag_1", "rolling_mean_24"])]
    for r in examples.itertuples():
        historical.append(f"| {r.direction} | {r.scope} | {r.site} | {r.variable} | "
                          f"{r.mean:.4f} | {r.std_ddof1:.4f} | {r.zero_fraction:.2%} |")
    lookup = overview.set_index(["scope", "site"])
    ca, jpl = [lookup.loc[("common_archive", s)] for s in ["Caltech", "JPL"]]
    ca_test, jpl_test = [lookup.loc[("test_targets", s)] for s in ["Caltech", "JPL"]]
    labels = {
        "A": "All current test labels of the target station are perturbed, and the three sets of fitting inputs of the source station remain unchanged line by line.",
        "B": "Check the values and completion times of the target station lag and rolling window line by line, and perform future perturbations and label perturbations on the representative starting point.",
        "C": "Verify the release time constraints of training and validation labels and the number of culls in each horizon.",
        "D": "The two directions are the same as the official 1/3/6/24h test calendar key by key.",
        "E": "The fitting data structure only receives supervised input from the source site, checking the source of labels and features line by line. The estimator has not been called yet.",
        "F": "The baseline for target-by-target verification is the previous day's record at the target station, and it is verified that there are actual differences between the two station references.",
        "G": "Exactly identical 34-column schema, type and calendar definitions for both sites, no site ID or non-limited input.",
    }
    validation = "\n".join(f"| {key} | {description} | {checks.loc[checks.test.eq(key),'result'].eq('PASS').sum()}/8 |"
                           for key, description in labels.items())
    previous = refit_reference.groupby("horizon_hours").n_final_refit.first().tolist()
    return f"""# Cross-site generalization experiment design and verification

**It is recommended to enter the training stage.** Caltech→JPL and JPL→Caltech both have the same set of hourly paired targets, sufficient warm-up history, and time-trimmed origin samples. At this stage, data and interface verification are completed, the model is not fitted, and cross-site prediction indicators are not calculated.

## Common timeline and boundaries

Independently derive the common range **{both.common_start} to {both.common_end_inclusive}**, inclusive, from the two site indexes of the processed data for a total of**{both.common_hours:,} hours**. There are no missing or repeated times in the full range and common range of each station, the hour grid is continuous, and the requirements are all non-negative integers. Total {common.loc[common.site.eq('Caltech'),'full_hours'].iat[0]:,} hours for Caltech and {common.loc[common.site.eq('JPL'),'full_hours'].iat[0]:,} hours for JPL. The common start is marked by JPL only as the original first hour, and both stations mark the common end as the original last hour. Two common boundaries are treated as joint markers. Formal samples exclude situations where these boundaries are targets or necessary historical inputs. The original view retains all values and markers.

The formal test targets are **{both.test_start} to {both.test_end_inclusive}**, each station, each direction, and each horizon is the same**{both.test_hours:,} hours**, consistent key by key with the published Caltech same-site experiment. The common history is sufficient to construct three lags, 24-hour windows, and seasonal benchmarks. The first available training target moves with the span, and the earliest common hour used to construct the history does not span the common range. The identified head and tail markers indicate that there may only be partial coverage, with operational coverage for the remaining hours of the site still unknown.

## Bidirectional temporal partitioning

The times in the table below are the starting point of the target hour, and the last hour is included in the interval. Training and validation come from the left side of the arrow, testing comes from the right side. Inherit the verification starting point 2020-02-24 23:00 and the testing starting point 2020-07-15 00:00, and use the same calendar in each direction. When publishing, tap the target hour minus h−1 hour. The source station training label must be available before or at the same time as the first verification release time, and the source site parameter selection and final fitting labels must be available before or at the same time as the first target test release time.

| Direction | h | Source site training | Source site verification | Target site test |
|---|---:|---|---|---|
{chr(10).join(boundaries)}

| Direction | h | Source station final fitting | Boundary elimination training/validation | Last fitting label available time point | First target test release | Final timestamp hash prefix |
|---|---:|---:|---:|---|---|---|
{chr(10).join(refits)}

Each plan only constructs one final fitting sample of the source site, which is shared by Ridge, Random Forest and Gradient Boosting. The full hash is calculated with one ISO string per row of ordered timestamps and is stored in row `final_refit` of the shard table. The final fitting sample of Caltech's existing same-site experiment is {"、".join(f"{n:,}" for n in previous)}, which has a longer common period than the cross-site because it has an earlier history. If the transfer cost is subsequently quantified, the target station's own reference should be fitted in the same common training window, and then compared with the same target. Original Caltech published scores provide context.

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
{chr(10).join(data)}

Within the common filing, JPL has a higher mean than Caltech ({jpl['mean']:.4f} vs. {ca['mean']:.4f}) and a higher proportion of zero values ({jpl.zero_fraction:.2%} vs. {ca.zero_fraction:.2%}). This suggests that looking only at averages misses distributional differences. The average values for the common test period are JPL {jpl_test['mean']:.4f}, Caltech {ca_test['mean']:.4f}, and the zero value proportions are {jpl_test.zero_fraction:.2%} and {ca_test.zero_fraction:.2%} respectively. Maximum, quantile, and standard deviation provide different magnitude information. Both peak and long zero periods are retained, and the source and true operating status cannot be confirmed by these statistics.

| Scope | Site | Source clock highest daily average | highest weekly average | weekday average | weekend average |
|---|---|---|---|---:|---:|
{chr(10).join(rhythms)}

Historical input may also be offset. The table below shows an example of 1h demand lag and rolling mean, corresponding to the final fitting input of the source station and the test input of the target station in each direction. The full table covers four historical characteristics, four horizons, two-way, and two sample roles. This comparison varied both site and time, and the entire difference cannot be attributed to site. The common filing and matching test windows above can aid in this determination.

| Direction | Role | Site | Features | Mean | Standard Deviation | Zero Value |
|---|---|---|---|---:|---:|---:|
{chr(10).join(historical)}

## Automated verification

| Test | Verify content | Pass plan |
|---|---|---:|
{validation}

A total of {len(checks)} items were verified. A and E demonstrate data routing and isolation in the preparation phase, the actual training phase still has to record the samples received by the estimator and re-enforce the constraints. Plan-by-plan evidence, feature offsets, and split hashes are delivered with CSV. Here's how to run it.

```powershell
python -B experiments/05_cross_site_audit/audit_common_window.py --verify
```

## Unresolved matters

Both stations still use `source_clock`, and the time zone and operational coverage are unknown. Identical source clock labels cannot prove being at the same local time, and calendar feature transfer may be affected by unidentified clock differences. The hourly tag represents the number of session starts for archived records. The rolling forecast assumes that the last completed hour's count has arrived at the time of publication; if reporting delays are discovered, feature and tag availability times for both sites need to be re-validated, including a reference to 24h Seasonal Naive being available at the time of publication. Distribution differences may affect transfer performance, and actual generalization performance requires training and set aside evaluation for confirmation.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recheck without replacing saved output")
    args = parser.parse_args()
    for name in OUTPUT:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or (path.exists() and not args.verify):
            raise FileExistsError(f"Output outside Stage 3 or already present: {path}. Use --verify.")
    cfg_path = "config/cross_site.yaml"
    cfg = load_yaml(cfg_path)
    framework = load_yaml(cfg["framework"])
    multi = load_yaml(cfg["multi_horizon_reference"])
    baseline = load_yaml(framework["legacy_config"])
    contract_path = f"config/{baseline['data_contract']}"
    references = cfg["references"]
    inputs = [cfg_path, cfg["framework"], cfg["multi_horizon_reference"], framework["legacy_config"], contract_path,
              framework["data_view"], framework["provenance"], *references.values(),
              "src/feature_engineering.py", "src/forecasting_dataset.py", "src/temporal_split.py", "src/evaluation.py"]
    before = {item: sha(ROOT / item) for item in inputs}
    policy, horizons = cfg["boundary_policy"], cfg["horizons_hours"]
    assert policy == multi["boundary_policy"] == "exclude_partial"
    assert horizons == multi["horizons_hours"] == framework["horizons_hours"] == [1, 3, 6, 24]
    assert [(p["source"], p["target"]) for p in cfg["directions"]] == [("Caltech", "JPL"), ("JPL", "Caltech")]
    hourly, provenance = load_hourly(ROOT / framework["data_view"], ROOT / framework["provenance"])
    contract = load_yaml(contract_path)
    assert all(provenance[key] == contract[key] for key in ("target", "clock", "coverage"))
    overlap, first, last, partial, expected_test, common = independent_window(
        hourly, cfg["expected_common"], cfg["expected_test"])
    settings = baseline["features"]
    period = baseline["models"]["seasonal_naive"]["period_hours"]
    windows = calendar_windows(baseline["split"])
    fit_key_1h = None
    split_rows, columns, checks, historical = [], [], [], []
    for h in horizons:
        datasets, ledgers = {}, {}
        for site, rows in overlap.groupby("site", sort=True):
            datasets[site], ledgers[site] = site_ledger(rows, settings, h, period, policy, partial, windows)
        history = [name for name, kind, *_ in feature_catalog(settings, h, period) if kind == "history"]
        for direction in cfg["directions"]:
            source, target = direction["source"], direction["target"]
            tag = f"{source}->{target}"
            fit, target_X, schema, results = validate_transfer(overlap, direction, h, datasets, ledgers, settings,
                                                                period, policy, partial, windows, expected_test)
            split_rows.extend(summarize_direction(h, tag, fit, ledgers[source], ledgers[target], windows, first, last))
            columns.extend(schema)
            checks.extend(results)
            historical.extend(describe_features(h, tag, fit, target_X, history))
            if h == 1:
                if fit_key_1h is not None:
                    assert fit_key_1h.equals(fit.final_refit.X.index)
                fit_key_1h = fit.final_refit.X.index
            print(f"{tag} {h}h: A–G passed", flush=True)
    splits, compatibility, tests = map(pd.DataFrame, (split_rows, columns, checks))
    assert len(splits) == 32 and len(compatibility) == 272 and len(tests) == 56 and tests.result.eq("PASS").all()
    prior = pd.read_csv(ROOT / references["prior_cross_split"]).query(
        "scope == 'cross_site' and boundary_policy == @policy")
    assert len(prior) == 24
    same = pd.read_csv(ROOT / references["same_site_split"])
    refits = pd.read_csv(ROOT / references["same_site_refit"])
    check_existing_summary(splits, prior, same, refits, expected_test)
    distribution = pd.DataFrame(describe_demand(hourly, overlap, expected_test, fit_key_1h) + historical)
    assert {key: sha(ROOT / key) for key in inputs} == before
    with TemporaryDirectory(prefix=".cross_site_audit_", dir=ROOT) as directory:
        temp = Path(directory)
        for name in OUTPUT:
            (temp / name).parent.mkdir(parents=True, exist_ok=True)
        for path, frame in zip(TABLES, (common, splits, compatibility, distribution, tests), strict=True):
            frame.to_csv(temp / path, index=False)
        plot_distributions(pd.read_csv(temp / DISTRIBUTION, float_precision="round_trip"), temp / CHART_DIR)
        (temp / REPORT).write_text(research_report(common, splits, distribution, tests, refits), encoding="utf-8")
        now = datetime.now(timezone(timedelta(hours=8))).isoformat()
        (temp / LOG).write_text("\n".join([
            f"{now} Phase 6 cross-site preparation; zero model fits and zero forecast metrics.",
            f"Checked Stage 3 inputs before/after SHA-256: {json.dumps(before, sort_keys=True)}",
            f"Common index: {first} to {last}; {common.common_hours.iat[0]} complete matched keys.",
            f"Common test: {expected_test[0]} to {expected_test[-1]}, {len(expected_test)} exact keys.",
            "The Phase 5 fit reference is stored under results/metrics, as configured.",
            "All 8 direction/horizon plans passed A–G. No Stage 2 or raw content reads in this audit runner.",
            tests.to_csv(index=False).rstrip(), "",
        ]), encoding="utf-8")
        if args.verify:
            for name in (*TABLES, *FIGURES, REPORT):
                assert sha(ROOT / name) == sha(temp / name), name
            print("Reproduced all five CSV tables, four figure hashes and the design report.")
        else:
            for name in OUTPUT:
                path = ROOT / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as out, (temp / name).open("rb") as source:
                    shutil.copyfileobj(source, out)


if __name__ == "__main__":
    main()
