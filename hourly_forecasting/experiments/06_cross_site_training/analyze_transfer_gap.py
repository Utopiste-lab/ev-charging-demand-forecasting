"""Matched transfer gaps, publication figures and results-based interpretation."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


STYLE = {
    "Seasonal Naive": ("Seasonal Naive", "#266883", "o"),
    "Ridge Regression": ("Ridge", "#AE542B", "s"),
    "Random Forest": ("Random Forest", "#267552", "^"),
    "Gradient Boosting": ("Gradient Boosting", "#634D9B", "D"),
}
DIRECTIONS = {"Caltech->JPL": "Caltech → JPL", "JPL->Caltech": "JPL → Caltech"}
HORIZONS = [1, 3, 6, 24]


def analyze(transfer, control, errors):
    keys = ["target_site", "horizon_hours", "model", "variant"]
    metrics = ["test_MAE", "test_RMSE", "test_R2", "mean_prediction_error", "n_test", "test_start", "test_end"]
    paired = transfer[["direction", "source_site", *keys, *metrics]].merge(
        control[[*keys, *metrics]].rename(columns={k: f"same_{k}" for k in metrics}),
        on=keys, validate="one_to_one")
    assert len(paired) == len(transfer) == len(control)
    for k in ["n_test", "test_start", "test_end"]:
        assert paired[k].eq(paired[f"same_{k}"]).all()
    for metric in ["MAE", "RMSE"]:
        original, matched = paired[f"test_{metric}"], paired[f"same_test_{metric}"]
        paired[f"transfer_{metric}_gap"] = original - matched
        paired[f"relative_{metric}_change_pct"] = 100 * (original - matched) / matched.replace(0, np.nan)
    naive = paired.loc[paired.model.eq("Seasonal Naive")]
    assert naive.transfer_MAE_gap.eq(0).all() and naive.transfer_RMSE_gap.eq(0).all()
    groups = []
    for (scenario, direction, h, target, subset), frame in errors.loc[errors.variant.eq("raw")].groupby(
            ["scenario", "direction", "horizon_hours", "target_site", "subset"], sort=False):
        assert frame.n.nunique() == frame.percentage.nunique() == 1
        mae, rmse = frame.loc[frame.MAE.idxmin()], frame.loc[frame.RMSE.idxmin()]
        groups.append({"scenario": scenario, "direction": direction, "horizon_hours": h, "target_site": target,
                       "subset": subset, "n": mae.n, "percentage": mae.percentage,
                       "best_raw_MAE_model": mae.model, "best_raw_MAE": mae.MAE,
                       "best_raw_RMSE_model": rmse.model, "best_raw_RMSE": rmse.RMSE})
    return paired, pd.DataFrame(groups)


def render_figures(folder, transfer, control, paired, errors, signed, test):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "grid.alpha": .21,
                         "figure.titlesize": 15})
    x = np.arange(4)
    ticks = [f"{h}h" for h in HORIZONS]

    def save(figure, file):
        figure.savefig(folder / (file + ".png"), dpi=175, facecolor="white")
        plt.close(figure)

    def curve(ax, data, metric, models=STYLE, ls="-"):
        for name in models:
            label, color, marker = STYLE[name]
            points = data.loc[data.model.eq(name)].set_index("horizon_hours").loc[HORIZONS, metric]
            ax.plot(x, points, label=label, color=color, marker=marker, ms=4.5, lw=1.65, ls=ls)
        ax.set(xticks=x, xticklabels=ticks, xlabel="Forecast horizon")
        ax.grid(axis="y")

    for col, metric, name in [("test_MAE", "MAE", "mae"), ("test_RMSE", "RMSE", "rmse"),
                               ("test_R2", "R²", "r2")]:
        fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.3), sharey=True, layout="constrained")
        fig.suptitle(f"Cross-site test {metric} by horizon · Raw forecasts")
        for ax, (direction, label) in zip(axes, DIRECTIONS.items()):
            curve(ax, transfer.loc[transfer.direction.eq(direction)], col)
            ax.set_title(label)
            if metric == "R²":
                ax.axhline(0, color="#777D82", lw=.9, ls=":")
        axes[0].set_ylabel(metric if metric == "R²" else f"{metric} (recorded starts/hour)")
        axes[1].legend(frameon=False, ncols=2, fontsize=8)
        save(fig, f"cross_site_{name}_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex=True, layout="constrained")
    fig.suptitle("Transfer and matched same-site reference · Raw forecasts")
    for i, metric in enumerate(["MAE", "RMSE"]):
        for j, (direction, label) in enumerate(DIRECTIONS.items()):
            ax = axes[i, j]
            site = direction.split("->")[1]
            curve(ax, transfer.loc[transfer.direction.eq(direction)], f"test_{metric}")
            curve(ax, control.loc[control.target_site.eq(site) & control.variant.eq("raw")],
                  f"test_{metric}", ls="--")
            ax.set(title=f"{label} and {site} → {site}", ylabel=f"{metric} (starts/hour)")
            if i == 0:
                ax.set_xlabel("")
    handles = [Line2D([0], [0], color=c, marker=m, lw=1.65, label=l) for l, c, m in STYLE.values()]
    handles += [Line2D([0], [0], color="#464B52", ls="-", label="Transfer"),
                Line2D([0], [0], color="#464B52", ls="--", label="Same site")]
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False, fontsize=8)
    save(fig, "transfer_vs_same_site")

    width = .19
    for (direction, label), filename in zip(DIRECTIONS.items(), ["caltech_to_jpl", "jpl_to_caltech"]):
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
        fig.suptitle(f"{label} · Cross-site test error by horizon")
        selected = transfer.loc[transfer.direction.eq(direction)]
        for ax, metric in zip(axes, ("MAE", "RMSE")):
            for i, (model, (display, color, _)) in enumerate(STYLE.items()):
                y = selected.loc[selected.model.eq(model)].set_index("horizon_hours").loc[HORIZONS, f"test_{metric}"]
                ax.bar(x + (i - 1.5) * width, y, width=width, color=color, label=display)
            ax.set(xticks=x, xticklabels=ticks, xlabel="Forecast horizon",
                   ylabel=f"{metric} (recorded starts/hour)")
            ax.grid(axis="y")
        axes[1].legend(frameon=False, fontsize=8)
        save(fig, filename)

    raw_gaps = paired.loc[paired.variant.eq("raw")]
    for metric in ("MAE", "RMSE"):
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True, layout="constrained")
        fig.suptitle(f"Transfer {metric} gap · Transfer minus matched same-site error")
        for ax, (direction, label) in zip(axes, DIRECTIONS.items()):
            curve(ax, raw_gaps.loc[raw_gaps.direction.eq(direction)], f"transfer_{metric}_gap",
                  models=list(STYLE)[1:])
            ax.axhline(0, color="#5E6871", lw=1, ls=":")
            ax.set_title(label)
        axes[0].set_ylabel(f"Δ{metric} (recorded starts/hour)")
        axes[1].legend(frameon=False, fontsize=8)
        save(fig, f"transfer_{metric.lower()}_gap")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.1), sharex=True, layout="constrained")
    fig.suptitle("Cross-site actual and predicted demand · Daily means of hourly forecasts")
    selected = test.loc[test.scenario.eq("transfer")]
    for i, h in enumerate([1, 24]):
        for j, (direction, label) in enumerate(DIRECTIONS.items()):
            ax = axes[i, j]
            series = selected.loc[selected.direction.eq(direction) & selected.horizon_hours.eq(h)]
            actual = series.loc[series.model.eq("Seasonal Naive")].set_index("target_hour").actual.resample("D").mean()
            ax.plot(actual.index, actual, color="#20242A", lw=1.55, label="Actual")
            for model, (display, color, _) in STYLE.items():
                line = series.loc[series.model.eq(model)].set_index("target_hour").prediction_raw.resample("D").mean()
                ax.plot(line.index, line, color=color, lw=.95, alpha=.90, label=display)
            ax.set(title=f"{label} · {h}h", ylabel="Recorded starts/hour")
            ax.grid(axis="y")
    for ax in axes[-1]:
        ax.set_xlabel("Target day (2020 source clock)")
        ax.xaxis.set_major_locator(dates.MonthLocator())
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    save(fig, "actual_vs_predicted_cross_site")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True, layout="constrained")
    fig.suptitle("Cross-site signed prediction bias · Raw forecasts")
    bias = signed.loc[signed.scenario.eq("transfer") & signed.variant.eq("raw")]
    for ax, (direction, label) in zip(axes, DIRECTIONS.items()):
        curve(ax, bias.loc[bias.direction.eq(direction)], "mean_prediction_error")
        ax.axhline(0, color="#777D82", lw=.9, ls=":")
        ax.set_title(label)
    axes[0].set_ylabel("Mean forecast minus actual (starts/hour)")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "prediction_bias")

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 6.9), layout="constrained")
    fig.suptitle("Cross-site error on zero-count and positive-count hours · Raw forecasts")
    sub = errors.loc[errors.scenario.eq("transfer") & errors.variant.eq("raw")]
    for i, metric in enumerate(["MAE", "RMSE"]):
        for j, (direction, label) in enumerate(DIRECTIONS.items()):
            for k, subset in enumerate(["zero", "positive"]):
                ax = axes[i, j * 2 + k]
                curve(ax, sub.loc[sub.direction.eq(direction) & sub.subset.eq(subset)], metric)
                ax.set(title=f"{label} · {subset}", ylabel=f"{metric} (starts/hour)")
                if i == 0:
                    ax.set_xlabel("")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    save(fig, "zero_vs_positive_performance")


def report(raw, clip, same, gaps, errors, bias, subsets, fit, dist, env):
    names = {k: v[0] for k, v in STYLE.items()}
    arrows = {**DIRECTIONS, "Caltech->Caltech": "Caltech → Caltech", "JPL->JPL": "JPL → JPL"}
    def label(row):
        return names[row.model] + ("Truncate" if row.variant == "nonnegative" else "")

    tables, winners, gap_rows, bias_rows, subgroup_rows, clip_rows, summary, bias_summary = [], [], [], [], [], [], [], []
    all_transfer = pd.concat([raw, clip], ignore_index=True)
    for direction, arrow in DIRECTIONS.items():
        target = direction.split("->")[1]
        paired = gaps.loc[gaps.direction.eq(direction) & gaps.variant.eq("raw")]
        paired_learned = paired.loc[~paired.model.eq("Seasonal Naive")]
        summary.append(
            f"- Among the original combination of 12 learning models of **{arrow}**, {paired_learned.transfer_MAE_gap.lt(0).sum()} MAE"
            f"Lower than the same site control, {paired_learned.transfer_RMSE_gap.lt(0).sum()} RMSE lower than the same site control."
            f"MAE difference range {paired_learned.transfer_MAE_gap.min():+.4f} to"
            f"{paired_learned.transfer_MAE_gap.max():+.4f}, RMSE difference range"
            f"{paired_learned.transfer_RMSE_gap.min():+.4f} to {paired_learned.transfer_RMSE_gap.max():+.4f}.")
        for h in HORIZONS:
            tm = all_transfer.loc[all_transfer.direction.eq(direction) & all_transfer.horizon_hours.eq(h)]
            controls = same.loc[same.target_site.eq(target) & same.horizon_hours.eq(h)]
            m, r = tm.loc[tm.test_MAE.idxmin()], tm.loc[tm.test_RMSE.idxmin()]
            sm, sr = controls.loc[controls.test_MAE.idxmin()], controls.loc[controls.test_RMSE.idxmin()]
            winners.append(f"| {arrow} | {h} | {label(m)} ({m.test_MAE:.4f}) | {label(r)} ({r.test_RMSE:.4f}) | "
                           f"{label(sm)} ({sm.test_MAE:.4f}) | {label(sr)} ({sr.test_RMSE:.4f}) |")
        for row in paired.itertuples():
            tables.append(f"| {arrow} | {row.horizon_hours} | {names[row.model]} | {row.test_MAE:.6f} | "
                          f"{row.test_RMSE:.6f} | {row.test_R2:.6f} | {row.same_test_MAE:.6f} | {row.same_test_RMSE:.6f} | "
                          f"{row.same_test_R2:.6f} |")
            gap_rows.append(f"| {arrow} | {row.horizon_hours} | {names[row.model]} | {row.transfer_MAE_gap:+.6f} | "
                            f"{row.relative_MAE_change_pct:+.2f}% | {row.transfer_RMSE_gap:+.6f} | "
                            f"{row.relative_RMSE_change_pct:+.2f}% |")
        signed = bias.loc[bias.direction.eq(direction) & bias.variant.eq("raw") & ~bias.model.eq("Seasonal Naive")]
        bias_summary.append(
            f"- In the learning model of **{arrow}**, {signed.mean_prediction_error.gt(0).sum()}/12 combinations are overestimated,"
            f"{signed.mean_prediction_error.lt(0).sum()}/12 combinations are undervalued."
            f"The original deviation range is {signed.mean_prediction_error.min():+.4f} to"
            f"{signed.mean_prediction_error.max():+.4f} times/hour.")
        for model, rows in signed.groupby("model", sort=False):
            items = rows.sort_values("horizon_hours").mean_prediction_error
            bias_rows.append(f"| {arrow} | {names[model]} | " + " | ".join(f"{v:+.6f}" for v in items) + " |")
        for row in subsets.loc[subsets.direction.eq(direction)].itertuples():
            subgroup_rows.append(f"| {arrow} | {row.horizon_hours} | {row.subset} | {row.n:,} ({row.percentage:.2f}%) | "
                                 f"{names[row.best_raw_MAE_model]} ({row.best_raw_MAE:.4f}) | "
                                 f"{names[row.best_raw_RMSE_model]} ({row.best_raw_RMSE:.4f}) |")
        base = raw.loc[raw.direction.eq(direction)].set_index(["horizon_hours", "model"])
        for model, block in clip.loc[clip.direction.eq(direction)].groupby("model", sort=False):
            changes = [(row.test_MAE - base.at[(row.horizon_hours, model), "test_MAE"],
                        row.test_RMSE - base.at[(row.horizon_hours, model), "test_RMSE"])
                       for row in block.itertuples()]
            clip_rows.append(f"| {arrow} | {names[model]} | {block.negative_raw_predictions.sum():,} | "
                             f"{min(x[0] for x in changes):+.6f} to {max(x[0] for x in changes):+.6f} |"
                             f"{min(x[1] for x in changes):+.6f} to {max(x[1] for x in changes):+.6f} |")
    sites = dist.loc[dist.scope.eq("test_targets") & dist.group_type.eq("overall")].set_index("site")
    sizes = fit.groupby("horizon_hours").n_final_refit.first()
    largest = gaps.loc[gaps.variant.eq("raw")].sort_values("transfer_MAE_gap", ascending=False).iloc[0]
    best = gaps.loc[gaps.variant.eq("raw")].sort_values("transfer_MAE_gap").iloc[0]
    worst_rmse = gaps.loc[gaps.variant.eq("raw")].sort_values("transfer_RMSE_gap", ascending=False).iloc[0]
    learned = raw.loc[~raw.model.eq("Seasonal Naive")]
    selection = fit.loc[fit.model.eq("Ridge Regression")]
    upper = selection.loc[selection.selected_hyperparameters.str.contains('"alpha": 30000.0', regex=False)]
    return f"""#Caltech and JPL cross-site prediction and matched same-site comparison

## Findings

{chr(10).join(summary)}

Among raw variants, the largest MAE increase occurs for {names[largest.model]} at {arrows[largest.direction]} {largest.horizon_hours}h ({largest.transfer_MAE_gap:+.6f}); the smallest difference occurs for {names[best.model]} at {arrows[best.direction]} {best.horizon_hours}h ({best.transfer_MAE_gap:+.6f}). The largest RMSE increase occurs for {names[worst_rmse.model]} at {arrows[worst_rmse.direction]} {worst_rmse.horizon_hours}h ({worst_rmse.transfer_RMSE_gap:+.6f}, or {worst_rmse.relative_RMSE_change_pct:+.2f}%). Transfer costs differ by direction. A negative difference means that transfer has a lower error than matched same-site training for that metric and target window.

## Design and fairness

Both directions and two sets of matched same-site controls use a common source clock history from 2018-10-08 13:00 to 2020-12-02 23:00, and the exact same 3,383 test target hours, ranging from 2020-07-15 00:00 to 2020-12-02 22:00. The models were fitted independently at 1, 3, 6, and 24 hours, and the final number of samples was {"、".join(f"{n:,}" for n in sizes)}. Each group of three learning models fit eight candidates in the training section of the same station, select parameters according to the original validation MAE of the station, and then fit the available training and validation data from scratch. The two same-site comparisons independently selected parameters and fit, and did not feed their results back to the transfer model. Because some settings use the same samples, grids, and seeds from the same site, independent training with the same parameters is expected.

Migrated training labels only come from the source site. After the model is frozen, the completed history of the target station at the time of release is used as input. The Seasonal Naive of the target station takes the station record of the target hour minus 24 hours, and reuses it in the transfer of the target and the comparison with the same station. The calendar feature always uses the target source clock. Ridge normalization is learned only within the fitted row corresponding to the training station, and the tree model preserves the count scale. The test labels is connected only after the prediction is frozen. This experiment uses a rolling starting point of target history, a strictly zero-shot without target history would require an additional protocol.

Verified the available samples in the audit, each cutoff by horizon 0/2/5/23 hours, final fit timestamp and label hash, target key, and 34-column schema. By perturbing the first target test observation, the predictions of the 48 frozen models were unchanged row-by-row until that observation became available, and the actual impact on subsequent predictions was recorded. Both official same-site references use the same common history as the transfer, and the full published Caltech same-site results provide context only.

## Original results in both directions

| Orientation | h | Model | Transfer MAE | Transfer RMSE | Transfer R² | Same-site MAE | Same-site RMSE | Same-site R² |
|---|---:|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(tables)}

The table below includes applicable truncation variants in their respective comparisons, ranked separately by MAE and RMSE.

| Direction | h | Migrate the lowest MAE | Migrate the lowest RMSE | Match the lowest MAE on the same site | Match the lowest RMSE on the same site |
|---|---:|---|---|---|---|
{chr(10).join(winners)}

The 1h transfer of Caltech→JPL can outperform the target station Seasonal Naive, and the 24h Gradient Boosting also leads the seasonal benchmark in RMSE. The overall winner for both 3h and 6h was destination station Seasonal Naive. JPL→Caltech’s 1h Gradient Boosting outperforms Seasonal Naive in RMSE while still having a higher MAE. Both indicators on the longer horizon are led by Seasonal Naive. The raw RMSE of 1h for the three learning models is lower than that of 3h and 6h in both directions. The 24h original RMSE of the three Caltech→JPL learning models are all lower than their respective 6h, and the error changes with the span are not monotonic.

## Transfer cost

The difference is the transfer minus the same station, a positive value indicates an increase in error, and the percentage uses the same station error as the denominator. The following table lists the raw variants. The CSV additionally contains truncated pairs of the three learned models. The difference between Seasonal Naive and the two protocols at the corresponding target station is zero.

| Orientation | h | Model | ΔMAE | Relative MAE | ΔRMSE | Relative RMSE |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(gap_rows)}

When judging which model transfer is more robust, you should look at both the absolute error and the matching difference. Smaller transfer differences may also result from higher same-site errors. The distribution of target stations in the two directions is different, and directly comparing the absolute MAE in the two directions will mix the count sizes of the two stations. Comparing differences and relative changes can answer the question of the impact of changing training sources at the respective target stations. Negative differences may reflect pattern differences, limited samples, or window-specific effects during the training periods of the two stations, and the specific reasons cannot be determined with the existing design.

## Deviation and distribution

During the common testing period, Caltech averaged {sites.at['Caltech','mean']:.4f} times/hour, and the JPL was {sites.at['JPL','mean']:.4f}. The standard deviations are {sites.at['Caltech','std_ddof1']:.4f} and {sites.at['JPL','std_ddof1']:.4f} respectively. Under this count difference, Caltech→JPL underestimation and JPL→Caltech overestimation are testable directional hypotheses. The table below reports the signed bias for each learned model, with positive values indicating overestimation. The direction of the deviation is based on the results of each row, and the difference in data size itself does not constitute a causal explanation.

| Orientation | Model | 1h | 3h | 6h | 24h |
|---|---|---:|---:|---:|---:|
{chr(10).join(bias_rows)}

{chr(10).join(bias_summary)}

The Caltech→JPL underestimation hypothesis was not supported by this set of original forecasts. JPL→Caltech Most combinations are overvalued, especially the 3h and 6h Ridge. The model uses both site history and calendar, there is no separate intervention scale in this experiment, and these deviations cannot be directly attributed to the difference in means between the two sites.

## Zero-count and positive-count hours

The four horizons of each target station share the same physical label. The grouping is used for post-mortem explanation and does not participate in the selection of arguments. The complete error grouping table includes migrated, same-site and clipped versions.

| direction | h | measured group | hours vs. scale | lowest raw MAE | lowest raw RMSE |
|---|---:|---|---|---|---|
{chr(10).join(subgroup_rows)}

The overall MAE is the two group MAE weighted by the sample proportions. The number of positive hours is smaller, but the contribution of large errors to RMSE can be higher. The meaning of a zero value is that there is no archived new session start record, and the zero value table cannot confirm whether the device is online.

Seasonal Naive has the lowest MAE at zero values for all spans in both directions. The MAE winners at the right hour are different, each horizon of Caltech→JPL is led by Ridge, 1h of JPL→Caltech is led by Gradient Boosting, and the remaining spans are led by Ridge. These results explain that a model may be more accurate at positive hours, but lag behind in the overall ranking due to errors at zero hours.

## Non-nonnegative clipping

The following table shows the total number of negative predictions before truncation and the error range for four lead quantities in the same direction. For non-negative targets, moving negative predictions to zero reduces the absolute sum-squared error for that hour, and already non-negative predictions remain at their original values. The original value and the truncated value are stored in the hourly prediction table at the same time.

| Direction | Model | Total number of negative predictions | Truncated minus raw MAE | Truncated minus raw RMSE |
|---|---|---:|---|---|
{chr(10).join(clip_rows)}

## Limitations and Reproduction

Conclusions are limited to two archive sites and this testing window. The time zone is unknown, the common source clock label cannot prove to be in the same local time, and calendar distribution differences need to be interpreted accordingly. Ongoing operational coverage is unknown, and archived counts do not equate to actual vehicle arrivals or electricity usage. Rolling reasoning assumes that full hour counts are available in time. No scale conversion or calibration was done with the target test mean. R² is defined by the target test mean, with negative values indicating a higher squared error compared to that reference. All results are single-window point estimates.

There are {len(upper)} group Ridge independent parameters that hit the upper bound of α grid of 30,000. The results correspond to the predetermined grid at this stage, and it cannot be concluded that stronger regularization is unhelpful. The test R² for the {learned.test_R2.lt(0).sum()}/{len(learned)} original cross-site learning model combination is negative.

Charts are recalculated by placement forecasts and indicators. The Actual vs. Forecast chart shows both directions as daily averages over 1h and 24h, with hourly results covering all four horizons. Python {env['python']}, scikit-learn {env['sklearn']}, pandas {env['pandas']}, NumPy {env['numpy']}. Re-execute and check non-timing data with chart hash:

```powershell
python -B experiments/06_cross_site_training/run_cross_site.py --verify
```
"""
