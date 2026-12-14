"""Post-hoc subgroup analysis, figures, and research report."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import score


STYLE = {
    "Seasonal Naive": ("Seasonal Naive", "#24657D", "o"),
    "Ridge Regression": ("Ridge", "#A65328", "s"),
    "Random Forest": ("Random Forest", "#287557", "^"),
    "Gradient Boosting": ("Gradient Boosting", "#655099", "D"),
}
FIGURE_ROOT = "results/figures/multi_horizon"
FIGURE_NAMES = [
    "mae_vs_horizon.png", "rmse_vs_horizon.png", "r2_vs_horizon.png", "model_comparison_by_horizon.png",
    *[f"actual_vs_predicted_{h}h.png" for h in (1, 3, 6, 24)],
    "zero_vs_positive_mae.png", "zero_vs_positive_rmse.png",
]


def error_breakdown(predictions):
    test = predictions.loc[predictions.partition.eq("test")]
    rows = []
    for (h, model, variant), data in test.groupby(["horizon_hours", "model", "prediction_variant"], sort=False):
        for group, mask in [("zero", data.actual.eq(0)), ("positive", data.actual.gt(0))]:
            part = data.loc[mask]
            metrics = score(part.actual, part.prediction)
            rows.append({
                "horizon_hours": h, "model": model, "prediction_variant": variant, "group": group,
                "n": len(part), "n_test": len(data), "percentage_of_test": 100 * len(part) / len(data),
                "MAE": metrics["MAE"], "RMSE": metrics["RMSE"],
            })
    detailed = pd.DataFrame(rows)
    totals = []
    primary = detailed.loc[detailed.prediction_variant.eq("raw")]
    for (h, group), block in primary.groupby(["horizon_hours", "group"], sort=False):
        for column in ["n", "n_test", "percentage_of_test"]:
            assert block[column].nunique() == 1
        top = block.iloc[0]
        mae, rmse = block.loc[block.MAE.idxmin()], block.loc[block.RMSE.idxmin()]
        totals.append({"horizon_hours": h, "group": group, "n": top.n, "n_test": top.n_test,
                       "percentage_of_test": top.percentage_of_test, "best_raw_MAE_model": mae.model,
                       "best_raw_MAE": mae.MAE, "best_raw_RMSE_model": rmse.model, "best_raw_RMSE": rmse.RMSE})
    return detailed, pd.DataFrame(totals)


def create_figures(directory, primary, clipped, predictions, subgroup, horizons):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "grid.alpha": .22,
                         "figure.titlesize": 15, "axes.titlesize": 11})
    axis_x = np.arange(len(horizons))
    ticks = [f"{h}h" for h in horizons]

    def save(fig, filename):
        fig.savefig(directory / filename, dpi=180, facecolor="white")
        plt.close(fig)

    for col, metric, file in [("test_MAE", "MAE", "mae_vs_horizon.png"),
                              ("test_RMSE", "RMSE", "rmse_vs_horizon.png"),
                              ("test_R2", "R²", "r2_vs_horizon.png")]:
        fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
        for model, (label, color, marker) in STYLE.items():
            y = primary.loc[primary.model.eq(model)].set_index("horizon_hours").loc[horizons, col]
            ax.plot(axis_x, y, color=color, marker=marker, lw=1.8, label=label)
        ax.set(xticks=axis_x, xticklabels=ticks, xlabel="Forecast horizon",
               ylabel=metric if col == "test_R2" else f"{metric} (recorded starts/hour)",
               title=f"Caltech test {metric} by forecast horizon · Raw forecasts")
        ax.grid(axis="y")
        ax.legend(loc="best", ncols=2, frameon=False)
        if col == "test_R2":
            ax.axhline(0, color="#6B7179", lw=.8, ls=":")
        save(fig, file)

    fig, panels = plt.subplots(2, len(horizons), figsize=(13, 6.2), sharex="row", layout="constrained")
    fig.suptitle("Caltech model comparison by horizon · Raw forecasts")
    for i, metric in enumerate(("MAE", "RMSE")):
        maximum = primary[f"test_{metric}"].max()
        for j, h in enumerate(horizons):
            ax = panels[i, j]
            values = primary.loc[primary.horizon_hours.eq(h)].set_index("model").loc[list(STYLE), f"test_{metric}"]
            bars = ax.barh(range(4), values, color=[item[1] for item in STYLE.values()])
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
            ax.set_yticks(range(4), [item[0] for item in STYLE.values()] if j == 0 else [""] * 4)
            ax.invert_yaxis()
            ax.set_xlim(0, maximum * 1.28)
            ax.set(title=f"{h}h · {metric}", xlabel="Recorded starts/hour")
            ax.grid(axis="x")
    save(fig, "model_comparison_by_horizon.png")

    test = predictions.loc[predictions.partition.eq("test")]
    for h in horizons:
        fig, panels = plt.subplots(2, 2, figsize=(11.5, 6.0), sharex=True, sharey=True, layout="constrained")
        fig.suptitle(f"Caltech {h}-hour forecasts · Daily means of all held-out hourly targets")
        for ax, (model, (label, color, _)) in zip(panels.flat, STYLE.items()):
            blocks = test.loc[test.horizon_hours.eq(h) & test.model.eq(model)]
            raw = blocks.loc[blocks.prediction_variant.eq("raw")].set_index("target_hour")
            daily = raw[["actual", "prediction"]].resample("D").mean()
            ax.plot(daily.index, daily.actual, color="#272C34", label="Actual", lw=1.2)
            ax.plot(daily.index, daily.prediction, color=color, label="Raw", lw=1.1)
            if (clipped.horizon_hours.eq(h) & clipped.model.eq(model)).any():
                extra = blocks.loc[blocks.prediction_variant.eq("nonnegative")].set_index("target_hour")
                daily_clip = extra.prediction.resample("D").mean()
                ax.plot(daily_clip.index, daily_clip, color=color, ls="--", label="Clipped", lw=1.)
            ax.set_title(label, loc="left")
            ax.grid(axis="y")
            ax.legend(loc="upper left", frameon=False, ncols=3, fontsize=8)
        for ax in panels[:, 0]:
            ax.set_ylabel("Recorded starts/hour")
        for ax in panels[-1]:
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            ax.set_xlabel("Target day (2020 source clock)")
        save(fig, f"actual_vs_predicted_{h}h.png")

    sub = subgroup.loc[subgroup.prediction_variant.eq("raw")]
    for metric in ("MAE", "RMSE"):
        fig, panels = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
        fig.suptitle(f"Caltech {metric} on zero-count and positive-count hours · Raw forecasts")
        for ax, group in zip(panels, ("zero", "positive")):
            rows = sub.loc[sub.group.eq(group)]
            for model, (label, color, marker) in STYLE.items():
                values = rows.loc[rows.model.eq(model)].set_index("horizon_hours").loc[horizons, metric]
                ax.plot(axis_x, values, color=color, marker=marker, lw=1.55, label=label)
            ax.set(xticks=axis_x, xticklabels=ticks, xlabel="Forecast horizon",
                   ylabel=f"{metric} (recorded starts/hour)", title=f"{group.capitalize()} observed count")
            ax.grid(axis="y")
        panels[1].legend(loc="best", frameon=False, fontsize=8)
        save(fig, f"zero_vs_positive_{metric.lower()}.png")


def research_report(primary, clipped, split, fit, trials, subset, subset_summary, reference, env):
    labels = {key: value[0] for key, value in STYLE.items()}
    horizons = sorted(primary.horizon_hours.unique())
    all_metrics = pd.concat([primary, clipped], ignore_index=True)

    def display(row):
        return labels[row.model] + ("Truncate" if row.prediction_variant == "nonnegative" else "")

    scores, winners, patterns, dem, zeros, clip_rows, params, gaps, rf_gb = [], [], [], [], [], [], [], [], []
    for h in horizons:
        raw = primary.loc[primary.horizon_hours.eq(h)].set_index("model")
        mixed = all_metrics.loc[all_metrics.horizon_hours.eq(h)]
        for model in STYLE:
            r = raw.loc[model]
            scores.append(f"| {h} | {labels[model]} | {r.test_MAE:.6f} | {r.test_RMSE:.6f} | {r.test_R2:.6f} |")
        winners.append(f"| {h} | {labels[raw.test_MAE.idxmin()]} ({raw.test_MAE.min():.6f}) | "
                       f"{labels[raw.test_RMSE.idxmin()]} ({raw.test_RMSE.min():.6f}) | "
                       f"{display(mixed.loc[mixed.test_MAE.idxmin()])} | {display(mixed.loc[mixed.test_RMSE.idxmin()])} |")
        count = split.loc[split.horizon_hours.eq(h)].set_index("partition")
        dem.append(f"| {h} | {count.at['train','eligible_n']:,} | {count.at['validation','eligible_n']:,} | "
                   f"{fit.loc[fit.horizon_hours.eq(h),'n_final_refit'].iloc[0]:,} | "
                   f"{count.at['test','eligible_n']:,} | {count.at['test','first_issue']} | "
                   f"{count.at['train','excluded_label_release']} / {count.at['validation','excluded_label_release']} |")
        for r in subset_summary.loc[subset_summary.horizon_hours.eq(h)].itertuples():
            zeros.append(f"| {h} | {r.group} | {r.n:,} | {r.percentage_of_test:.2f}% | "
                         f"{labels[r.best_raw_MAE_model]} ({r.best_raw_MAE:.6f}) | "
                         f"{labels[r.best_raw_RMSE_model]} ({r.best_raw_RMSE:.6f}) |")
        for r in clipped.loc[clipped.horizon_hours.eq(h)].itertuples():
            clip_rows.append(f"| {h} | {labels[r.model]} | {r.raw_test_negative_predictions:,} | "
                             f"{r.delta_test_MAE:+.6f} | {r.delta_test_RMSE:+.6f} |")
        for r in fit.loc[fit.horizon_hours.eq(h)].itertuples():
            js = json.loads(r.selected_hyperparameters)
            parameters = "、".join(f"{k}={v}" for k, v in js.items()
                                   if k not in {"loss", "n_iter_no_change", "random_state", "n_jobs", "solver"})
            params.append(f"| {h} | {labels[r.model]} | {parameters} | {r.final_training_timestamps_sha256[:12]} |")
        for model in list(STYLE)[1:]:
            options = trials.loc[trials.horizon_hours.eq(h) & trials.model.eq(model)]
            chosen = options.loc[options.selected].iloc[0]
            best_train = options.loc[options.train_MAE.idxmin()]
            gaps.append(f"| {h} | {labels[model]} | {chosen.train_MAE:.6f} | {chosen.validation_MAE:.6f} | "
                        f"{best_train.validation_MAE:.6f} |")
        rf, gb = raw.loc[["Random Forest", "Gradient Boosting"]].itertuples(index=False)
        rf_gb.append(f"| {h} | {gb.test_MAE-rf.test_MAE:+.6f} | {gb.test_RMSE-rf.test_RMSE:+.6f} |")
    for model, data in primary.groupby("model", sort=False):
        seq = data.sort_values("horizon_hours")
        patterns.append(f"- The MAE of **{labels[model]}** is" + " → ".join(f"{v:.4f}" for v in seq.test_MAE)
                        + ", RMSE is" + " → ".join(f"{v:.4f}" for v in seq.test_RMSE) + "。")
    relative = []
    ridge = primary.loc[primary.model.eq("Ridge Regression")].set_index("horizon_hours")
    for model in ("Random Forest", "Gradient Boosting"):
        tree = primary.loc[primary.model.eq(model)].set_index("horizon_hours")
        for metric in ("MAE", "RMSE"):
            wins = [str(h) for h in horizons if tree.at[h, f"test_{metric}"] < ridge.at[h, f"test_{metric}"]]
            relative.append(f"- Horizons where raw {labels[model]} {metric} is lower than raw Ridge: "
                            + ("、".join(wins) + "Hour." if wins else "none."))
    return f"""# Caltech multi-horizon charging session-start forecasting

## Experimental definition

The target is the number of session starts recorded per hour within the source clock. Let t be the starting point of the last completed hour and issue a forecast of y(t+h) at t+1h. Each h is trained separately using hourly rolling starting points and direct predictions. Using the same set of 34 columns, 4 columns of demand history anchored at t and 30 columns of calendar characteristics determined by the target hour t+h. Seasonal Naive takes y(t+h−24). The test period has been completed and real observations are available for subsequent starting points.

Reuse Phase 3 boundaries and automated verification. Filter by target hour, eliminate samples involving incomplete boundary hours, and retain the zero values and peak values of the original view. Each model trains candidates on the same initial training session, using only the untruncated validation MAE parameters. The parameters are re-selected for each advance, and the official 1h 8 Ridge alpha, 8 groups of RF and 8 groups of GB settings are used. Configuration contains original 1h preferences and fixed seed 42. The final three models were refitted with the same training and validation timestamps, and Ridge normalization was also refitted. The test label is not used for fitting or selection.

| h | Initial training | Validation | Final fit | Test | First test release time | Boundary culling Training/validation |
|---:|---:|---:|---:|---:|---|---:|
{chr(10).join(dem)}

The test target range is 2020-07-15 00:00 to 2020-12-02 22:00. After key-by-key verification, the target hours selected for each lead time are exactly the same. Please see the segmentation table for timestamp hashing, historical boundary elimination and warm-up quantity. The row-by-row maximum predicted absolute difference of the official 1h results is {reference:.3g}, and the indicators, candidate selection, and final fitting timestamp all pass the reference check.

## Original predictions and model rankings

| h | Model | MAE | RMSE | R² |
|---:|---|---:|---:|---:|
{chr(10).join(scores)}

| h | Raw MAE lowest | Raw RMSE lowest | With truncated MAE lowest | With truncated RMSE lowest |
|---:|---|---|---|---|
{chr(10).join(winners)}

{chr(10).join(patterns)}

The reference for Seasonal Naive is always the observation 24 hours before the target hour. For the same target hour, this reference value is the same for different leads and is available at each release time. Therefore its error curve remains flat. The short-term history of the learned model and the target distance change with h, and the candidate selection and available training samples also change with h.

{chr(10).join(relative)}

The following table subtracts the original Random Forest error from the original Gradient Boosting error. Negative values indicate lower Gradient Boosting, allowing a direct check to see whether its 1h advantage persists at longer lead times.

| h | GB − RF MAE | GB − RF RMSE |
|---:|---:|---:|
{chr(10).join(rf_gb)}

The zero point of R² is referenced to the actual mean of the test window, and a negative value indicates that the squared error is higher than this reference. This reference mean is used to define the metric and is not a deployable test period prediction rule.

## Zero counts, positive counts, and clipping

Slices are defined based on post-measurement targets and are only used to explain errors. The table below shows the sample proportions and slice winners for the original model. The full MAE, RMSE, number of samples, and proportions for each model are at `horizon_error_breakdown.csv`, including applicable truncated variants.

| h | subset | hours | proportion | lowest raw MAE | lowest raw RMSE |
|---:|---|---:|---:|---|---|
{chr(10).join(zeros)}

All leads match the same set of actual values and therefore have the same proportion of zero values. The overall MAE is the hourly weighted average of the two subset MAEs, and the overall RMSE is the weighted square root of the grouped squared errors. When the proportion of zero values is high, the zero value error has a greater weight on the overall MAE ranking. Large errors with positive values can still significantly affect the RMSE.

| h | model | negative test prediction before truncation | after truncation − raw MAE | after truncation − raw RMSE |
|---:|---|---:|---:|---:|
{chr(10).join(clip_rows)}

For non-negative measured values, truncating the negative predictions to zero reduces the absolute and squared errors at that point. Only models and leads for negative validation or test predictions are listed in the table. The row-by-row raw predictions of the Random Forest are also saved to check the number of negative values. The truncation rule is fixed and does not participate in the selection.

## Model selection and fitting windows

| h | Model | Selected parameters | Final fitting timestamp SHA-256 prefix |
|---:|---|---|---|
{chr(10).join(params)}

| h | Model | Selected candidate training MAE | Selected candidate validation MAE | Validation MAE of candidate with lowest training error |
|---:|---|---:|---:|---:|
{chr(10).join(gaps)}

If the candidate for the minimum training error is different from the candidate for the minimum verification error, it means that further reducing the in-sample error does not bring the same later benefits. The demand distributions for training, validation, and testing are different, and formal testing uses training plus validation refitting. The absolute error gap cannot be attributed to overfitting alone. The indicator covers only one test window at a site and does not provide uncertainty estimates across sites or periods. Neither the archive coverage status nor the time zone is known, a value of zero means no new sessions were logged, and the results rely on the assumption that the full hour count is available in time for publication.

## Reproduction

Dependencies continue to use the official one-hour version, and the operating environment is Python {env['python']}, scikit-learn {env['sklearn']}, pandas {env['pandas']}, NumPy {env['numpy']}, and Matplotlib {env['matplotlib']}.

```powershell
python -B experiments/04_multi_horizon/run_multi_horizon.py --verify
```

All charts are redrawn based on the predictions and statistics of the placement at this stage. In order to retain the existing one-hour pictures, the 10 pictures are placed in `results/figures/multi_horizon/`. Trend, model comparison, and grouped error plots show the four original models, and day-by-day actual vs. forecast plots also indicate the applicable truncated forecasts. The vertical axes of the two sub-graphs of the grouped chart are independent, and the value size is based on the coordinate axis and CSV. Experimental scope limited to Caltech.
"""
