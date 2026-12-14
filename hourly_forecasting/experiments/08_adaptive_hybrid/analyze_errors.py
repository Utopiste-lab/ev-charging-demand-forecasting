"""Render publication artifacts exclusively from saved prediction and metric tables."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_previous_results import FIGURES, METRICS, TABLE, read
from src.adaptive_hybrid.experts import CORE
from src.adaptive_hybrid.hybrid_forecaster import ABLATIONS, ADAPTIVE, EQUAL, RULE, STATIC

SN, HURDLE, RESIDUAL = CORE
BEST = "Best validation expert"
ADAPTED = "Adaptive target-calibrated"
SITE = ["Caltech full", "JPL matched"]
TRANSFER = ["Caltech->JPL", "JPL->Caltech"]
HORIZONS = [1, 3, 6, 24]
MAIN = [SN, HURDLE, RESIDUAL, STATIC, RULE, ADAPTIVE]
PALETTE = ["#444d5f", "#247b76", "#bd6b30", "#7957a5", "#ad4a77", "#225fb0", "#557f37", "#82705f"]
COLORS = dict(zip([*MAIN, ADAPTED, EQUAL], PALETTE))


def title(case):
    return case.replace("->", " → ")


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|",
                      *["| " + " | ".join(map(str, r)) + " |" for r in rows]])


def fig_sub(n, size=(11.6, 5.0), rows=1):
    columns = int(np.ceil(n / rows))
    fig, axs = plt.subplots(rows, columns, figsize=size, squeeze=False, layout="constrained")
    return fig, axs.ravel()


def finish(fig, axes, heading, name, folder, *, grid=True):
    fig.suptitle(heading, fontweight="semibold")
    if grid:
        for ax in axes:
            ax.grid(axis="y", alpha=.23, lw=.7)
            ax.set_axisbelow(True)
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return FIGURES / name


def lineplot(scores, models, groups, metric, name, heading, out):
    fig, axes = fig_sub(len(groups), (12, 4.9))
    for ax, case in zip(axes, groups):
        part = scores.loc[scores.case.eq(case)].pivot(index="horizon_hours", columns="model", values=metric)
        for i, model in enumerate(models):
            ax.plot(range(4), part.loc[HORIZONS, model], label=model, color=COLORS.get(model, PALETTE[i % len(PALETTE)]),
                    marker=["o","s","^","D","v","P","X"][i % 7], linewidth=1.7)
        ax.set(title=title(case), xlabel="Forecast horizon", ylabel=f"{metric} (starts/hour)" if metric in ("MAE", "RMSE") else metric)
        ax.set_xticks(range(4), [f"{h}h" for h in HORIZONS])
    axes[-1].legend(fontsize=8, loc="best")
    return finish(fig, axes, heading, name, out)


def figures(out, pred, score, w, wstat, rolling, bootstrap, cross, subgroup):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "semibold", "legend.frameon": False})
    folder = out / FIGURES
    products = [
        lineplot(score, MAIN, SITE, "MAE", "01_mae_by_horizon.png", "Official fixed window · mean absolute error", folder),
        lineplot(score, MAIN, SITE, "RMSE", "02_rmse_by_horizon.png", "Official fixed window · root mean squared error", folder),
        lineplot(score, [EQUAL, STATIC, RULE, ADAPTIVE], SITE, "MAE", "03_static_vs_adaptive.png",
                 "Static and conditional mixtures · fixed-window MAE", folder),
        lineplot(score, [*CORE, ADAPTIVE], SITE, "MAE", "04_experts_vs_hybrid.png", "Experts and full adaptive gate", folder),
    ]
    fig, axes = fig_sub(2, (11.6, 6.0), rows=2)
    for ax, case in zip(axes, SITE):
        sample = w.loc[w.case.eq(case) & w.horizon_hours.eq(1) & w.model.eq(ADAPTIVE)].set_index("target_hour")
        days = sample[["seasonal_weight", "hurdle_weight", "residual_weight"]].resample("D").mean()
        ax.stackplot(days.index, days.to_numpy().T, labels=CORE, colors=[COLORS[x] for x in CORE], alpha=.85)
        ax.set(title=title(case), ylim=(0, 1), ylabel="Daily mean weight")
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b %d"))
    axes[0].legend(ncol=3, loc="upper left", fontsize=8, facecolor="white", frameon=True)
    products.append(finish(fig, axes, "Weight allocation through the test window · 1h", "05_expert_weights_over_time.png", folder))
    fig, axes = fig_sub(2, (11.8, 4.6))
    sw = wstat.loc[wstat.model.eq(ADAPTIVE) & wstat.group_type.eq("overall")]
    for ax, case in zip(axes, SITE):
        cols = sw.loc[sw.case.eq(case)].pivot(index="horizon_hours", columns="expert", values="mean_weight").loc[HORIZONS]
        lower = np.zeros(4)
        for expert in CORE:
            ax.bar(range(4), cols[expert], bottom=lower, color=COLORS[expert], label=expert)
            lower += cols[expert]
        ax.set(title=title(case), ylabel="Mean weight", ylim=(0, 1), xlabel="Forecast horizon")
        ax.set_xticks(range(4), [f"{h}h" for h in HORIZONS])
    axes[-1].legend(loc="upper right", frameon=True)
    products.append(finish(fig, axes, "Average adaptive weights · site and horizon", "06_weights_by_site_horizon.png", folder))
    fig, axes = fig_sub(2, (11.8, 4.8))
    group = wstat.loc[wstat.model.eq(ADAPTIVE) & wstat.group_type.eq("observed_regime_posthoc") & wstat.horizon_hours.eq(1)]
    for ax, case in zip(axes, SITE):
        m = group.loc[group.case.eq(case)].pivot(index="expert", columns="group", values="mean_weight").loc[CORE]
        for i, regime in enumerate(["zero", "positive"]):
            ax.bar(np.arange(3) + (i - 0.5) * .32, m[regime], width=.32, label=regime.capitalize(), color=PALETTE[i])
        ax.set_xticks(range(3), CORE, rotation=13)
        ax.set(title=title(case), ylabel="Mean weight", ylim=(0, 1))
    axes[1].legend()
    products.append(finish(fig, axes, "Expert weights by observed demand · 1h, post-hoc", "07_weights_by_demand.png", folder))
    fig, axes = fig_sub(2, (11.7, 6.2), rows=2)
    for ax, case in zip(axes, SITE):
        sample = pred.loc[pred.case.eq(case) & pred.horizon_hours.eq(1)].set_index("target_hour")
        series = sample[["actual", f"model:{ADAPTIVE}", f"model:{SN}"]].resample("D").mean()
        for col, lab, color in zip(series, ["Actual", ADAPTIVE, SN], ["#202124", COLORS[ADAPTIVE], "#ad673d"]):
            ax.plot(series.index, series[col], label=lab, color=color, linewidth=1.25, alpha=.87)
        ax.set(title=title(case), ylabel="Daily mean starts/hour")
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b %d"))
    axes[0].legend(ncol=3, fontsize=8)
    products.append(finish(fig, axes, "Actual and forecast demand · full 1h test period", "08_actual_vs_predicted.png", folder))
    fig, axes = fig_sub(4, (11.8, 7.0), rows=2)
    for ax, (case, metric) in zip(axes, [(site, field) for site in SITE for field in ("MAE", "RMSE")]):
        r = rolling.loc[rolling.case.eq(case)]
        r = r.pivot(index=["window", "horizon_hours"], columns="model", values=metric)
        for model in [HURDLE, RESIDUAL, STATIC, ADAPTIVE]:
            delta = (r[model] - r[SN]).unstack("horizon_hours")
            ax.plot(range(12), delta.to_numpy().ravel(), label=model, lw=1.35, marker="o", ms=3, color=COLORS[model])
        ax.axhline(0, color="#657080", linewidth=.8)
        ax.set_xticks([1.5, 5.5, 9.5], ["R1", "R2", "R3"])
        ax.set(title=f"{case} · {metric}", ylabel=f"Δ{metric} vs Seasonal Naive")
    axes[0].legend(ncol=2, fontsize=7)
    products.append(finish(fig, axes, "Rolling tests · each group shows 1h, 3h, 6h and 24h", "09_rolling_window_performance.png", folder))
    fig, axes = fig_sub(4, (11.8, 7.3), rows=2)
    for ax, (case, metric) in zip(axes, [(site, field) for site in SITE for field in ("MAE", "RMSE")]):
        block = bootstrap.loc[bootstrap.model.eq(ADAPTIVE) & bootstrap.case.eq(case) & bootstrap.metric.eq(metric) & bootstrap.baseline.eq(SN)]
        for i, length in enumerate([168, 24]):
            r = block.loc[block.block_hours.eq(length)].set_index("horizon_hours").loc[HORIZONS]
            pos = np.arange(4) + (i - 0.5) * .17
            ax.scatter(r.difference, pos, marker="o" if length == 168 else "s", color=PALETTE[i], label=f"{length}h blocks")
            ax.hlines(pos, r.ci_low, r.ci_high, color=PALETTE[i], lw=1.5)
        ax.axvline(0, color="#414957", lw=.8)
        ax.set_yticks(range(4), [f"{h}h" for h in HORIZONS])
        ax.set(title=f"{case} · {metric}", xlabel=f"Adaptive minus seasonal {metric}")
    axes[0].legend(fontsize=8)
    products.append(finish(fig, axes, "Paired moving-block bootstrap · 95% percentile intervals", "10_bootstrap_intervals.png", folder))
    fig, axes = fig_sub(2, (12.2, 5.3))
    for ax, case in zip(axes, SITE):
        r = score.loc[score.case.eq(case)].pivot(index="horizon_hours", columns="model", values="MAE").loc[HORIZONS]
        variants = [*CORE, EQUAL, STATIC, *ABLATIONS]
        matrix = (r[variants].sub(r[ADAPTIVE], axis=0)).to_numpy().T
        limit = max(np.abs(matrix).max(), .001)
        c = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(4), [f"{h}h" for h in HORIZONS])
        ax.set_yticks(range(len(variants)), [v.replace("Adaptive without ", "No ") for v in variants], fontsize=8)
        ax.set_title(case)
        fig.colorbar(c, ax=ax, fraction=.045, label="ΔMAE vs full gate")
    products.append(finish(fig, axes, "Ablations and simple controls · negative values favor the variant", "11_ablation_comparison.png", folder, grid=False))
    fig, axes = fig_sub(2, (11.8, 5.1))
    for ax, case in zip(axes, TRANSFER):
        r = cross.loc[cross.case.eq(case) & cross.model.isin([STATIC, RULE, ADAPTIVE, ADAPTED])]
        for model in [STATIC, RULE, ADAPTIVE, ADAPTED]:
            sample = r.loc[r.model.eq(model)].set_index("horizon_hours").loc[HORIZONS]
            ax.plot(range(4), sample.MAE_gap, color=COLORS[model], label=model, marker="o")
        ax.axhline(0, color="#414957", lw=.8)
        ax.set(title=title(case), ylabel="Transfer MAE minus matched MAE")
        ax.set_xticks(range(4), [f"{h}h" for h in HORIZONS])
    axes[-1].legend(fontsize=8)
    products.append(finish(fig, axes, "Matched transfer gaps · source-only and target pretest calibration", "12_cross_site_transfer.png", folder))
    fig, axes = fig_sub(2, (11.7, 6.4), rows=2)
    for ax, case in zip(axes, SITE):
        sample = pred.loc[pred.case.eq(case) & pred.horizon_hours.eq(1)].sort_values("target_hour").iloc[:168]
        for model in CORE:
            ax.plot(sample.target_hour, sample[f"model:{model}"], color=COLORS[model], alpha=.62, lw=.9, label=model)
        ax.plot(sample.target_hour, sample[f"model:{ADAPTIVE}"], color=COLORS[ADAPTIVE], lw=1.75, label=ADAPTIVE)
        ax.scatter(sample.target_hour, sample.actual, s=7, alpha=.50, color="#202124", label="Actual")
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b %d"))
        ax.set(title=case, ylabel="Recorded starts/hour")
    axes[0].legend(ncol=5, fontsize=7)
    products.append(finish(fig, axes, "Gate examples · first chronological test week, 1h", "13_gate_prediction_examples.png", folder))
    fig, axes = fig_sub(2, (11.8, 4.8))
    for ax, (case, metric) in zip(axes, [(SITE[0], "MAE"), (SITE[1], "MAE")]):
        s = subgroup.loc[subgroup.case.eq(case) & subgroup.horizon_hours.eq(1) & subgroup.window.eq("official")
                         & subgroup.partition.eq("test") & subgroup.model.isin([*CORE, ADAPTIVE])]
        values = s.pivot(index="model", columns="regime", values=metric).loc[[*CORE, ADAPTIVE]]
        for i, group in enumerate(["zero", "positive"]):
            ax.bar(np.arange(4) + (i - .5) * .35, values[group], width=.35, label=group, color=PALETTE[i])
        ax.set_xticks(range(4), values.index, rotation=14)
        ax.set(title=case, ylabel="Mean absolute error (starts/hour)")
    axes[1].legend()
    products.append(finish(fig, axes, "Demand-regime errors · 1h, observed post-hoc", "14_zero_positive_errors.png", folder))
    return products


def improved(frame, method, baseline, metric):
    values = frame.pivot(index=["window", "case", "horizon_hours"], columns="model", values=metric)
    paired = values[[method, baseline]].dropna()
    return f"{(paired[method] < paired[baseline]).sum()}/{len(paired)}"


def median_diagnostics(prediction):
    rows = []
    for (case, horizon), frame in prediction.groupby(["case", "horizon_hours"], sort=False):
        y = frame.actual.to_numpy()
        zero_mae = np.abs(y).mean()
        zero_rmse = np.sqrt(np.square(y.astype(float)).mean())
        error = frame["model:Hurdle median"].to_numpy() - y
        mae, rmse = np.abs(error).mean(), np.sqrt(np.square(error).mean())
        rows.append([title(case), horizon, f"{mae:.6f}", f"{rmse:.6f}", f"{zero_mae:.6f}", f"{zero_rmse:.6f}",
                     f"{np.abs(frame[f'model:{ADAPTIVE}'].to_numpy() - y).mean():.6f}"])
    return table(['Setting', 'Horizon (h)', "Median MAE", "Median RMSE", "Constant zero MAE", "Constant zero RMSE", 'Full gate MAE'], rows)


def supplement_text(project, rolling, saved, prediction, boot, median, subgroup):
    fixed = boot.loc[boot.suite.eq("Experiment 07") & boot.model.isin([HURDLE, RESIDUAL])]
    md = median.loc[median.partition.eq("test") & median.window.eq("official")]
    diagnostics = []
    for site in SITE:
        s = rolling.loc[rolling.case.eq(site)]
        for method in (HURDLE, RESIDUAL):
            line = [site, method, improved(s, method, SN, "MAE"), improved(s, method, SN, "RMSE")]
            for window in ["R1", "R2", "R3"]:
                line.append(improved(s.loc[s.window.eq(window)], method, SN, "MAE"))
            diagnostics.append(line)
    intervals = []
    for (site, model, metric), g in fixed.groupby(["case","model","metric"], sort=False):
        counts = []
        for length in (168, 24):
            q = g.loc[g.block_hours.eq(length)]
            counts.append(f"{(q.ci_high < 0).sum()}/4")
        intervals.append([title(site), model, metric, *counts])
    medians = []
    for site in SITE + TRANSFER:
        rows = md.loc[md.case.eq(site)]
        if not rows.empty:
            medians.append([title(site), improved(rows, "Hurdle median", HURDLE, "MAE"),
                            improved(rows, "Hurdle median", HURDLE, "RMSE"),
                            improved(rows, "Hurdle median", SN, "MAE")])
    regimes = []
    for site in SITE:
        rows = subgroup.loc[subgroup.case.eq(site) & subgroup.window.eq("official") & subgroup.partition.eq("test")
                            & subgroup.regime.isin(["zero","positive"]) & subgroup.model.isin([HURDLE, "Hurdle median"])]
        for group in ("zero", "positive"):
            g = rows.loc[rows.regime.eq(group)]
            regimes.append([site, group, improved(g, "Hurdle median", HURDLE, "MAE"),
                            improved(g, "Hurdle median", HURDLE, "RMSE")])
    corrections, ranks = [], []
    for (window, case, h), rows in saved.groupby(["window","case","horizon_hours"], sort=False):
        if case == SITE[0]:
            e = rows[f"model:{RESIDUAL}"] - rows.actual
            b = rows[f"model:{SN}"] - rows.actual
            corrections.append([window, h, f"{e.mean():+.4f}", f"{b.mean():+.4f}", f"{(e.abs() > b.abs()).mean():.1%}"])
        scoreboard = rolling.loc[rolling.window.eq(window) & rolling.case.eq(case) & rolling.horizon_hours.eq(h)]
        ranks.append([case, window, h, *(scoreboard.loc[scoreboard[metric].idxmin(), "model"] for metric in ("MAE","RMSE"))])
    empirical = []
    conditional_failures = 0
    for (site, h), sample in prediction.loc[prediction.case.isin(SITE)].groupby(["case","horizon_hours"], sort=False):
        for label, chosen in (("All", sample), ("p>0.5", sample.loc[sample["Hurdle probability"].gt(0.5)])):
            if len(chosen):
                demand, median_prediction = chosen.actual, chosen["model:Hurdle median"]
                conditional_failures += int(site == SITE[0] and label == "p>0.5"
                                            and demand.lt(median_prediction).mean() > 0.5)
                empirical.append([site, h, label, len(chosen), f"{demand.lt(median_prediction).mean():.3f}",
                                  f"{demand.le(median_prediction).mean():.3f}"])
    caltech_zero = sum((frame["model:Hurdle median"] - frame.actual).abs().mean() > frame.actual.mean()
                       for _, frame in prediction.loc[prediction.case.eq(SITE[0])].groupby("horizon_hours"))
    return f"""# Experiment 07 Supplementary verification

The original experiment saves the official fixed window results. This supplement supplements the out-of-time evidence with three equal-length rolling tests at each of the two sites. The three pre-fixed test starting points are {', '.join(project.cfg['rolling']['first_test_starts'])} (source clock). The calendar training, verification, and testing lengths of each window are 365, 42, and 42 days respectively. The three tests do not overlap with each other and all end before the official test. The training periods overlap, so window comparison is still dependent. All methods aligned for 1,008 target hours per window, site, and span. Ridge, Random Forest, and Gradient Boosting use existing training protocols, and search uses a pre-fixed subset of original candidates.

## Stability of each window

The following table lists the number of spans that the truncation method improves over Seasonal Naive. The cross-window count for each site–method was denominated with 12 window–span combinations, with each combination scored independently. R1–R3 in the table lists the MAE improvement numbers for each window.

{table(['site','method','MAE improvement','RMSE improvement','R1 MAE','R2 MAE','R3 MAE'], diagnostics)}

Caltech's window-by-window correction diagnostics are shown in the table below. The deviation is the forecast minus the true mean; the deterioration ratio is calculated as the number of hours in which the absolute error of the clipped residual model exceeds the seasonal baseline for the same hour.

{table(['window','Horizon (h)','corrected deviation','Seasonal bias','Fraction with increased error'], corrections)}

The lowest error model for each window is as follows. Different windows have different load levels and the raw absolute errors should be interpreted within the same window.

{table(['site','window','Horizon (h)','Minimum MAE','Minimum RMSE'], ranks)}

## Fixed window pairwise block resampling

Do a linear moving-block bootstrap according to the common target key of each pair of predictions, and resample pairs of consecutive blocks each time and intercept them to the original length. 2,500 runs per group, main analysis 168h, sensitivity 24h. RMSE first calculates the mean square error within each sample and then takes the square root. CSV records observation difference, bootstrap mean difference, 95% percentile interval, and winning proportion. The table below only counts the number of intervals that are completely below zero. Results depend on the current test window, block length, and approximate stationarity, and multiple comparisons are descriptive.

{table(['Setting','method','index','168h interval improvement','24h interval improvement'], intervals)}

## MAE-Directed Hurdle

Occurrence probabilities follow the Experiment 07 occurrence classifier selected for the corresponding window. Fitting a multiclass random forest using only released positive demand training rows estimates a conditionally positive probability mass function on the observed integer support. If p≤0.5, the minimum median is 0. Otherwise use q=1−0.5/p, taking the integer at which the conditionally positive CDF first reaches q. Each row verifies that the unconditional CDF is less than 0.5 before the median and reaches 0.5 at the median. Saves the CDF on both sides of the selected position. Finite samples, training support upper bounds, and calibration errors in probability of occurrence all affect estimates. This variant serves as an independent comparison of distribution diagnostics, with the master mix remaining as originally planned for the three experts.

{table(['Fixed window settings','Median beats expectation: MAE','Median beats expectation: RMSE','Median is better than Seasonal Naive MAE'], medians)}

{table(['Same-site','Observed demand group','Median beats expectation: MAE','Median beats expectation: RMSE'], regimes)}

Here are the frequencies of actual labels strictly below the predicted median and no higher than the predicted median. For calibrated discrete medians, 0.5 should fall somewhere in between; group coverage is sample diagnostic only. When the number of samples in the positive prediction group is small, it is not appropriate to certify the conditional distribution accordingly.

{table(['Same-site','Horizon (h)','probability group','Hour','Observed below','Observed at or below'], empirical)}

To discern the impact of the zero value scale on the MAE, a post hoc diagnostic control with a fixed output of 0 was added. This comparison requires no estimation. Caltech peers have {caltech_zero}/4 horizons with a median Hurdle MAE above constant zero. Caltech's p>0.5 group has more than half of the {conditional_failures}/4 horizons with actual values below the predicted median. The calculation of the median of the estimated distribution was verified and the empirical conditional distribution still had calibration bias in these subgroups.

{median_diagnostics(prediction)}

Both sites use source clocks, time zones and actual operational coverage are unknown. A value of zero indicates zero archive sessions. The above conclusions apply to archived records and their selected time windows.
"""


def main_text(score, pred, rolling, weights, subgroup, bootstrap, cross, sensitivity, shift, weeks, trials, project, versions):
    selected = score.loc[score.model.isin([*MAIN, BEST, ADAPTED])]
    main = []
    for (case, h), g in selected.groupby(["case", "horizon_hours"], sort=False):
        r = g.set_index("model")
        def report_value(name):
            return f"{r.at[name, 'MAE']:.4f} / {r.at[name, 'RMSE']:.4f}"
        winners = [r[metric].idxmin() for metric in ("MAE", "RMSE")]
        main.append([title(case), h, *[report_value(c) for c in (SN, BEST, STATIC, RULE, ADAPTIVE)], *winners])
    wt = []
    groups = weights.loc[weights.model.eq(ADAPTIVE) & weights.group_type.isin(["overall","observed_regime_posthoc","probability_regime"])]
    for (case, h), g in groups.groupby(["case", "horizon_hours"], sort=False):
        overall = g.loc[g.group_type.eq("overall")].sort_values("mean_weight", ascending=False)
        r = g.set_index(["group_type","group","expert"])
        def val(kind, group, field):
            return r.at[(kind, group, field), "mean_weight"] if (kind, group, field) in r.index else np.nan
        wt.append([title(case), h, overall.expert.iat[0], f"{overall.mean_weight.iat[0]:.2f}",
                   f"{val('observed_regime_posthoc','zero',SN):.2f}", f"{val('observed_regime_posthoc','positive',SN):.2f}",
                   f"{val('probability_regime','p<=0.5',HURDLE):.2f}", f"{val('probability_regime','p>0.5',HURDLE):.2f}",
                   f"{overall.avg_adjacent_total_variation.iat[0]:.3f}", f"{overall.weight_over_95_fraction.max():.1%}"])
    subgroup = subgroup.loc[subgroup.window.eq("official") & subgroup.partition.eq("test")]
    subgroup_rows = []
    for case in SITE + TRANSFER:
        for name in ("zero", "positive"):
            r = subgroup.loc[subgroup.case.eq(case) & subgroup.regime.eq(name)]
            subgroup_rows.append([title(case), name, improved(r, ADAPTIVE, SN, "MAE"), improved(r, ADAPTIVE, SN, "RMSE")])
    abl = []
    for model in [*CORE, EQUAL, STATIC, *[q for q in ABLATIONS if q != ADAPTIVE]]:
        record = [model]
        for case in SITE:
            sample = score.loc[score.case.eq(case)]
            record += [improved(sample, model, ADAPTIVE, metric) for metric in ("MAE", "RMSE")]
        abl.append(record)
    rolling_summary, interval_summary, gaps = [], [], []
    for site in SITE:
        for window in ["R1", "R2", "R3"]:
            sub = rolling.loc[rolling.case.eq(site) & rolling.window.eq(window)]
            rolling_summary.append([site, window, improved(sub, ADAPTIVE, SN, "MAE"), improved(sub, ADAPTIVE, SN, "RMSE"),
                                    improved(sub, ADAPTIVE, STATIC, "MAE")])
    for case in SITE + TRANSFER:
        rows = bootstrap.loc[bootstrap.case.eq(case) & bootstrap.model.eq(ADAPTIVE)]
        for base in (SN, BEST):
            wins = []
            for length in (168, 24):
                for metric in ("MAE", "RMSE"):
                    condition = rows.loc[rows.baseline.eq(base) & rows.metric.eq(metric) & rows.block_hours.eq(length)]
                    wins.append(f"{(condition.ci_high < 0).sum()}/4")
            interval_summary.append([title(case), base, *wins])
    for row in cross.loc[cross.model.isin([ADAPTIVE, ADAPTED])].itertuples(index=False):
        gaps.append([title(row.case), row.horizon_hours, row.evaluation_mode, f"{row.MAE:.5f}", f"{row.RMSE:.5f}",
                     f"{row.MAE_gap:+.5f}", f"{row.RMSE_gap:+.5f}"])
    ss = sensitivity.loc[sensitivity.partition.eq("test")].copy()
    ss["dimension"] = ss.model.str.split("=").str[0].str.removeprefix("Sensitivity ")
    ranges = ss.groupby(["case","horizon_hours","dimension"]).MAE.agg(lambda g: g.max() - g.min()).unstack()
    drift = shift.loc[shift.window.eq("official") & shift.partition.eq("test_refit")]
    by_site = drift.groupby("case").standardized_mean_change_from_oof.agg(lambda series: series.abs().max())
    weekly = weeks.loc[weeks.window.eq("official") & weeks.model.eq(ADAPTIVE)]
    turns = []
    for (site, h), wk in weekly.groupby(["case","horizon_hours"], sort=False):
        total = wk.loss_difference_sum.sum()
        top = wk.loss_difference_sum.min()
        turns.append([title(site), h, f"{total / wk.n.sum():+.5f}",
                      int(wk.loss_difference_sum.lt(0).sum()), len(wk), "yes" if total < 0 <= total - top else "no"])
    complement = []
    for (case, h), sample in pred.groupby(["case", "horizon_hours"], sort=False):
        if case not in SITE:
            continue
        errors = sample[["model:" + name for name in CORE]].sub(sample.actual, axis=0).abs()
        minimum = errors.min(axis=1)
        single = errors.mean().min()
        gate = (sample[f"model:{ADAPTIVE}"] - sample.actual).abs().mean()
        unique = errors.eq(minimum, axis=0)
        strict = unique[unique.sum(axis=1).eq(1)].sum(axis=0) / len(sample)
        complement.append([case, h, f"{single:.4f}", f"{gate:.4f}", f"{minimum.mean():.4f}",
                           *[f"{v:.1%}" for v in strict]])
    median_wins = improved(score, "Hurdle median", ADAPTIVE, "MAE")
    cap = trials.loc[trials.optimizer_status.eq("limit_reached")]
    cap_note = (f"The iteration cap affects {len(cap)} candidates, of which {cap.selected.sum()} are selected by the validation MAE."
                "These candidates are all in a rolling window, and the log records the selection parameters and error comparison after the upper limit is extended.") if len(cap) else "All gating candidates end up within the iteration limit."
    return f"""#Experiment 08 Adaptive Hybrid Charging Demand Forecast

## Research questions and settings

Experiment 07 shows that the MAE of Seasonal Naive is strong, the zero value ratios of the two sites differ significantly, and the rankings of Hurdle and Seasonal Correction vary with site, horizon, and demand group. This experiment examines whether sample-level gating can exploit this complementarity. The experts are Seasonal Naive y(t+h−24), the final clipped version of the expected Hurdle pμ, the final clipped version of the seasonal value plus the signed residual. The raw values from both experts are retained; the median Hurdle serves as an independent diagnosis. The existing 34 features, completion hour release rules, 1/3/6/24h direct prediction and boundary exclusion rules are all used.

The hybrid prediction is Σᵢwᵢŷᵢ, w≥0 and Σw=1. Equal weight is a fixed control. The static weights minimize the OOF MAE on a 0.05-interval simplex grid plus an equal-weighted shrinkage penalty λ||w−1/3||², and then select λ according to the official validation MAE. Rule gating divides high and low groups according to Hurdle's predicted probability, weights are only fitted from corresponding OOF rows, and thresholds are selected by validation MAE. Learning gating uses linear logits or 6-unit tanh layers, softmax output; inputs are expert values, occurrence probabilities, and existing historical/calendar features. Smooth the absolute error by sqrt(e²+0.01²) and add L2, the complexity and penalty are chosen according to the exact validation MAE. Linear gates start from scratch, nonlinear gates use a fixed seed. The best single expert is also selected based on the validation MAE.

## Chronological order and adaptation

The main OOF starts after the 45% warm start of the training period and is divided into 4 prediction blocks. Before the first block, the 504h prefix validation window is divided and the OOF expert configuration is selected. The relevant labels are released before the first block. Each block expands the fit with released earlier training labels, removing h−1 unreleased labels. Gating only fits OOF predictions and labels. Formal verification experts use training lines to fit, and finally experts use compliance training and validation labels to fit from scratch, and the gates are frozen. Also use 3/5 OOF blocks and seed {project.cfg['gating_seeds']} to check sensitivity, fixing the main gate architecture and hyperparameters.

Caltech uses the complete history, and JPL and bidirectional migrations use the common history; transfer losses are compared with the Caltech or JPL site of the same calendar. Cross-site only uses the source site fitting and parameter selection, and the target site’s completed historical structure input. The single-column target pretest calibration fits three regularized logit offsets with only the released validation labels of the target station. The expert who generates this calibration input only fits the initial training of the source station, and the configuration is determined after the source station verification is completed, so this step is a retrospective calibration before the test is released. Targeted test participation post hoc scoring.

## Fixed window results

Values are MAE/RMSE and the winner is chosen from new methods, experts and controls relevant to this table. Each setting has 3,383 common target hours. The CSV also lists R², average prediction deviation, zero/positive value grouping, validation score, and relative improvement percentage; a positive value for relative improvement represents a decrease in error.

{table(['Setting','Horizon (h)','season','Best validation expert','Optimized static','Rule gate','Full adaptive gate','Minimum MAE','Minimum RMSE'], main)}

The MAE advantage for complete doors over fixed windows Caltech is concentrated at 1h, with the smallest MAE reduction among the three original specialists at all four horizons at the same station at JPL. Both the static optimization and regular gates of JPL have lower RMSE than the full gate at four horizons. Outside of fixed windows, the relative results of full gates and static weights can vary with the window, see below.

**Independent median comparison.** The main gate is mixed between the three experts scheduled for this experiment. The median Hurdle trained alone achieves a lower MAE than the full gate over {median_wins} fixed window settings – spans. Constant-zero controls at Caltech peers were lower, and there was a bias in empirical median coverage for the Caltech p>0.5 group. Therefore MAE, RMSE, group coverage and positive demand error are checked simultaneously. See Experiment 07 supplementary report for details.

{median_diagnostics(pred)}

## Gating behavior and ablation

The table below compares the weights for the two groups of overall, true zero/positive demand (ex post only), and predicted probability. The neighbor change is the weight vector L1 distance divided by 2. The last column is the maximum proportion of hours in which an expert received at least 95% weight. The full grouped quantiles of the mean as a function of specific hours, days, and spans are in the weight summary table.

{table(['Setting','Horizon (h)','Highest-weight expert','mean','Seasonal zero','Seasonal positive-count error','Hurdle low p','Hurdle high p','adjacent changes','≥95% proportion'], wt)}

{table(['Setting','Observed group','Horizons with lower adaptive MAE','Horizons with lower adaptive RMSE'], subgroup_rows)}

Ablation uses each variant's own validation MAE options. When an expert is removed, the associated predictions and Hurdle probabilities are also removed from the gate input. After removing explicit history or calendar features, experts are still generated from the original 34 features, so these ablations target gated inputs.

{table(['Variants','Caltech: lower MAE than full gate','Caltech RMSE','JPL MAE','JPL RMSE'], abl)}

In the Caltech full history setting, gates that remove the explicit calendar have lower MAE and RMSE in all four horizons; the corresponding improvement in JPL is only seen in some spans. Removing Hurdle increases the MAE and RMSE of the four horizons of JPL. This result supports the role of expert complementarity and gating characteristics as a function of site.

The complementarity of each expert can be observed by the theoretical reference of line-by-line selection after the fact. This reference uses real values that have been revealed and cannot be used for deployment or parameter selection. The last three columns count the proportion of hours the expert achieved the smallest absolute error among his peers alone, and ties are not included.

{table(['site','Horizon (h)','Post hoc best single expert MAE','Full gate MAE','Row-by-row expert minimum MAE','Seasonal Naive sole wins','Hurdle sole wins','Residual sole wins'], complement)}

## Robustness and error concentration

{table(['site','rolling window','Full gate beats Seasonal Naive: MAE','Full gate beats Seasonal Naive: RMSE','Full gate beats static: MAE'], rolling_summary)}

The following table counts the number of spans in which the 95% interval is completely below zero. Each group of {project.cfg['bootstrap']['replicates']} paired moving blocks is resampled, the main block length is 168h, and 24h is used for sensitivity analysis. The interval describes the difference under the time dependence of the current fixed window, without inter-period guarantee and multiple comparison correction.

{table(['Setting','benchmark','168h MAE','168h RMSE','24h MAE','24h RMSE'], interval_summary)}

Each setting of the fixed window – the maximum range of the span test MAE between seeds is **{ranges['seed'].max():.6f}**, and the maximum range of 3/4/5 OOF blocks is**{ranges['oof_blocks'].max():.6f}**. The maximum absolute normalized mean difference (using OOF standard deviation) from OOF to the final test input is {', '.join(f'{title(site)} {v:.2f}' for site, v in by_site.items())}. This diagnostic combines period/site load changes, OOF fit sample size changes, and selected expert configuration changes and cannot be attributed to a single factor.

{cap_note}

The prediction gain is divided by adjacent 168h, and the last column indicates whether the full-window MAE advantage disappears after removing the week with the largest improvement. The last block of the test that is less than a full week is measured in actual hours.

{table(['Setting','Horizon (h)','Full-window ΔMAE','Weeks with lower error','Number of weeks','Reversal after removing best week'], turns)}

## Cross-site difference

A positive difference indicates that the error is higher than the matching target station same-site gating. Same origin pairings share frozen expert AND gates, and the calibration branch only adds offset to the validation window estimate.

{table(['direction','Horizon (h)','model','MAE','RMSE','ΔMAE','ΔRMSE'], gaps)}

## Applicable boundaries and follow-up research

The contribution of this study is to compare the original three prediction strategies with strict time OOF, traceable tag release, cross-site transfer and pairing error, and identify the conditions under which simple rules, static weights and instance gating produce quantifiable differences. Stratified expert and gate selection for the same official validation window may be optimistic in the verification ranking, and the explanation is based on the test results of the frozen model. All times follow the source clock, time zone and operational coverage are unknown. A value of zero means that no session was recorded, and the forecast assumes that the completion hour count is available in a timely manner. Median diagnostics can only assign positive count supports seen by training. The training periods of different rolling windows overlapped, and the evidence was still limited to two stations and the observation period.

Experiment 09 can evaluate quantile regression and quantile gradient boosting, use pinball loss to evaluate quantiles, and use separate time calibration windows to test conformal coverage and interval width. It is recommended to report separately by horizon, site and zero/positive values, and to examine coverage separately under cross-site drift. The calibrated uncertainty can be used as a subsequent gating variable.

The reproduction environment is {', '.join(f'{key} {v}' for key, v in versions.items())}. The official verification entrance is `experiments/08_adaptive_hybrid/verify_experiment.py`. The complete clean rerun is `evaluate_models.py --verify`, the special test tag for scoring will be disturbed, and the completed historical observations will still be available at the time of release.
"""


def artifacts(out, supplement, project, versions, *, inputs=None, draw=True):
    source = out if inputs is None else inputs
    def metric(name, base=source):
        return read(base / METRICS / (name + ".csv"))
    def tab(name, **options):
        return read(source / TABLE / (name + ".csv"), **options)
    official = metric("adaptive_hybrid_comparison")
    tests = official.loc[official.partition.eq("test")]
    scores = metric("rolling_window_comparison")
    rolling07 = metric("rolling_experiment07_comparison", supplement)
    boot, groups = metric("bootstrap_confidence_intervals"), metric("zero_positive_performance")
    cross, weights = metric("cross_site_adaptive_comparison"), metric("expert_weight_summary")
    predictions = tab("adaptive_hybrid_predictions", parse_dates=["target_hour"])
    pred = predictions.loc[predictions.window.eq("official") & predictions.partition.eq("test")]
    weights = weights.loc[weights.window.eq("official")]
    products = []
    if draw:
        w = tab("gating_weight_predictions", parse_dates=["target_hour"])
        products = figures(out, pred, tests, w.loc[w.window.eq("official")], weights, scores, boot, cross, groups)
    reports = {
        "reports/07_robustness_supplement.md": supplement_text(project, rolling07,
            read(supplement / TABLE / "rolling_experiment07_predictions.csv"), pred, boot, metric("median_hurdle_comparison"), groups),
        "reports/08_adaptive_hybrid.md": main_text(tests, pred, scores, weights, groups, boot, cross, metric("gating_sensitivity"),
                                                 tab("expert_distribution_shift"), tab("weekly_error_contributions"),
                                                 tab("adaptive_hybrid_hyperparameters"), project, versions),
    }
    for name, text in reports.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return products + list(map(out.__class__, reports.keys()))


if __name__ == "__main__":
    from argparse import ArgumentParser
    import platform
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import scipy
    import sklearn
    import yaml

    from audit_previous_results import ROOT, Project

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-reports", action="store_true", help="Refresh only the two Experiment 08 reports from saved tables")
    args = parser.parse_args()
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                "PyYAML": yaml.__version__}
    with TemporaryDirectory(prefix=".exp08-report-", dir=ROOT) as tmp:
        out = Path(tmp)
        for rel in artifacts(out, ROOT, Project(), versions, inputs=ROOT, draw=False):
            if args.refresh_reports:
                (out / rel).replace(ROOT / rel)
            else:
                assert (out / rel).read_text("utf-8") == (ROOT / rel).read_text("utf-8"), rel
    print("Experiment 08 reports refreshed from saved tables." if args.refresh_reports
          else "Both Experiment 08 reports reproduce from saved tables.")
