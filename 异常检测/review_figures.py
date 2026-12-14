"""Export reproducible review samples and figures from the anomaly scores."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def select_cases(scores, site, signal, tcn, mask, local_method, seed):
    by_method = {method: rows.set_index("record_id") for method, rows in scores.groupby("method")}
    deep = by_method[tcn]
    current = by_method[signal].reindex(deep.index)
    coverage = by_method[mask].reindex(deep.index)
    local = by_method[local_method].reindex(deep.index)
    categories = [
        ("Both signal models", deep.alert & current.alert, deep),
        ("Masked TCN only", deep.alert & ~current.alert, deep),
        ("Current statistics only", current.alert & ~deep.alert, by_method[signal]),
        ("Missingness only", coverage.alert & ~deep.alert & ~current.alert, by_method[mask]),
        ("Local waveform only", local.alert & ~deep.alert & ~current.alert & ~coverage.alert,
         by_method[local_method]),
        ("Random non-alerts", ~deep.alert & ~current.alert & ~coverage.alert & ~local.alert, deep),
    ]
    used_groups = set()
    chosen = []
    for category, condition, ranking in categories:
        candidates = ranking.loc[condition]
        if category == "Random non-alerts":
            candidates = candidates.sample(frac=1, random_state=seed)
        groups = candidates.duplicate_group_id.fillna(candidates.index.to_series())
        available = candidates.assign(sampling_group=groups)
        picked = available.loc[~available.sampling_group.isin(used_groups)]
        picked = picked.drop_duplicates("sampling_group").head(3)
        used_groups.update(picked.sampling_group)
        for key, row in picked.iterrows():
            chosen.append(dict(
                site=site, category=category, record_id=key, duplicate_group_id=row.duplicate_group_id,
                missing_fraction=row.missing_fraction, interpolated_fraction=row.interpolated_fraction,
                tcn_rank=int(deep.at[key, "rank"]), statistics_rank=int(current.at[key, "rank"]),
                missingness_rank=int(coverage.at[key, "rank"]),
                local_rank=int(local.at[key, "rank"]),
                tcn_alert=bool(deep.at[key, "alert"]), statistics_alert=bool(current.at[key, "alert"]),
                missingness_alert=bool(coverage.at[key, "alert"]),
                local_alert=bool(local.at[key, "alert"]),
                local_event_start_second=row.local_event_start_second,
                local_event_duration_second=row.local_event_duration_second,
            ))
    return pd.DataFrame(chosen)


def render_cases(cases, record_ids, arrays, output):
    categories = cases.category.unique()
    site = cases.site.iloc[0]
    x, obs, interp = arrays
    positions = pd.Index(record_ids)
    grid = np.arange(120) / 12
    fig, axes = plt.subplots(len(categories), 3, figsize=(12, 2.1 * len(categories) + 0.85),
                             sharex=True, squeeze=False, layout="constrained")
    for row, category in enumerate(categories):
        group = cases.loc[cases.category.eq(category)].reset_index(drop=True)
        for column, ax in enumerate(axes[row]):
            if column >= len(group):
                ax.axis("off")
                continue
            case = group.iloc[column]
            index = positions.get_loc(case.record_id)
            direct = obs[index]
            inferred = interp[index]
            ax.step(grid, np.where(direct, x[index], np.nan), where="mid", color="#174b73", lw=1.3)
            ax.scatter(grid[direct], x[index, direct], s=3, color="#174b73", zorder=3)
            ax.scatter(grid[inferred], x[index, inferred], marker="x", s=10, color="#646c78", zorder=4)
            if category == "Local waveform only":
                start = case.local_event_start_second
                end = start + case.local_event_duration_second
                ax.axvspan(start / 60, end / 60, color="#8060aa", alpha=0.23, lw=0)
            for start in np.flatnonzero(~direct & np.r_[True, direct[:-1]]):
                end = start
                while end < len(grid) and not direct[end]:
                    end += 1
                ax.axvspan(max(0, (start - 0.5) / 12), (end - 0.5) / 12,
                           color="#d4863b", alpha=0.20, lw=0)
            ax.set_title(f"{category} · {case.record_id[-8:]}\n"
                         f"{case.missing_fraction:.1%} without direct observations", fontsize=9)
            ax.set(xlim=(0, 10), ylim=(min(-0.5, x[index, direct].min() - 0.5), None))
            ax.grid(axis="y", alpha=0.17)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if column == 0:
                ax.set_ylabel("Current (A)", fontsize=9)
    fig.suptitle(f"{site} | First 10 minutes of selected test records\n"
                 "Blue = direct current · orange = no direct reading · gray × = interpolated\n"
                 "Purple = local excursion selected by the waveform score",
                 fontsize=13)
    fig.supxlabel("Minutes from first telemetry", size=10)
    fig.savefig(output / f"review_{site.lower()}.png", dpi=170)
    plt.close(fig)


def render_summary(real, synthetic, output):
    colors = {"Current statistics": "#216b91", "Missingness only": "#98a2ad",
              "Masked TCN": "#b74820", "Forecast TCN": "#4a7446", "Local waveform": "#7951a0"}
    order = list(colors)
    kinds = ["Interruption", "Upward pulse", "Oscillation"]
    sites = ["Caltech", "JPL"]
    for cohort, caption in [
        ("strict_prefix", "Strict 10-minute prefixes"),
        ("matched_h10", "Matched prefixes with usable subsequent telemetry"),
    ]:
        data = synthetic.loc[synthetic.cohort.eq(cohort)]
        methods = [method for method in order if method in set(data.method)]
        positions = np.arange(len(kinds))
        width = 0.78 / len(methods)
        upper = min(1.035, max(0.10, np.ceil(data.synthetic_alert_rate.max() * 10) / 10 + 0.02))
        fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.9), sharey=True, layout="constrained")
        for row, site in enumerate(sites):
            for column, severity in enumerate(("mild", "strong")):
                ax = axes[row, column]
                subset = data.loc[data.site.eq(site) & data.severity.eq(severity)]
                for index, method in enumerate(methods):
                    rates = subset.loc[subset.method.eq(method)].set_index("perturbation")
                    ax.bar(positions + (index - (len(methods) - 1) / 2) * width,
                           rates.loc[kinds, "synthetic_alert_rate"], width=width * 0.91,
                           label=method, color=colors[method])
                n = int(subset.paired_n.iloc[0])
                ax.set(title=f"{site} · {severity} · {n:,} pairs per type",
                       xticks=positions, xticklabels=kinds, ylim=(0, upper))
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
                ax.set_axisbelow(True)
                ax.grid(axis="y", alpha=0.23)
                ax.spines[["top", "right"]].set_visible(False)
                if column == 0:
                    ax.set_ylabel("Injected records flagged")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(methods), frameon=False)
        fig.suptitle(f"Synthetic current perturbations | {caption}\n"
                     "Thresholds set at a 1% validation alert budget per site and model",
                     fontsize=13)
        fig.savefig(output / f"synthetic_{cohort}.png", dpi=170)
        plt.close(fig)

    strict = real.loc[real.cohort.eq("strict_prefix")]
    methods = [method for method in order if method in set(strict.method)]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    width = 0.78 / len(methods)
    for index, method in enumerate(methods):
        rows = strict.loc[strict.method.eq(method)].set_index("site").loc[sites]
        bars = ax.bar(np.arange(len(sites)) + (index - (len(methods) - 1) / 2) * width,
                      rows.test_alert_rate,
                      width * 0.9, color=colors[method], label=method)
        ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in rows.test_alert_rate], padding=3)
    ax.axhline(0.01, ls="--", color="#4b535a", lw=1, label="Validation alert budget")
    ax.set(xticks=np.arange(len(sites)), xticklabels=sites, ylabel="Test records flagged",
           ylim=(0, max(0.055, strict.test_alert_rate.max() * 1.2)))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2)
    fig.suptitle("Alert rates on recorded test prefixes")
    fig.savefig(output / "real_alert_rates.png", dpi=170)
    plt.close(fig)
