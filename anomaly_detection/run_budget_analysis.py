"""Measure the alert tradeoff for the existing local waveform score."""

import numpy as np
import pandas as pd

from run_experiment import LOCAL, OUTPUT, View, local_waveform, prefix_arrays
from review_figures import PercentFormatter, plt

BUDGETS = (0.01, 0.02, 0.05, 0.10)
SITES = ("Caltech", "JPL")
COHORT = "strict_prefix"


def local_results(path):
    table = pd.read_csv(path)
    return table.loc[table.cohort.eq(COHORT) & table.method.eq(LOCAL)]


def summarize(site, natural, paired):
    view = View(site, "validation")
    validation, _, _ = local_waveform(*prefix_arrays(view)[:2])
    ordered = np.sort(validation[:, 0])
    natural = natural.loc[natural.site.eq(site)]
    paired = paired.loc[paired.site.eq(site)]
    rows = []
    for budget in BUDGETS:
        count = int(len(ordered) * budget)
        threshold = ordered[len(ordered) - count - 1]
        clean_alerts = int(natural.score.gt(threshold).sum())
        for (kind, severity), group in paired.groupby(["perturbation", "severity"]):
            original = group.original_score.gt(threshold)
            perturbed = group.synthetic_score.gt(threshold)
            new_alerts = ~original & perturbed
            rows.append(dict(
                site=site, budget=budget, threshold=threshold, validation_n=len(ordered),
                validation_alerts=int((ordered > threshold).sum()),
                real_test_n=len(natural), real_test_alerts=clean_alerts,
                real_test_alert_rate=clean_alerts / len(natural), perturbation=kind,
                severity=severity, synthetic_n=len(group), synthetic_alerts=int(perturbed.sum()),
                synthetic_alert_rate=float(perturbed.mean()),
                original_alerts=int(original.sum()), newly_flagged=int(new_alerts.sum()),
            ))
    return rows


def verify_reference(results, tables):
    keys = ["site", "perturbation", "severity"]
    reference = local_results(tables / "synthetic_summary.csv").set_index(keys).sort_index()
    baseline = results.loc[results.budget.eq(BUDGETS[0])].set_index(keys).sort_index()
    pd.testing.assert_index_equal(baseline.index, reference.index)
    np.testing.assert_array_equal(baseline.synthetic_alert_rate, reference.synthetic_alert_rate)
    real_ref = local_results(tables / "real_alert_summary.csv").set_index("site").sort_index()
    per_site = baseline.reset_index().drop_duplicates("site").set_index("site").sort_index()
    np.testing.assert_array_equal(per_site.real_test_alerts, real_ref.test_alerts)
    np.testing.assert_allclose(per_site.threshold, real_ref.threshold, rtol=0, atol=1e-12)


def render(results, path):
    interruption = results.loc[results.perturbation.eq("Interruption")]
    fig, (recall_ax, burden_ax) = plt.subplots(1, 2, figsize=(9.6, 4.5), layout="constrained")
    colors = {"Caltech": "#1d688f", "JPL": "#9a4827"}
    for site in SITES:
        subset = interruption.loc[interruption.site.eq(site)]
        for severity, style, marker in (("strong", "-", "o"), ("mild", "--", "s")):
            current = subset.loc[subset.severity.eq(severity)].sort_values("budget")
            recall_ax.plot(current.budget, current.synthetic_alert_rate, ls=style, marker=marker,
                           label=f"{site} · {severity}", color=colors[site])
        unique_budget = subset.drop_duplicates("budget").sort_values("budget")
        burden_ax.plot(unique_budget.budget, unique_budget.real_test_alert_rate, marker="o",
                       label=site, color=colors[site])
    recall_ax.set(title="Simulated interruptions", ylabel="Injected records flagged", ylim=(0, 1.02))
    burden_ax.set(title="Recorded test prefixes", ylabel="Records flagged for review", ylim=(0, None))
    for ax in (recall_ax, burden_ax):
        ax.set(xticks=BUDGETS, xlabel="Validation alert budget")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
    fig.suptitle("Local waveform score | Detection and review workload")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    tables = OUTPUT / "tables"
    natural = local_results(tables / "real_scores.csv")
    paired = local_results(tables / "synthetic_pairs.csv")
    results = pd.DataFrame([row for site in SITES for row in summarize(site, natural, paired)])
    verify_reference(results, tables)
    results.to_csv(tables / "alert_budget_tradeoff.csv", index=False)
    render(results, OUTPUT / "figures" / "alert_budget_tradeoff.png")
    print(results.loc[results.perturbation.eq("Interruption") & results.severity.eq("strong"), [
        "site", "budget", "synthetic_alert_rate", "real_test_alerts", "real_test_alert_rate",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
