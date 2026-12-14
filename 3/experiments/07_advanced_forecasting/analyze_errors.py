"""Analyze saved forecasts, diagnostics, and matched transfer gaps."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.advanced_forecasting.evaluation import demand_metrics, occurrence_metrics


FIGURE_NAMES = (
    "mae_across_horizons.png", "rmse_across_horizons.png", "zero_vs_positive.png",
    "hurdle_classification.png", "hurdle_calibration.png", "seasonal_vs_residual_correction.png",
    "residual_distribution.png", "prediction_bias.png", "same_vs_cross_site.png", "actual_vs_predicted.png",
)
KEY = ["case", "horizon_hours", "partition", "target_hour"]
HORIZONS = [1, 3, 6, 24]
STYLE = {
    "Seasonal Naive": ("Seasonal Naive", "#255F7D"),
    "Ridge Regression": ("Ridge", "#9D562F"),
    "Random Forest": ("Random Forest", "#2D785A"),
    "Gradient Boosting": ("Gradient Boosting", "#69539C"),
    "Hurdle": ("Hurdle", "#B7425E"),
    "Seasonal Residual": ("Seasonal Residual", "#7B7224"),
}
FOCUS = ["Caltech full", "JPL matched", "Caltech->JPL", "JPL->Caltech"]
SCOPE = {**dict(zip(FOCUS, ["Caltech · full", "JPL · matched", "Caltech → JPL", "JPL → Caltech"])),
         "Caltech matched": "Caltech · matched"}


def label(model, variant="raw"):
    name = STYLE[model][0]
    return name + ("Truncate" if variant == "nonnegative" else "")


def analyze(saved, hurdle, residual, config, archive, archived_refs):
    metric_rows, groups, classification, magnitudes, corrections, calibration = [], [], [], [], [], []
    for (case, h), new in saved.groupby(["case", "horizon_hours"], sort=False):
        ref = archived_refs(*archive, case, h)
        exemplar = new.iloc[0]
        meta = {k: exemplar[k] for k in ["phase", "case", "source_site", "target_site", "horizon_hours"]}
        exemplar_rows = new.loc[new.model.eq("Hurdle")]
        expected = exemplar_rows.set_index(["partition", "target_hour"]).actual
        for (model, variant), old in ref.groupby(["model", "variant"], sort=False):
            pd.testing.assert_series_equal(old.set_index(["partition", "target_hour"]).actual, expected)
        old_rows = ref[["partition", "target_hour", "actual", "model", "variant", "prediction", "reference_file"]]
        methods = [old_rows]
        for v in ("raw", "nonnegative"):
            methods.append(new[["partition", "target_hour", "actual", "model", f"prediction_{v}"]]
                           .rename(columns={f"prediction_{v}": "prediction"}).assign(variant=v, reference_file="Experiment 07"))
        all_models = pd.concat(methods, ignore_index=True)
        for (name, v), block in all_models.groupby(["model", "variant"], sort=False):
            tag = {**meta, "model": name, "variant": v}
            record = {}
            for part, rows in block.groupby("partition"):
                record.update({f"{part}_{metric}": value for metric, value in
                               demand_metrics(rows.actual, rows.prediction).items()})
                record[f"n_{part}"] = len(rows)
                if part == "test":
                    for group, mask in [("zero", rows.actual.eq(0)), ("positive", rows.actual.gt(0))]:
                        result = demand_metrics(rows.loc[mask, "actual"], rows.loc[mask, "prediction"])
                        groups.append({**tag, "group": group, "n": int(mask.sum()), "percentage": 100 * mask.mean(),
                                       **result})
                        record.update({f"{group}_{k}": v for k, v in result.items() if k in {"MAE", "RMSE"}})
            metric_rows.append({**tag,**record, "prediction_reference": block.reference_file.iat[0]})
        components = exemplar_rows.merge(hurdle.loc[hurdle.case.eq(case) & hurdle.horizon_hours.eq(h)],
                                         on=KEY, validate="one_to_one")
        for partition, rows in components.groupby("partition"):
            z = rows.actual.gt(0)
            kind = {**meta, "partition": partition}
            classification.append({**kind,**occurrence_metrics(rows.actual, rows.probability, config["probability_threshold"])})
            magnitudes.append({**kind, "n_positive": int(z.sum()),
                               **demand_metrics(rows.loc[z, "actual"], rows.loc[z, "conditional_magnitude_raw"]),
                               **{f"final_{k}": v for k, v in demand_metrics(rows.loc[z, "actual"],
                                  rows.loc[z, "prediction_nonnegative"]).items()}})
            if partition == "test":
                bins = config["calibration_bins"]
                labels = np.minimum((rows.probability * bins).astype(int), bins - 1)
                for i, part in rows.assign(bin=labels).groupby("bin"):
                    calibration.append({**meta, "bin": i, "n": len(part),
                                        "mean_probability": part.probability.mean(), "observed_positive_rate": part.actual.gt(0).mean()})
        rrows = new.loc[new.model.eq("Seasonal Residual") & new.partition.eq("test")].merge(
            residual.loc[residual.case.eq(case) & residual.horizon_hours.eq(h) & residual.partition.eq("test")],
            on=KEY, validate="one_to_one")
        base = demand_metrics(rrows.actual, rrows.seasonal_naive)
        for v in ("raw", "nonnegative"):
            values = rrows[f"prediction_{v}"]
            score = demand_metrics(rrows.actual, values)
            corrections.append({**meta, "variant": v,**{f"seasonal_{k}": base[k] for k in ["MAE","RMSE","bias"]},
                                **{f"residual_{k}": score[k] for k in ["MAE","RMSE","bias"]},
                                "MAE_improvement": base["MAE"] - score["MAE"],
                                "RMSE_improvement": base["RMSE"] - score["RMSE"],
                                "absolute_bias_improvement": abs(base["bias"]) - abs(score["bias"]),
                                "mean_correction_raw": rrows.predicted_residual.mean(),
                                "correction_sd_raw": rrows.predicted_residual.std(),
                                "fraction_absolute_error_worse": (abs(values - rrows.actual) >
                                                                  abs(rrows.seasonal_naive - rrows.actual)).mean()})
    metrics = pd.DataFrame(metric_rows)
    gap_keys = ["target_site", "horizon_hours", "model", "variant"]
    cross = metrics.loc[metrics.case.str.contains("->", regex=False)]
    same = metrics.loc[metrics.case.isin(["Caltech matched", "JPL matched"])]
    delta = cross[["case", "source_site", *gap_keys, "test_MAE", "test_RMSE"]].merge(
        same[[*gap_keys, "test_MAE", "test_RMSE"]].rename(columns={"test_MAE": "matched_MAE", "test_RMSE": "matched_RMSE"}),
        on=gap_keys, validate="one_to_one").rename(columns={"test_MAE":"transfer_MAE", "test_RMSE":"transfer_RMSE"})
    for name in ("MAE","RMSE"):
        delta[f"{name}_gap"] = delta[f"transfer_{name}"] - delta[f"matched_{name}"]
        delta[f"relative_{name}_gap_percent"] = 100 * delta[f"{name}_gap"] / delta[f"matched_{name}"].replace(0,np.nan)
    return metrics, pd.DataFrame(classification), pd.DataFrame(magnitudes), pd.DataFrame(corrections), pd.DataFrame(groups), delta, pd.DataFrame(calibration)


def figures(folder, metrics, subgroup, classification, calibration, improvements, saved, residual):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "grid.alpha": .22, "figure.titlesize": 15})
    x = np.arange(4)
    axis_labels = ["1h", "3h", "6h", "24h"]
    chosen = metrics.loc[(metrics.variant.eq("raw") & ~metrics.model.isin(["Hurdle", "Seasonal Residual"])) |
                         (metrics.variant.eq("nonnegative") & metrics.model.isin(["Hurdle", "Seasonal Residual"]))]
    group = subgroup.merge(chosen[["case","horizon_hours","model","variant"]],
                          on=["case","horizon_hours","model","variant"],validate="many_to_one")
    methods = ["Hurdle", "Seasonal Residual"]

    def save(fig, index):
        fig.savefig(folder / FIGURE_NAMES[index], dpi=175, facecolor="white")
        plt.close(fig)

    def curves(ax, data, field, models=STYLE):
        for model in models:
            display, color = STYLE[model]
            values = data.loc[data.model.eq(model)].set_index("horizon_hours").loc[HORIZONS, field]
            ax.plot(x, values, "o-", lw=1.65, ms=4, label=display, color=color)
        ax.set(xticks=x, xticklabels=axis_labels, xlabel="Forecast horizon")
        ax.grid(axis="y")

    def legend(fig, ax, columns=6):
        entries, names = ax.get_legend_handles_labels()
        fig.legend(entries, names, loc="outside lower center", ncols=columns, frameon=False, fontsize=8)

    for index, measure in enumerate(["MAE","RMSE"]):
        fig, panels = plt.subplots(2,2,figsize=(11.2,7.1), layout="constrained")
        fig.suptitle(f"Hourly test {measure} by horizon · Advanced methods clipped")
        for ax, case in zip(panels.flat, FOCUS):
            curves(ax, chosen.loc[chosen.case.eq(case)], "test_" + measure)
            ax.set(title=SCOPE[case], ylabel=f"{measure} (recorded starts/hour)")
        legend(fig, panels[0,0])
        save(fig,index)
    fig, panels = plt.subplots(2,2,figsize=(11.5,7.2),layout="constrained")
    fig.suptitle("Absolute error on zero and positive target hours")
    for row, case in enumerate(["Caltech full","JPL matched"]):
        for col, subset in enumerate(["zero","positive"]):
            ax=panels[row,col]
            curves(ax,group.loc[group.case.eq(case)&group.group.eq(subset)],"MAE",["Seasonal Naive",*methods])
            ax.set(title=f"{SCOPE[case]} · {subset}", ylabel="MAE (starts/hour)")
    legend(fig,panels[0,0],3)
    save(fig,2)
    colors = dict(zip(FOCUS, ["#24657D","#98782D","#8C3D70","#39815F"]))
    fig, panels=plt.subplots(2,3,figsize=(13,7.1),layout="constrained")
    fig.suptitle("Hurdle occurrence scores · Test")
    for ax, metric in zip(panels.flat, ["precision","recall","F1","ROC_AUC","PR_AUC","Brier"]):
        for case in FOCUS:
            v = classification.loc[classification.case.eq(case)&classification.partition.eq("test")].set_index("horizon_hours")
            ax.plot(x,v.loc[HORIZONS,metric],"o-",lw=1.5,ms=4,color=colors[case],label=SCOPE[case])
        ax.set(title=metric.replace("_"," "), xticks=x, xticklabels=axis_labels, xlabel="Forecast horizon", ylim=(0,1.02))
        ax.grid(axis="y")
    legend(fig,panels[0,0],4)
    save(fig,3)
    fig, panels=plt.subplots(1,2,figsize=(10.7,4.9),layout="constrained",sharey=True)
    fig.suptitle("Hurdle reliability · Occupied equal-width probability bins")
    for ax,h in zip(panels,[1,24]):
        ax.plot([0,1],[0,1],":",color="#747B84")
        for case in FOCUS:
            block=calibration.loc[calibration.case.eq(case)&calibration.horizon_hours.eq(h)].sort_values("bin")
            ax.plot(block.mean_probability,block.observed_positive_rate,"o-",color=colors[case],label=SCOPE[case],ms=4)
        ax.set(title=f"{h}h",xlabel="Mean predicted probability",ylabel="Observed positive fraction",xlim=(0,1),ylim=(0,1))
        ax.grid()
    legend(fig,panels[0],4)
    save(fig,4)
    fig, panels=plt.subplots(1,2,figsize=(11.3,4.6),layout="constrained")
    fig.suptitle("Seasonal Naive minus clipped residual error · Positive favors correction")
    for ax,metric in zip(panels,["MAE","RMSE"]):
        for case in FOCUS:
            v=improvements.loc[improvements.case.eq(case)&improvements.variant.eq("nonnegative")].set_index("horizon_hours")
            ax.plot(x,v.loc[HORIZONS,f"{metric}_improvement"],"o-",color=colors[case],label=SCOPE[case])
        ax.axhline(0,color="#6C7280",ls=":")
        ax.set(xticks=x,xticklabels=axis_labels,xlabel="Forecast horizon",ylabel=f"Improvement in {metric} (starts/hour)")
        ax.grid(axis="y")
    legend(fig,panels[0],4)
    save(fig,5)
    test = saved.loc[saved.partition.eq("test")]
    residual_test = test.loc[test.model.eq("Seasonal Residual")].merge(residual,on=KEY,validate="one_to_one")
    fig,panels=plt.subplots(1,2,figsize=(11.7,4.5),layout="constrained")
    fig.suptitle("Distribution of hourly signed errors · Seasonal and residual-corrected")
    for ax,case in zip(panels,["Caltech full","JPL matched"]):
        for h,style in [(1,"-"),(24,"--")]:
            r=residual_test.loc[residual_test.case.eq(case)&residual_test.horizon_hours.eq(h)]
            for field,color,tag in [("seasonal_naive",STYLE["Seasonal Naive"][1],"Seasonal Naive"),
                                    ("prediction_nonnegative",STYLE["Seasonal Residual"][1],"Residual clipped")]:
                values=np.sort((r[field]-r.actual).to_numpy())
                ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",ls=style,color=color,label=f"{tag} {h}h")
        ax.set(title=SCOPE[case],xlabel="Prediction minus actual (starts/hour)",ylabel="Cumulative fraction")
        ax.grid()
    legend(fig,panels[0],4)
    save(fig,6)
    fig, panels=plt.subplots(2,2,figsize=(11.1,7),layout="constrained")
    fig.suptitle("Signed prediction bias · Advanced methods clipped")
    for ax,case in zip(panels.flat,FOCUS):
        curves(ax,chosen.loc[chosen.case.eq(case)],"test_bias",["Seasonal Naive",*methods])
        ax.axhline(0,color="#6C7280",ls=":")
        ax.set(title=SCOPE[case],ylabel="Mean prediction minus actual")
    legend(fig,panels[0,0],3)
    save(fig,7)
    fig, panels=plt.subplots(2,2,figsize=(11.6,7.2),layout="constrained")
    fig.suptitle("Matched same-site versus transfer · Clipped advanced forecasts")
    for row,site in enumerate(["Caltech","JPL"]):
        cross="JPL->Caltech" if site=="Caltech" else "Caltech->JPL"
        for col,metric in enumerate(["MAE","RMSE"]):
            ax=panels[row,col]
            for case,linestyle in [(site+" matched","--"), (cross,"-")]:
                for model in methods:
                    v=chosen.loc[chosen.case.eq(case)&chosen.model.eq(model)].set_index("horizon_hours")
                    ax.plot(x,v.loc[HORIZONS,f"test_{metric}"],"o",ls=linestyle,color=STYLE[model][1],
                            label=f"{model} · {'matched' if linestyle=='--' else 'transfer'}",lw=1.55,ms=4)
            ax.set(title=f"Target {site} · {metric}",xticks=x,xticklabels=axis_labels,
                   xlabel="Forecast horizon",ylabel=f"{metric} (starts/hour)")
            ax.grid(axis="y")
    legend(fig,panels[0,0],4)
    save(fig,8)
    fig, panels=plt.subplots(2,2,figsize=(12,7.1),layout="constrained",sharex=True)
    fig.suptitle("Actual versus forecast · Daily means of all hourly targets")
    for ax,case in zip(panels.flat,FOCUS):
        r=residual_test.loc[residual_test.case.eq(case)&residual_test.horizon_hours.eq(1)].set_index("target_hour")
        h=test.loc[test.case.eq(case)&test.horizon_hours.eq(1)&test.model.eq("Hurdle")].set_index("target_hour")
        for label,series,color in [("Actual",r.actual,"#262A30"),("Seasonal Naive",r.seasonal_naive,STYLE["Seasonal Naive"][1]),
                                   ("Hurdle clipped",h.prediction_nonnegative,STYLE["Hurdle"][1]),
                                   ("Residual clipped",r.prediction_nonnegative,STYLE["Seasonal Residual"][1])]:
            daily=series.resample("D").mean()
            ax.plot(daily.index,daily,lw=1.2,color=color,label=label)
        ax.set(title=f"{SCOPE[case]} · 1h",ylabel="Recorded starts/hour")
        ax.grid(axis="y")
    for ax in panels[-1]:
        ax.xaxis.set_major_locator(dates.MonthLocator())
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
        ax.set_xlabel("Target day (2020 source clock)")
    legend(fig,panels[0,0],4)
    save(fig,9)


def report(metrics, classification, positive, corrections, subgroup, gaps, fit, env):
    primary = metrics.loc[metrics.variant.eq("nonnegative") & metrics.model.isin(["Hurdle","Seasonal Residual"])]
    component = classification.loc[classification.partition.eq("test")].merge(
        positive.loc[positive.partition.eq("test")], on=["case","horizon_hours"], suffixes=("","_mag"),validate="one_to_one")
    scores, outcome, classification_rows, transfers, selections, interpretation = [], [], [], [], [], []
    for case, block in metrics.groupby("case",sort=False):
        for h, step in block.groupby("horizon_hours"):
            p = primary.loc[primary.case.eq(case)&primary.horizon_hours.eq(h)]
            naive = step.loc[step.model.eq("Seasonal Naive")].iloc[0]
            for row in step.itertuples():
                scores.append(f"| {SCOPE[case]} | {h} | {label(row.model,row.variant)} | "
                              f"{row.test_MAE:.6f} | {row.test_RMSE:.6f} | {row.test_R2:.6f} | {row.test_bias:+.6f} | "
                              f"{row.zero_MAE:.6f} | {row.positive_MAE:.6f} | {row.zero_RMSE:.6f} | {row.positive_RMSE:.6f} |")
            winner1, winner2 = step.loc[step.test_MAE.idxmin()], step.loc[step.test_RMSE.idxmin()]
            a,b = p.iloc[0], p.iloc[1]
            outcome.append(f"| {SCOPE[case]} | {h} | {naive.test_MAE:.4f} / {naive.test_RMSE:.4f} | "
                           f"{a.test_MAE:.4f} / {a.test_RMSE:.4f} | {b.test_MAE:.4f} / {b.test_RMSE:.4f} | "
                           f"{label(winner1.model,winner1.variant)} ({winner1.test_MAE:.4f}) | "
                           f"{label(winner2.model,winner2.variant)} ({winner2.test_RMSE:.4f}) |")
        common_keys = ["case","horizon_hours"]
        sn = block.loc[block.model.eq("Seasonal Naive"), common_keys+["test_MAE","test_RMSE","zero_MAE","positive_MAE"]]
        for model, selected in primary.loc[primary.case.eq(case)].groupby("model",sort=False):
            delta=selected.merge(sn,on=common_keys,suffixes=("","_sn"),validate="one_to_one")
            counts=[int(delta[k].lt(delta[k+"_sn"]).sum()) for k in ["test_MAE","test_RMSE","zero_MAE","positive_MAE"]]
            interpretation.append(f"| {SCOPE[case]} | {label(model)} | " + " | ".join(f"{x}/4" for x in counts) + " |")
    for r in component.itertuples():
        classification_rows.append(f"| {SCOPE[r.case]} | {r.horizon_hours} | {r.precision:.4f} | {r.recall:.4f} | "
                                   f"{r.F1:.4f} | {r.ROC_AUC:.4f} | {r.PR_AUC:.4f} | {r.Brier:.4f} | "
                                   f"{r.MAE:.4f} / {r.RMSE:.4f} |")
    for r in gaps.loc[gaps.model.isin(["Hurdle","Seasonal Residual"])&gaps.variant.eq("nonnegative")].itertuples():
        transfers.append(f"| {SCOPE[r.case]} | {r.horizon_hours} | {label(r.model)} | {r.MAE_gap:+.6f} "
                         f"({r.relative_MAE_gap_percent:+.2f}%) | {r.RMSE_gap:+.6f} ({r.relative_RMSE_gap_percent:+.2f}%) |")
    for r in fit.itertuples():
        params = r.chosen_parameters.replace("|","\u007c")
        selections.append(f"| {SCOPE[r.case]} | {r.horizon_hours} | {label(r.model)} | {r.n_final:,} | "
                          f"`{params}` | {r.validation_MAE:.6f} |")
    clipped = corrections.loc[corrections.variant.eq("nonnegative")]
    over = clipped.sort_values("fraction_absolute_error_worse",ascending=False).iloc[0]
    indexed = primary.set_index(["case", "horizon_hours", "model"])
    cal1 = indexed.loc[("Caltech full", 1, "Hurdle")]
    jpl3 = indexed.loc[("JPL matched", 3, "Hurdle")]
    forward1 = indexed.loc[("Caltech->JPL", 1, "Hurdle")]
    back1 = indexed.loc[("JPL->Caltech", 1, "Hurdle")]
    forward24 = indexed.loc[("Caltech->JPL", 24, "Seasonal Residual")]
    prior24 = metrics.loc[metrics.case.eq("Caltech->JPL") & metrics.horizon_hours.eq(24)
                          & ~metrics.model.isin(["Hurdle", "Seasonal Residual"]), "test_RMSE"].min()
    example = gaps.loc[gaps.case.eq("Caltech->JPL") & gaps.horizon_hours.eq(1)
                       & gaps.model.eq("Hurdle") & gaps.variant.eq("nonnegative")].iloc[0]
    return f"""# Experiment 07 Hurdle and Seasonal Residual Learning of Charging Demand

## Problems and methods

Previously, Seasonal Naive's MAE was strong, with a high proportion of zero recorded hours, and model rankings were different when grouped by zero values and positive values. Hurdle estimates the occurrence probability p(x)=P(y>0|x) and the conditional mean μ(x) on the positive target respectively, and the original prediction is p(x)×μ(x). Occurrence classification uses the full range of available labels, and conditional count regression uses only positive labels. 3 classifiers and 3 conditional count models form 9 pairs of candidates, and the verification output of the candidate components is reused to avoid repeated fitting on a combination-by-combination basis. Raw output of the conditional quantity model for diagnostics. The main Hurdle prediction takes max(0,prediction) for the final product.

Seasonal residual learning is based on y(t+h−24) with Seasonal Naive. The training labels are the available ground truth minus the seasonal prediction for that sample. Ridge, Random Forest, and Gradient Boosting estimate signed residuals for each candidate. During inference, the prediction residuals are added back to the baseline, and the original and final clipped versions are saved separately. The residuals themselves remain signed. Both methods continue to use the existing 34 features and direct rolling starting points.

## Experimental controls

07A Use the official complete history of Caltech to split the same site and pass the stage verification first. 07B Use JPL's official common window. The candidate structures and parameter grids were fixed before Caltech, and JPL and cross-site reselected parameters based on the validation sets of their respective training stations. 07C uses bidirectional transfer and also fits a common window Caltech same-site comparison to match the training history length. All windows checked with official training, validation, final fit and test hashes. Each candidate is selected based on the original validation MAE only, and finally the released training and validation rows are fit from scratch. There are no category thresholds or grouped test parameters. A fixed threshold of 0.5 is used only for categorical metrics.

The targets are all from 2020-07-15 00:00 to 2020-12-02 22:00 of the original source clock, a total of 3,383 hours. Cross-site training only starts from the source-site labels, and after freezing uses the history available at the target site at that time. It is a transfer that uses target history. The official benchmark reads key-by-key from historical forecast files and recalculates indicators, without copying the original forecast files or updating old results. Partial candidate random forests are fitted in parallel, and serial prediction ensures consistent summation order.

## Main results

The first three scores are listed as MAE/RMSE. The new method column uses the final non-negative version, and the optimal column includes the original and existing clipped versions of each official model.

| Settings | h | Seasonal Naive | Hurdle | Seasonal Residual | Minimum MAE | Minimum RMSE |
|---|---:|---|---|---|---|---|
{chr(10).join(outcome)}

The following table counts the number of spans each method improves on Seasonal Naive. The grouping of positive and zero values is a post hoc diagnostic.

| Settings | New Method | Overall MAE | Overall RMSE | Zero MAE | Positive MAE |
|---|---|---:|---:|---:|---:|
{chr(10).join(interpretation)}

Zero and positive rankings should be interpreted separately. The probability of occurrence multiplied by the positive conditional mean is the expectation prediction. When zero values are frequent, even if the probability of occurrence is accurate, the non-zero expectation may increase the absolute error when the zero value is small. The absolute error of seasonal residuals sometimes becomes larger. The clipped version of the maximum worsening hour proportion is {over.fraction_absolute_error_worse:.2%} ({SCOPE[over.case]}, {over.horizon_hours}h), which is compared hourly to the same seasonal baseline. The residual table also records MAE, RMSE, and absolute deviation improvements, with positive values representing improvement.

## Hurdle occurrence and quantity diagnosis

Categorical reporting is separate from conditional count regression. PR-AUC is the trapezoidal integral, and the CSV also records the average precision AP. The last column evaluates the raw condition quantity μ at true positive demand hours, the overall Hurdle error for these hours is also shown in the grouping table. The calibration plot shows non-empty equal-width probability bins, and the observed frequencies within the bins are used to describe the calibration.

| Settings | h | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Number of conditions MAE / RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(classification_rows)}

## Two transfer directions

The transfer difference is the cross-site test error minus the same-site matching error at the same target station. The brackets are the relative difference percentages. The table is a clipped version of the new method, and the CSV retains the original version and official comparison of the same definition. Comparisons are only interpreted if the targets are identical.

| direction | h | method | MAE difference | RMSE difference |
|---|---:|---|---:|---:|
{chr(10).join(transfers)}

## Hyperparameters and fitting verification

| Settings | h | Method | Final full fit | Selected parameters | Verify original MAE |
|---|---:|---|---:|---|---:|
{chr(10).join(selections)}

The number of training and final fitted samples and timestamp hashes of the quantitative model are saved in single columns, and the residual target retains the sign and saves the sequential hash. Each model's actual predictions are tested against future observational perturbations. Standalone scripts reconstruct forecast formulas, indicators, candidate winners and official fitting keys. The a priori protection list covers existing files from Stage 2 and Stage 3. The two component tables are connected to the main forecast table using case, horizon_hours, partition, and target_hour to avoid duplicating actual hourly values.

## Complete metrics

| Settings | h | Model | MAE | RMSE | R² | Bias | Zero MAE | Positive MAE | Zero RMSE | Positive RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(scores)}

## Limitations, conclusions and possible extensions

Hurdle's strengths focus on specific sites and metrics. Caltech 1h's RMSE is {cal1.test_RMSE:.6f}, but its MAE is {cal1.test_MAE:.6f}, which is higher than Seasonal Naive. The Hurdle of JPL 3h achieves both {jpl3.test_MAE:.6f} MAE and {jpl3.test_RMSE:.6f} RMSE. The Hurdle of Caltech→JPL 1h reaches {forward1.test_MAE:.6f}/{forward1.test_RMSE:.6f}. Compared with JPL, it matches the Hurdle of the same station. The MAE difference is {example.MAE_gap:+.6f} and the RMSE difference is {example.RMSE_gap:+.6f}. The Hurdle RMSE for JPL→Caltech 1h is {back1.test_RMSE:.6f}, with the longer span still led by Seasonal Naive.

Seasonal Residual improves the RMSE of Seasonal Naive in all four horizons at the same site in JPL, but only improves the overall MAE at 1h. The clipped residual RMSE of Caltech→JPL 24h is {forward24.test_RMSE:.6f}, which is {prior24-forward24.test_RMSE:.6f} different from the previous optimal {prior24:.6f}. The difference is small and lacks evidence of stability across windows.

Conclusions apply to both archive sites and the current time window. Time zone and operational coverage are unknown, and a value of zero means no new session records are archived. The rolling origin assumes that the count is available in time. There are limited candidate meshes for both models. The classification probability has not been calibrated twice, and the model discrimination and probability reliability still need to be judged separately. There is no cross-window uncertainty interval for the current score. The main comparison of the chart uses the existing original baseline and the new model cutoff values. All original and official cutoffs are in the table. Examples of probabilistic calibration and residual distribution plots are 1h and 24h, and actual vs. forecast plots are daily averages over the full 1h test window.

- Extension C to train gated or non-negative ensemble weights with time-ordered out-of-sample predictions and constrain weight selection using a validation window. Compare stability and failure scenarios span-by-span.
- Extended D can use quantile regression and pinball loss, and allow time-independent calibration segments for conformal intervals. In the presence of timing dependencies and distribution changes, span coverage and interval width should be reported and coverage guarantees interpreted with caution.

None of the above extensions are implemented. The running environment is Python {env['python']}, scikit-learn {env['scikit_learn']}, pandas {env['pandas']}, NumPy {env['numpy']}, Matplotlib {env['matplotlib']}.

```powershell
python -B experiments/07_advanced_forecasting/verify_experiment.py
python -B experiments/07_advanced_forecasting/evaluate_models.py --verify
```

The second command refits in a clean process and perturbs the evaluation-only test label buffer, preserving the available history. The expected output is the same as the formal experiment, except for the time-consuming fields.
"""
