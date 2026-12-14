"""Build closure scoreboards, figures and research reports from saved results."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stage3_context import (FINAL_METRICS, FINAL_TABLES, PROB_METRICS, PROB_TABLES, ROOT, Project, publish, read)
from stage3_figures import baseline, probabilistic

SITES = ["Caltech full", "JPL matched"]
PRIMARY = ["Caltech full", "JPL matched", "Caltech->JPL", "JPL->Caltech"]
KEY = ["case", "horizon_hours"]


def md(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|",
                      *["| " + " | ".join(map(str, row)) + " |" for row in lines]])


def site(name):
    return name.replace("->"," → ")


def fmt(x):
    return f"{x:.6f}"


def coverage(x):
    return f"{x:.2%}"


def official(table):
    return table.loc[table.window.eq("official") & table.partition.eq("test")]


def consolidate(points, timing):
    archive = read(ROOT / FINAL_METRICS / "archived_point_comparison.csv")
    mix = archive.loc[archive.experiment.eq("08") & archive.model.isin(
        ["Static equal","Static optimized","Rule gate","Adaptive full","Adaptive without Hurdle",
         "Adaptive without Residual","Adaptive without history","Adaptive without calendar",
         "Adaptive target-calibrated","Hurdle median"])]
    base = archive.loc[archive.experiment.ne("08")]
    final = official(points)
    novel = final.loc[final.model.isin(["P50","Point GB pre-calibration","Point GB pre-calibration raw"])].merge(
        timing.loc[timing.window.eq("official") & timing.partition.eq("test"),
                   KEY + ["source_site","target_site","timestamp_sha256"]], on=KEY, validate="many_to_one"
    ).rename(columns={"timestamp_sha256":"target_sha256"}).drop(columns=["window","partition"])
    novel = novel.assign(experiment="09",variant="primary",fit_protocol="train_plus_early_validation_excludes_calibration")
    merged = pd.concat([base,mix,novel],ignore_index=True)
    assert merged.groupby(KEY).target_sha256.nunique().eq(1).all()
    assert set(merged.n) == {3383}
    official_only = merged.loc[merged.case.isin(SITES)]
    def rank(g, field):
        q = g.sort_values([field,"model","variant","experiment"],kind="stable")
        return q.iloc[0]
    winners = []
    for (case, h), g in official_only.groupby(KEY,sort=False):
        row = {"case":case,"horizon_hours":h,"n":g.n.iat[0],"target_sha256":g.target_sha256.iat[0]}
        for label, sub in [("overall",g),("learned",g.loc[~g.model.isin(["Constant Zero","Seasonal Naive"])])]:
            for field in ["MAE","RMSE"]:
                chosen = rank(sub,field)
                row.update({f"{label}_{field}_{name}":chosen[name] for name in ("model","variant","experiment")})
                row[f"{label}_{field}"] = chosen[field]
                row[f"{label}_{field}_ties"] = " / ".join(
                    sorted(dict.fromkeys(sub.loc[np.isclose(sub[field],chosen[field],rtol=0,atol=1e-12)]
                                         .apply(lambda u:f"{u.model} ({u.variant})",axis=1))))
        winners.append(row)
    matched = merged.loc[merged.case.isin(["JPL matched","Caltech matched"])]
    cross = merged.loc[merged.case.str.contains("->",regex=False)].copy()
    cross["evaluation_mode"] = np.where(cross.model.eq("Adaptive target-calibrated"),"target_pretest_offset","source_only_or_no_fit")
    cross["matched_case"] = cross.target_site + " matched"
    cross["matched_model"] = cross.model.replace({"Adaptive target-calibrated":"Adaptive full"})
    pairs = cross.merge(matched[["case","horizon_hours","experiment","model","variant","target_sha256","MAE","RMSE"]],
                        left_on=["matched_case","horizon_hours","experiment","matched_model","variant"],
                        right_on=["case","horizon_hours","experiment","model","variant"],suffixes=("","_matched"),
                        validate="many_to_one")
    assert pairs.target_sha256.eq(pairs.target_sha256_matched).all()
    for field in ("MAE","RMSE"):
        pairs[f"{field}_gap"] = pairs[field]-pairs[f"{field}_matched"]
        pairs[f"{field}_gap_percent"] = 100*pairs[f"{field}_gap"]/pairs[f"{field}_matched"].replace(0,np.nan)
    adaptive = mix.loc[mix.model.isin(["Static equal","Static optimized","Rule gate","Adaptive full","Hurdle median"])]
    return merged,pd.DataFrame(winners),pairs,adaptive


def range_text(values, style=".2%"):
    return f"{values.min():{style}}–{values.max():{style}}"


def probabilistic_report(interval, quantiles, point, adjustments, crossing, prediction, bootstrap, cfg):
    ix = official(interval).loc[lambda f:f.regime.eq("all")]
    official_primary = ix.loc[ix.case.isin(SITES)]
    raw = official_primary.loc[official_primary.method.eq("raw")].set_index(KEY)
    cqr = official_primary.loc[official_primary.method.eq("CQR")].set_index(KEY)
    pin = official(quantiles).pivot(index=KEY,columns="quantile",values="pinball")
    point = official(point).pivot(index=KEY,columns="model",values=["MAE","RMSE"])
    subs = official(interval).loc[lambda f:f.method.eq("CQR") & f.regime.ne("all")].set_index(KEY + ["regime"])
    by_primary, point_rows, cross_rows = [], [], []
    for (case,h), row in cqr.iterrows():
        r=raw.loc[(case,h)]
        zero, pos = [subs.loc[(case,h,s)] for s in ["zero","positive"]]
        by_primary.append([site(case),h,coverage(r.coverage),coverage(row.coverage),fmt(r.width),fmt(row.width),fmt(row.interval_score),
                           coverage(zero.coverage),coverage(pos.coverage),fmt(zero.width),fmt(pos.width),
                           *(fmt(pin.loc[(case,h),q]) for q in ["P10","P50","P90"])])
        point_rows.append([site(case),h,*[f"{point.loc[(case,h),('MAE',n)]:.6f} / {point.loc[(case,h),('RMSE',n)]:.6f}"
                                         for n in ["Constant Zero","Seasonal Naive","Point GB pre-calibration","P50"]]])
    for r in ix.loc[ix.case.str.contains("->",regex=False) & ix.method.eq("CQR")].itertuples(index=False):
        match = ix.loc[ix.case.eq(("JPL" if r.case.endswith("JPL") else "Caltech")+" matched")
                       & ix.horizon_hours.eq(r.horizon_hours) & ix.method.eq("CQR")].iloc[0]
        cross_rows.append([site(r.case),r.horizon_hours,coverage(r.coverage),coverage(match.coverage),
                           f"{100*(r.coverage-match.coverage):+.2f} pp",fmt(r.width),fmt(match.width)])
    roll=interval.loc[interval.window.ne("official") & interval.regime.eq("all")]
    rolling_rows = []
    for (window,case), g in roll.groupby(["window","case"],sort=False):
        gg=g.pivot(index="horizon_hours",columns=["partition","method"],values=["coverage","width"])
        rolling_rows.append([window,site(case),range_text(gg[("coverage","calibration","CQR")]),
                             range_text(gg[("coverage","test","raw")]),range_text(gg[("coverage","test","CQR")]),
                             range_text(gg[("width","test","CQR")],".3f")])
    adjustments_primary=adjustments.loc[adjustments.window.eq("official") & adjustments.case.isin(SITES)]
    cal_rows = []
    for r in adjustments_primary.itertuples(index=False):
        cal=interval.loc[interval.window.eq("official") & interval.case.eq(r.case)
                         & interval.horizon_hours.eq(r.horizon_hours) & interval.regime.eq("all") & interval.partition.eq("calibration")]
        q=cal.set_index("method")
        cal_rows.append([r.case,r.horizon_hours,r.n_calibration,r.rank_1_based,fmt(r.adjustment),
                         coverage(q.at["raw","coverage"]),coverage(q.at["CQR","coverage"])])
    n_changed=(adjustments_primary.adjustment!=0).sum()
    all_changed=(adjustments.adjustment!=0).sum()
    fixed_test=official(crossing)
    primary_rows=fixed_test.loc[fixed_test.case.isin(SITES)]
    primary_forecast = official(prediction).loc[lambda f:f.case.isin(SITES)]
    zero_point_rows=int(primary_forecast.P50.eq(0).sum())
    boots=official(bootstrap).loc[lambda f:f.case.isin(SITES) & f.horizon_hours.eq(1) & f.statistic.eq("CQR")]
    brep=[]
    for (case,block), g in boots.groupby(["case","block_hours"],sort=False):
        gi=g.set_index("metric")
        brep.append([case,block,f"[{coverage(gi.at['coverage','ci_low'])}, {coverage(gi.at['coverage','ci_high'])}]",
                     f"[{fmt(gi.at['width','ci_low'])}, {fmt(gi.at['width','ci_high'])}]"])
    return f"""# Experiment 09 Probabilistic forecasting and time calibration

## Target and fitting

Forecast source clock number of archive session starts per hour. Fit Gradient Boosting regressors for P10, P50, and P90 for 1, 3, 6, and 24h respectively, using pinball loss. Only three preset gradient boosting configurations are compared for each quantile, and the lowest corresponding pinball is selected by the advance validation label. The original quantiles are truncated to non-negative rows and then reordered; the original and corrected values are saved. Squared Error Gradient Boosting point model uses exactly the same training and earlier validation calendars, selects parameters by validation MAE, and saves the original and non-negative versions of the point results.

{cfg['calibration_days']['official']} days from the end of official verification are designated as the calibration nominal window. The last {cfg['calibration_days']['rolling']} days of verification for R1–R3 are designated as calibration. Label release clearing rules are enforced for training, early validation, calibration, and test neighbor boundaries. The final model only fits released training with early validation, frozen before seeing the calibration label. Cross-site use of source site fitting and calibration and target site causal history, target site labels are used only for scoring.

The original interval is [P10,P90] after reordering. CQR uses the ceil(0.80(n+1))th order statistic of max(P10−y, y−P90). Use signed adjustment with low-end 0 truncation. If the interval is inverted, save the original upper end and repair the empty interval to the lower end single point. The official number of test repairs on the main site is {primary_rows.cqr_empty_repairs.sum():,}. The main site officially tests the original cross {primary_rows.crossing_raw_n.sum():,}/{primary_rows.n.sum():,}, and the corrected {primary_rows.crossing_after_n.sum():,}.

## Official test point results

The table below shows MAE/RMSE, full CSV including R² vs Bias, Demand Grouping Error and Original Point GB.

{md(["site","h","constant zero","Seasonal Naive","Pre-calibration point GB","P50"],point_rows)}

The main station test P50 behaves zero at {zero_point_rows:,}/{len(primary_forecast):,}. A comparison of both constant zero and positive demand errors is required to explain the low MAE of P50. The upper bound of the interval still changes from hour to hour.

## Official test intervals and quantiles

{md(["site","h",'Raw coverage',"CQR coverage",'Raw width',"CQR width","CQR interval score",'Zero-count coverage','Positive-count coverage','Zero-count width','Positive-count width',"P10 pinball","P50 pinball","P90 pinball"],by_primary)}

Coverage is calculated inclusive of the endpoints, and the interval fraction is the width plus 10 times the endpoint leakage coverage distance. Discrete counts and large-mass zeros can push coverage beyond 80%, especially if the zeros always fall within the interval. Group coverage is a post hoc diagnostic, and neither training nor calibration weights use test groups.

## Adjustment amount and calibration

Main fixed window {n_changed}/{len(adjustments_primary)} station-span calibration adjustment non-zero. Among all 44 settings, {all_changed} adjustments are non-zero. When the adjustment is exactly zero, the CQR completely coincides with the original interval. Even if the calibration is strictly rank-based, intervals containing discrete zeros may continue to be over-covered, making it impossible to conclude that the positive group is well calibrated. Distinguish between classmates' calibration and test performance.

{md(["site","h","Calibration hours","rank","Adjustment",'Raw coverage',"CQR coverage"],cal_rows)}

## Rolling windows

{md(["window","site",'Calibration CQR coverage',"Test original coverage","Test CQR coverage","Test CQR width"],rolling_rows)}

The 24h and 168h blocks use {cfg['bootstrap']['replicates']} moving block averages. Interval pairs were sampled in pairs from the same hour and block, and the coverage, width, and interval scores and their CQR minus raw differences were estimated respectively. The bootstrap intervals reflect correlation and sampling uncertainty within the window, and hourly dependence and site/time drift limit commutability. This research report experiences coverage.

{md(["Official 1h","block length",'95% CI for CQR coverage','95% CI for CQR width'],brep)}

## Exploratory cross-site

{md(["direction","h",'Source-calibrated coverage','Matched same-site coverage','Coverage difference','Source-calibrated width','Matched same-site width'],cross_rows)}

Comparable scenarios share official test time points. Source calibration cross-site results reflect interval transfer when target history is available. Coverage from homologous calibrations cannot be extrapolated to another station on the basis of nominal levels alone.

## Reproduction and scope

`experiments/09_probabilistic_forecasting/run_probabilistic_forecasting.py --verify` retrains and replaces the scoring-specific test labels in the clean process. Independently `verify_experiment.py` checks prediction keys, quantile constraints, selection parameters, calibration ranks, intervals and resampling metrics. The input is an hourly schedule via the original data contract. Time zones and actual operational coverage are unknown. Predicting continuous quantiles of integer counts can be understood as endpoint estimates, and the relative granularity of the interval and the sample distribution should be examined together.
"""


LIMITATIONS = [
    {"topic":"Archive coverage and zero values","evidence":"Only confirm that archive grid and filename sessions can be reconciled hourly","implication":"Unable to differentiate between non-operational, unarchived and true low demand","next_validation":"Get operational and archive coverage logs"},
    {"topic":"source clock","evidence":"The file name has no time zone, and a minimum historical spot check found telemetry delays and time differences.","implication":"Cross-site calendar labels are only comparable under the source clock","next_validation":"Reconcile with trusted connectionTime and device logs"},
    {"topic":"site and period","evidence":"Two archive sites, the official test window is the same, and the rolling training window overlaps","implication":"There is no way to extrapolate to all charging stations or treat rolling scores as independent samples","next_validation":"Third stop and later windows freeze for external assessments"},
    {"topic":'Occurrence diagnostics',"evidence":"The overall MAE is affected by a large number of true zeros","implication":"A low MAE of constant zero and a recall of positive values of zero can be achieved at the same time","next_validation":"Freeze positive losses and actual alarm thresholds in advance"},
    {"topic":'Windows and gating',"evidence":"Rolling window ranking changes, there is a mean shift from OOF to formal test input","implication":"Gating returns and expert weights may be sensitive to periods and features","next_validation":"Measure drift and perform external revalidation in more preset windows"},
    {"topic":"prediction interval","evidence":"Point mass zero values, discrete counts, relative hours, and distribution changes","implication":"Coverage within the calibration set does not guarantee nominal coverage of the test, and overall values can mask grouping failures","next_validation":"Individually monitor zero/positive values and cross-site coverage"},
    {"topic":"Modeling goals and delays","evidence":"tag is the number of archive starts, using the completion hour it is immediately available assuming","implication":"Results cannot be directly interpreted as performance under energy, occupancy, or rollout latency","next_validation":"Obtain business goals and actual data arrival times"},
    {"topic":"Same key ranking and different fitting windows","evidence":"Experiment 09 retains the individual calibration labels, and the unified point model uses the original protocol","implication":"The final ranking is used to describe frozen predictions and cannot be attributed to model architecture alone across protocols.","next_validation":"Another design control comparison under the same fitting window and complete common test set"},
]


def closure_report(project, merged, winners, pairs, adaptive, interval, point, forecasts, replay_audit):
    zero = merged.loc[merged.model.eq("Constant Zero")].set_index(KEY)
    season = merged.loc[merged.model.eq("Seasonal Naive")].set_index(KEY)
    by_site = []
    for case in SITES:
        z,s=zero.loc[(case,1)],season.loc[(case,1)]
        by_site.append([case,int(z.n),coverage(z.zero_proportion),fmt(z.MAE),fmt(s.MAE),
                        fmt(z.RMSE),fmt(s.RMSE),fmt(z.positive_MAE),fmt(s.positive_MAE),coverage(z.occurrence_recall)])
    one = read(ROOT / "results/metrics/tree_models_1h_comparison.csv")
    h1 = [[row.model, row.prediction_variant, fmt(row.test_MAE),fmt(row.test_RMSE),fmt(row.test_R2)]
          for row in one.itertuples(index=False)]
    prev04 = merged.loc[merged.experiment.eq("04")]
    horizons = []
    for h, g in prev04.groupby("horizon_hours"):
        a,b=g.loc[g.MAE.idxmin()],g.loc[g.RMSE.idxmin()]
        horizons.append([h,f"{a.model} ({a.variant})",fmt(a.MAE),f"{b.model} ({b.variant})",fmt(b.RMSE)])
    classic = pairs.loc[pairs.experiment.eq("06") & pairs.variant.eq("raw")
                       & ~pairs.model.eq("Seasonal Naive")]
    transfer=[]
    for case,g in classic.groupby("case"):
        transfer.append([site(case), len(g), range_text(g.MAE_gap,"+.4f"),range_text(g.RMSE_gap,"+.4f"),
                         range_text(g.bias,"+.4f"), int((g.MAE_gap>0).sum()),int((g.RMSE_gap>0).sum())])
    prev7=merged.loc[merged.experiment.eq("07") & merged.variant.eq("nonnegative")]
    e7=[]
    for case in SITES:
        for model in ["Hurdle","Seasonal Residual"]:
            a=prev7.loc[prev7.case.eq(case)&prev7.model.eq(model)].set_index("horizon_hours")
            b=season.loc[case]
            e7.append([case,model,f"{(a.MAE<b.MAE).sum()}/4",f"{(a.RMSE<b.RMSE).sum()}/4",
                       f"{(a.zero_MAE<b.zero_MAE).sum()}/4",f"{(a.positive_MAE<b.positive_MAE).sum()}/4"])
    e8=[]
    for case in SITES:
        q=adaptive.loc[adaptive.case.eq(case)].pivot(index="horizon_hours",columns="model",values=["MAE","RMSE"])
        for metric in ["MAE","RMSE"]:
            g=q[metric]
            e8.append([case,metric,*[f"{(g['Adaptive full']<g[name]).sum()}/4" for name in
                                   ["Static optimized","Rule gate","Hurdle median"]]])
    raw_vs_cqr=official(interval).loc[lambda f:f.case.isin(SITES)&f.regime.eq("all")]
    iv=[]
    for case,g in raw_vs_cqr.groupby("case"):
        raw=g.loc[g.method.eq("raw")]
        cqr=g.loc[g.method.eq("CQR")]
        masked=official(interval).loc[lambda f:f.case.eq(case)&f.method.eq("CQR")]
        z,p=[masked.loc[masked.regime.eq(s)] for s in ("zero","positive")]
        iv.append([case,range_text(raw.coverage),range_text(cqr.coverage),range_text(cqr.width,".4f"),
                   range_text(z.coverage),range_text(p.coverage)])
    prev_roll=read(ROOT / "results/metrics/adaptive_hybrid/rolling_window_comparison.csv")
    roll_new=interval.loc[interval.window.ne("official") & interval.method.eq("CQR")
                          & interval.partition.eq("test") & interval.regime.eq("all")]
    rollrows=[]
    for (w,case),g in prev_roll.groupby(["window","case"]):
        pm=g.pivot(index="horizon_hours",columns="model",values="MAE")
        pi=roll_new.loc[roll_new.window.eq(w)&roll_new.case.eq(case)]
        rollrows.append([w,case,*[f"{(pm[model]<pm['Seasonal Naive']).sum()}/4" for model in
                                ["Hurdle clipped","Residual clipped","Adaptive full"]],range_text(pi.coverage)])
    wrank=[[r.case,r.horizon_hours,f"{r.overall_MAE_model} ({r.overall_MAE_variant})",fmt(r.overall_MAE),
            f"{r.overall_RMSE_model} ({r.overall_RMSE_variant})",fmt(r.overall_RMSE),r.learned_MAE_model,fmt(r.learned_MAE)]
           for r in winners.itertuples(index=False)]
    cov_table=md(["site","original overall coverage","CQR overall coverage","CQR width",'Zero-count CQR coverage',"Positive value CQR coverage"],iv)
    hour_counts = project.full.groupby("site").size()
    tests = project.keys
    aud = [[row.step,row.method,row.status,row.scope] for row in replay_audit.itertuples(index=False)]
    p50 = official(point).loc[lambda f:f.case.isin(SITES)].pivot(index=KEY,columns="model",values=["MAE","RMSE"])
    vz = p50["MAE"]["P50"].lt(p50["MAE"]["Constant Zero"]).sum()
    vp = p50["MAE"]["P50"].lt(p50["MAE"]["Point GB pre-calibration"]).sum()
    central=official(forecasts).loc[lambda f:f.case.isin(SITES)]
    central_zeros=central.P50.eq(0).mean()
    return f"""# Stage 3 Final Research Report

## 1. Executive summary

This stage freezes the prediction of the number of hourly archived session starts for two sites and four horizons. Different rankings can be given for the model's overall absolute error, positive value identification, and interval coverage. The low MAE of the Caltech constant-zero benchmark holds simultaneously with zero positive value recall. JPL's adaptive gating has fixed-window MAE gains, and simple mixing also has advantages in RMSE or other periods. The probabilistic forecast shows the difference between the overall coverage of the interval and the positive hourly coverage. Test coverage needs to be explained by site, period and demand group.

## 2. Background and motivation

EV charging stations have calendar regularity, short-term observation dependence, and large zero counts. Scoring multiple forecast horizons and sites separately enables testing whether these patterns are site-specific or transferable. A single error mean cannot express the handling of rare positive counts, nor can it describe forecast uncertainty.

## 3. Research objectives

RQ1 compares four horizons of direct predictions. RQ2 compares simple benchmarks and model complexity. RQ3 quantifies the error between zero and positive values. RQ4 compares bidirectional transfer and matched same-site control at the same target point in time. RQ5 examines adaptive combination and simplification schemes. RQ6 examines quantile and calibration interval coverage, width, and their robustness.

## 4. Data and Processing

Stage 3 reads the reconciled `hourly_counts_v1.csv`. Caltech {hour_counts['Caltech']:,} hours, JPL {hour_counts['JPL']:,} hours. Each archived source record contributes one start to the hour containing its filename timestamp. Keep zero values, peak values, and first and last boundary markers, and check SHA-256 and site range according to the original data contract. Formal models exclude boundary targets and histories that may be incomplete. This ending only enumerates the original archive metadata and does not open the archive content.

## 5. Problem definition

The target y(t) for the tth calendar hour is the archive start number. Taking the most recently completed hour o as the origin, directly predict y(o+h), h∈{{1,3,6,24}}. The release clock is o+1h, allowing the history completed by that time to be used. The unit of statistics is logged starts/hour.

## 6. Features and availability

The 34 column inputs are 30 calendar indicators for the target time point, and 4 historical demand characteristics y(o), y(o−23), y(o−167) at the origin and the past 24-hour average as of o. Seasonal Naive uses y(o+h−24), available at release time for all spans. Constructed from independent target and completed observation indexes, retaining label release time and predicted release time.

## 7. Experimental Calendar and Protocol

All fixed window comparisons are aligned to source clocks {tests[0]} to {tests[-1]}, each with {len(tests):,} test targets. The check clock is based on the recorded time and the tag is released at the end of the target hour. The unified point model is finally fit using training parameter candidates, validating MAE selection, and releasable training plus validation. Experiment 09 leaves the calibration period alone, and P50 shares an earlier fitting window with point GB. Cross-site matched groups use overlapping history; Caltech full retains the full history. The original comparisons for all teams remain intact.

## 8. Experiments 01–03 Traditional Benchmark

The research questions are reproducible one-hour performance and training set fairness. The current scores were refitted using a unified final refit, and the original train-only Ridge protocol with different length histories was retained under historical review. MAE wins and RMSE wins are reported separately. The 3,384 sample size of the early history package is used only for regression checks, with the formal window excluding end hours.

{md(["method","Version","MAE","RMSE","R²"],h1)}

## 9. Experiment 04 Multi-span

The 34 columns, MAE parameters, and final refitting protocol are reused, and the models are trained separately by horizon. Record the error as a function of span and use the same key to avoid the target sample composition becoming an explanation. The table below shows the minimum scores for the original experimental candidates, constant zero and late models in Section 14.

{md(['Horizon (h)',"Lowest MAE model","MAE","lowest RMSE model","RMSE"],horizons)}

## 10. Experiments 05–06 Bidirectional transfer

Experiment 05 Independently verifies common source clocks, release constraints, and site isolation. Experiment 06 applies the Ridge, Random Forest and Gradient Boosting trained on the source station to another station. The rolling completion history of the target station can be used as input. The same calendar method is used to match the same station to isolate the target distribution and comparison time window. The following table calculates the difference ranges for the original untruncated learning model and the four horizons. A positive difference indicates poor performance across sites. Differences in means, zero ratios and equipment archives between the two sites provide clues to transfer difficulties, the archives being unable to determine the cause.

{md(["direction",'Comparisons',"MAE difference range","RMSE difference range","Cross-site deviation range",'Cases with higher MAE','Cases with higher RMSE'],transfer)}

## 11. Experiment 07 Two types of mixed experts

Hurdle predicts expectations by multiplying the probability of occurrence by the number of conditional positive values, and the seasonal residual method estimates signed seasonal differences using machine learning. The table below counts the number of spans at which the final truncated model has a lower error than Seasonal Naive. Gains in the positive value group may be offset by losses in the zero value group. Class probability and number of positives are scored separately, and the 0.5 threshold for occurrence of classification is independent of the point prediction positivity rule of Section 14.

{md(["site","Model","Overall MAE","Overall RMSE",'Zero-count MAE','Positive-count MAE'],e7)}

## 12. Experiment 08 Adaptive Combination

Archival prediction uses extended temporal OOF to obtain gated training inputs, followed by formal validation to select static weights, probabilistic thresholds, or linear/small tanh softmax gates. The final fit covers the released training and validation labels and freezes the gate weight function. Fixed window single column calibration before source station transfer and target station testing. The lower error count comparison method in the table below does not use target test tuning.

{md(["site","index",'Full gate beats optimized static','Full gate beats rule gate','Full gate beats median Hurdle'],e8)}

## 13. Experiment 09 Probabilistic Forecasting

For P10, P50, and P90, independent parameter selection and non-negative rearrangement were performed by pinball, and CQR was fitted using the independent calibration set of the last 28 days and limited sample sequential rank. Rolling testing uses the last 14 days for calibration, leaving earlier validation optional. P50 Among the eight settings of the main fixed window, {vp} MAEs are lower than the homogeneous period point GB, and {vz} are lower than constant zero. The {central_zeros:.2%} output P50=0 of the main station test line. The relationship between low MAE and constant zero control can be checked directly. P50, point GB, zero value, and seasonal benchmarks are aligned key by key.

{cov_table}

[Official test interval](../results/figures/probabilistic_forecasting/02_prediction_intervals.png) · [Group coverage and width](../results/figures/probabilistic_forecasting/07_demand_regime_intervals.png) · [Source calibration cross-site interval](../results/figures/probabilistic_forecasting/10_cross_site_coverage.png)

## 14. Final comparison on matched test keys

The retrospective minimum scores per station for the fixed window are as follows, with constant zero, published model variants, and Experiment 09 point predictions. Cutting off isokey comparisons did not change the fitting window for each experiment. See CSV original precision for parallel and corresponding protocols. The minimum training model column excludes only two fitting-free benchmarks.

{md(["site",'Horizon (h)',"Minimum MAE","MAE","Minimum RMSE","RMSE","Minimum MAE trained model","Training model MAE"],wrank)}

Comparisons of Constant Zero and Seasonal Naive are saved with the test key on all spans and transfer targets. Two station 1h example gives the difference between positive value recognition and counting errors.

{md(["site","n",'Zero-count fraction',"Constant zero MAE","Season MAE","Constant zero RMSE",'Seasonal RMSE','Constant Zero positive-count MAE','Seasonal positive-count MAE','Constant Zero positive-count recall'],by_site)}

Constant Zero outputs zero every hour, and the mean deviation is equal to the negative average archiving demand. It has a recall of 0 when there is a positive label. Point prediction occurrence diagnostics use a uniform threshold strictly greater than 0, with no test threshold optimization. When there is no predicted positive class at constant zero, the accuracy adopts the recording convention of 0 and is marked as undefined. A low overall MAE does not support operating forecasts that treat constant zero as identifying activity.

[Zero and positive value benchmark plot](../results/figures/stage3_final/constant_zero_demand_regimes.png) · [Full model comparison CSV](../results/metrics/stage3_final/consolidated_point_comparison.csv)

## 15. Ablation and temporal robustness

The gated input ablation of Experiment 08 observed improvements in calendar removal at Caltech, and removal of Hurdle in JPL impaired performance. The three-section preset rolling window confirms that the results change over time. The point model column in the table below calculates MAE wins relative to Seasonal Naive based on four horizons per station, and the CQR column gives the coverage of the classmate's four horizons. The training time windows of the two types of analysis overlap, and the 24h and 168h intervals of block resampling only reflect the observed period.

{md(["window","site","Hurdle","Seasonal residuals",'Full gate',"CQR overall coverage"],rollrows)}

## 16. Summary of research questions

- **RQ1** The optimal model and error ranking of the four horizons will change, and the span size cannot determine the error alone. Identical test keys preserve comparability across spans.
- **RQ2** Mean class, quantile class, gate and seasonal benchmark each optimize different goals. The advantages of complex models focus on specific sites, spans, or losses.
- **RQ3** Archive zeros are very common and methods that drive down the overall MAE may sacrifice activity recognition. Positive error, recall, prediction bias, and grouping intervals should be looked at together.
- **RQ4** The source site and target site are distributed differently, and the cross-site deviation is inconsistent with the direction of loss. Using target history enables testing of limited parameter transfer, and unknown time zones limit the interpretation of calendar portability.
- **RQ5** Dynamic weights can take advantage of expert complementarity in certain demand groups, but simple weights often achieve better RMSE, and there is no MAE advantage in the third window. Median diagnostics further indicate that component targets influence ranking.
- **RQ6** Quantiles give hourly intervals, and CQR maps calibration scores to unambiguous adjustments. Discrete zeros, time dependence, and transfer enable empirical coverage to vary across windows and groupings. Width, interval fraction, and positive value coverage should be judged jointly.

## 17. Actual research contribution

1. Construct a two-stop, four-span direct rolling forecast process with verifiable archiving targets and forecast issue times.
2. Systematic comparison of models and cross-site transfer through common target keys, matched controls, and homologous fit isolation.
3. Put constant zero, demand grouping, Hurdle, seasonal correction and temporal OOF combinations into a re-examineable experimental framework, demonstrating periods of gain and failure.
4. Record forecast uncertainty with time-isolated CQR, homogeneous period point models, block intervals, and group coverage.

## 18. Limitations and Censorship

{md(["theme","evidence","Influence","Follow-up verification"],[[r[k] for k in ["topic","evidence","implication","next_validation"]] for r in LIMITATIONS])}

{md(["experiment","Verification method","state","scope"],aud)}

## 19. Conclusion

The project completed the closed loop from hourly file input, point prediction, cross-site, demand grouping to probability interval. Model selection depends on the loss of business concern; the empirical coverage of the concern group, time period and site should be confirmed before applying the interval. The final ranking describes the current two-station window, and still retains the experimental differences of each study.

## 20. Follow-up research

Prioritize access to trusted session times and operational metadata, and conduct frozen assessments of more sites and periods. A subsequent session-level stage verifies the raw telemetry and associated keys before comparing a simple model with short prefixes to a small sequence encoder. See [Stage 4 Readiness Assessment](STAGE4_READINESS_ASSESSMENT.md) for specific dependencies and first trial recommendations.
"""


INDEX = """# Stage 3 Research Index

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
"""

READINESS = """# Stage 4 Readiness Assessment

- **Reusable components.** Stage 2 session paths and source-clock start timestamps; Stage 3 hourly reconciliation and source SHA-256 hashes; label-availability constraints; temporal and site-specific validation; and point/interval evaluation. Hourly results provide a reference for the later session-level work.
- **Raw fields to audit.** Check site, device/port, candidate session identifiers, and start times from filenames; offset-aware telemetry timestamps; charging status; current; pilot current; voltage; power; and cumulative energy where available. Audit column names, units, device-ID consistency, endpoints, sampling rates, duplicate or reversed timestamps, missing observations, disconnections, long gaps, energy resets, and overlapping sessions. Reconcile against trusted `sessionID` or `connectionTime` metadata, prioritizing independent timestamp evidence.
- **Data sufficiency.** The session index can locate source files, define groups, and audit archive coverage. An index and hourly counts alone do not supply CNN, LSTM, or TCN input tensors. Earlier spot checks found very short sessions, multiple observations within a second, and empty fields. The usable fraction and label quality of the full archive remain unverified.
- **Validation design.** Stratify initial sampling across sites, devices, session lengths, and periods near zero-count intervals. Define deduplication, imputation, minimum prefix length, energy-label completeness, right censoring, and availability at prediction time. Isolate linked sessions and repeated device records across temporal partitions, retain same-site and cross-site tests, and fit transformations on training data only.
- **Initial experiment.** For complete, reconciled sessions, predict remaining duration using the first available 5 or 10 minutes. Freeze the prefix definition and evaluate MAE/RMSE against site/time-period medians and simple feature regression on identical records. After validating the data, test a small CNN or TCN. Inputs must exclude all session observations occurring after the prediction cutoff.

This assessment records the prerequisites proposed at the end of Stage 3. Its archive checks covered metadata consistency; subsequent Stage 4 files are outside the Stage 3 validation scope.
"""


def integration(out):
    def prob(name, **kwargs):
        return read(ROOT / PROB_METRICS / (name+".csv"), **kwargs)
    def tables(name, **kwargs):
        return read(ROOT / PROB_TABLES / (name+".csv"), **kwargs)
    project = Project()
    interval, quantiles, point = prob("interval_metrics"), prob("quantile_metrics"), prob("point_metrics")
    pred=tables("probabilistic_predictions",parse_dates=["target_hour"])
    timing, changes, crossing=tables("temporal_verification"),tables("calibration_adjustments"),prob("quantile_constraint_summary")
    merged, winner, paired, adapt=consolidate(point,timing)
    rolling_point=read(ROOT / "results/metrics/adaptive_hybrid/rolling_window_comparison.csv")
    audit=read(ROOT / FINAL_TABLES / "experiment_replay_audit.csv")
    assert audit.status.eq("passed").all()
    const=read(ROOT / FINAL_METRICS / "constant_zero_vs_seasonal_naive.csv")
    for row in const.itertuples(index=False):
        moments=merged.loc[merged.case.eq(row.case) & merged.horizon_hours.eq(row.horizon_hours) & merged.model.eq(row.model)]
        assert len(moments) and np.allclose(moments.MAE,row.MAE,atol=1e-13,rtol=0)
    for w in winner.itertuples(index=False):
        g=merged.loc[merged.case.eq(w.case)&merged.horizon_hours.eq(w.horizon_hours)]
        assert w.overall_MAE==min(g.MAE) and w.overall_RMSE==min(g.RMSE)
    prior = read(ROOT / FINAL_TABLES / "previous_stage2_stage3_sha256.csv")
    raw = read(ROOT / FINAL_TABLES / "raw_archive_metadata.csv",usecols=["path"])
    outputs = {
        FINAL_METRICS / "consolidated_point_comparison.csv":merged,
        FINAL_METRICS / "best_mae_rmse_by_site_and_horizon.csv":winner,
        FINAL_METRICS / "matched_same_site_vs_cross_site.csv":paired,
        FINAL_METRICS / "adaptive_vs_nonadaptive.csv":adapt,
        FINAL_METRICS / "probabilistic_interval_comparison.csv":interval,
        FINAL_METRICS / "rolling_probabilistic_robustness.csv":interval.loc[interval.window.ne("official")],
        FINAL_METRICS / "rolling_point_robustness.csv":rolling_point,
        FINAL_METRICS / "major_limitations.csv":pd.DataFrame(LIMITATIONS),
    }
    reports={
        Path("reports/09_probabilistic_forecasting.md"):probabilistic_report(interval,quantiles,point,changes,crossing,pred,
                                                                            prob("interval_block_bootstrap"),
                                                                            project_cfg()),
        Path("reports/STAGE3_FINAL_REPORT.md"):closure_report(project,merged,winner,paired,adapt,interval,point,pred,audit),
        Path("reports/STAGE3_RESEARCH_INDEX.md"):INDEX,
        Path("reports/STAGE4_READINESS_ASSESSMENT.md"):READINESS,
        Path("reports/STAGE3_COMPLETION_CHECKLIST.md"):f"""# Stage 3 Completion Checklist

- [x] The constant zero benchmark covers two stations, four horizons, and same-site and cross-station targets, and saves zero/positive value grouping and occurrence indicators.
- [x] Experiment 09 Quantile versus point comparison overlays the main fixed window and uses the same target time points.
- [x] Separate partitioning of calibrations, strict purging of unreleased tags, frozen models and limited sample adjustments.
- [x] Point, quantile, interval and zero/positive indicators can all be recalculated from saved forecasts.
- [x] Three valid historical rolling tests, 24h and 168h block statistics.
- [x] Review Experiments 01–09, including key-by-key scoring readback of historical point predictions and important training reruns.
- [x] Independent computational verification and clean process replay of saved probability results.
- [x] Complete final research report, research index and Stage 4 readiness assessment.
- [x] Review {len(prior):,} historical Stage 2/3 files SHA-256, old indicators and predictions are retained.
- [x] Review the path, size and nanosecond modification time of {len(raw):,} original tree files, the archive content is not opened.
- [x] Save configurations, versions, reviewable split hashes and freeze lists.
- [x] Document time zone, coverage, group coverage, data range and time dependent constraints.

See `results/tables/stage3_final/experiment_replay_audit.csv` for reproduction review status and floating point tolerance. The final listing is `results/tables/stage3_final/final_artifact_manifest.csv`. Verification of the original archive is at the metadata level. Freeze for file manifest and SHA-256 verification, no change to file permissions.
""",
    }
    for path,text in reports.items():
        target=out/path
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(text)
    for path,frame in outputs.items():
        publish(frame,out/path)
    figures=probabilistic(out,pred,point,interval,quantiles)+baseline(out,const)
    return [*outputs,*reports,*figures]


def project_cfg():
    from stage3_context import config
    return config("config/probabilistic_forecasting.yaml")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    from shutil import copyfileobj
    with TemporaryDirectory(prefix=".stage3-report-",dir=ROOT) as tmp:
        draft=Path(tmp)
        paths=integration(draft)
        for path in paths:
            final=ROOT/path
            if args.verify:
                assert (draft/path).read_bytes()==final.read_bytes(),str(path)
            else:
                final.parent.mkdir(parents=True,exist_ok=True)
                with (draft/path).open("rb") as a,final.open("xb") as b:
                    copyfileobj(a,b)
        print(f"{'Reproduced' if args.verify else 'Published'} {len(paths)} consolidated tables, reports and plots.",flush=True)
