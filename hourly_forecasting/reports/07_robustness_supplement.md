# Experiment 07 Supplementary verification

The original experiment saves the official fixed window results. This supplement supplements the out-of-time evidence with three equal-length rolling tests at each of the two sites. The three pre-fixed test starting points are 2020-01-04 00:00:00, 2020-02-15 00:00:00, 2020-03-28 00:00:00 (source clock). The calendar training, verification, and testing lengths of each window are 365, 42, and 42 days respectively. The three tests do not overlap with each other and all end before the official test. The training periods overlap, so window comparison is still dependent. All methods aligned for 1,008 target hours per window, site, and span. Ridge, Random Forest, and Gradient Boosting use existing training protocols, and search uses a pre-fixed subset of original candidates.

## Stability of each window

The following table lists the number of spans that the truncation method improves over Seasonal Naive. The cross-window count for each site–method was denominated with 12 window–span combinations, with each combination scored independently. R1–R3 in the table lists the MAE improvement numbers for each window.

| Site | Method | MAE Improvement | RMSE Improvement | R1 MAE | R2 MAE | R3 MAE |
|---|---|---|---|---|---|---|
| Caltech full | Hurdle clipped | 8/12 | 9/12 | 4/4 | 4/4 | 0/4 |
| Caltech full | Residual clipped | 5/12 | 9/12 | 3/4 | 2/4 | 0/4 |
| JPL matched | Hurdle clipped | 7/12 | 8/12 | 4/4 | 3/4 | 0/4 |
| JPL matched | Residual clipped | 8/12 | 8/12 | 4/4 | 4/4 | 0/4 |

Caltech's window-by-window correction diagnostics are shown in the table below. The deviation is the forecast minus the true mean; the deterioration ratio is calculated as the number of hours in which the absolute error of the clipped residual model exceeds the seasonal baseline for the same hour.

| Window | Span | Corrected bias | Seasonal bias | Fraction with increased error |
|---|---|---|---|---|
| R1 | 1 | -0.0512 | -0.0278 | 65.6% |
| R1 | 3 | +0.0978 | -0.0278 | 54.0% |
| R1 | 6 | +0.1000 | -0.0278 | 54.7% |
| R1 | 24 | +0.0825 | -0.0278 | 66.9% |
| R2 | 1 | +0.1117 | +0.0417 | 68.4% |
| R2 | 3 | +0.1847 | +0.0417 | 59.1% |
| R2 | 6 | +0.2213 | +0.0417 | 61.6% |
| R2 | 24 | +0.2503 | +0.0417 | 71.6% |
| R3 | 1 | +0.1424 | +0.0010 | 94.5% |
| R3 | 3 | +0.1487 | +0.0010 | 87.0% |
| R3 | 6 | +0.2425 | +0.0010 | 92.1% |
| R3 | 24 | +0.5247 | +0.0010 | 97.1% |

The lowest error model for each window is as follows. Different windows have different load levels and the raw absolute errors should be interpreted within the same window.

| Site | Window | Span | Minimum MAE | Minimum RMSE |
|---|---|---|---|---|
| Caltech full | R1 | 1 | Hurdle median | Hurdle clipped |
| Caltech full | R1 | 3 | Hurdle median | Random Forest |
| Caltech full | R1 | 6 | Hurdle median | Hurdle clipped |
| Caltech full | R1 | 24 | Hurdle median | Gradient Boosting |
| JPL matched | R1 | 1 | Residual clipped | Residual clipped |
| JPL matched | R1 | 3 | Residual clipped | Residual clipped |
| JPL matched | R1 | 6 | Residual clipped | Residual clipped |
| JPL matched | R1 | 24 | Residual clipped | Random Forest |
| Caltech full | R2 | 1 | Hurdle median | Random Forest |
| Caltech full | R2 | 3 | Hurdle median | Random Forest |
| Caltech full | R2 | 6 | Hurdle median | Random Forest |
| Caltech full | R2 | 24 | Hurdle median | Hurdle clipped |
| JPL matched | R2 | 1 | Hurdle median | Residual clipped |
| JPL matched | R2 | 3 | Hurdle median | Hurdle clipped |
| JPL matched | R2 | 6 | Hurdle median | Hurdle clipped |
| JPL matched | R2 | 24 | Hurdle median | Hurdle clipped |
| Caltech full | R3 | 1 | Hurdle median | Hurdle median |
| Caltech full | R3 | 3 | Hurdle median | Hurdle median |
| Caltech full | R3 | 6 | Seasonal Naive | Seasonal Naive |
| Caltech full | R3 | 24 | Seasonal Naive | Hurdle median |
| JPL matched | R3 | 1 | Hurdle median | Seasonal Naive |
| JPL matched | R3 | 3 | Seasonal Naive | Seasonal Naive |
| JPL matched | R3 | 6 | Seasonal Naive | Seasonal Naive |
| JPL matched | R3 | 24 | Seasonal Naive | Seasonal Naive |

## Fixed window pairwise block resampling

Do a linear moving-block bootstrap according to the common target key of each pair of predictions, and resample pairs of consecutive blocks each time and intercept them to the original length. 2,500 runs per group, main analysis 168h, sensitivity 24h. RMSE first calculates the mean square error within each sample and then takes the square root. CSV records observation difference, bootstrap mean difference, 95% percentile interval, and winning proportion. The table below only counts the number of intervals that are completely below zero. Results depend on the current test window, block length, and approximate stationarity, and multiple comparisons are descriptive.

| Settings | Methods | Indicators | 168h interval improvement | 24h interval improvement |
|---|---|---|---|---|
| Caltech full | Hurdle clipped | MAE | 0/4 | 0/4 |
| Caltech full | Hurdle clipped | RMSE | 2/4 | 1/4 |
| Caltech full | Residual clipped | MAE | 0/4 | 0/4 |
| Caltech full | Residual clipped | RMSE | 1/4 | 1/4 |
| JPL matched | Hurdle clipped | MAE | 2/4 | 1/4 |
| JPL matched | Hurdle clipped | RMSE | 3/4 | 2/4 |
| JPL matched | Residual clipped | MAE | 1/4 | 1/4 |
| JPL matched | Residual clipped | RMSE | 4/4 | 4/4 |
| Caltech matched | Hurdle clipped | MAE | 0/4 | 0/4 |
| Caltech matched | Hurdle clipped | RMSE | 2/4 | 2/4 |
| Caltech matched | Residual clipped | MAE | 0/4 | 0/4 |
| Caltech matched | Residual clipped | RMSE | 1/4 | 1/4 |
| Caltech → JPL | Hurdle clipped | MAE | 1/4 | 1/4 |
| Caltech → JPL | Hurdle clipped | RMSE | 2/4 | 2/4 |
| Caltech → JPL | Residual clipped | MAE | 1/4 | 1/4 |
| Caltech → JPL | Residual clipped | RMSE | 2/4 | 2/4 |
| JPL → Caltech | Hurdle clipped | MAE | 0/4 | 0/4 |
| JPL → Caltech | Hurdle clipped | RMSE | 1/4 | 1/4 |
| JPL → Caltech | Residual clipped | MAE | 0/4 | 0/4 |
| JPL → Caltech | Residual clipped | RMSE | 1/4 | 1/4 |

## MAE-Directed Hurdle

Occurrence probabilities follow the Experiment 07 occurrence classifier selected for the corresponding window. Fitting a multiclass random forest using only released positive demand training rows estimates a conditionally positive probability mass function on the observed integer support. If p≤0.5, the minimum median is 0. Otherwise use q=1−0.5/p, taking the integer at which the conditionally positive CDF first reaches q. Each row verifies that the unconditional CDF is less than 0.5 before the median and reaches 0.5 at the median. Saves the CDF on both sides of the selected position. Finite samples, training support upper bounds, and calibration errors in probability of occurrence all affect estimates. This variant serves as an independent comparison of distribution diagnostics, with the master mix remaining as originally planned for the three experts.

| Fixed window settings | Median better than expected MAE | Median better than expected RMSE | Median better than Seasonal Naive MAE |
|---|---|---|---|
| Caltech full | 4/4 | 3/4 | 4/4 |
| JPL matched | 3/4 | 1/4 | 4/4 |
| Caltech → JPL | 4/4 | 3/4 | 4/4 |
| JPL → Caltech | 4/4 | 4/4 | 4/4 |

| Same site | Real demand group | Median is better than expectation MAE | Median is better than expectation RMSE |
|---|---|---|---|
| Caltech full | zero | 4/4 | 4/4 |
| Caltech full | positive | 0/4 | 0/4 |
| JPL matched | zero | 4/4 | 4/4 |
| JPL matched | positive | 0/4 | 0/4 |

Here are the frequencies of actual labels strictly below the predicted median and no higher than the predicted median. For calibrated discrete medians, 0.5 should fall somewhere in between; group coverage is sample diagnostic only. When the number of samples in the positive prediction group is small, it is not appropriate to certify the conditional distribution accordingly.

| Same site | Span | Probability group | Hours | Actual lower than actual higher | Actual not higher than |
|---|---|---|---|---|---|
| Caltech full | 1 | All | 3383 | 0.009 | 0.871 |
| Caltech full | 1 | p>0.5 | 46 | 0.674 | 0.870 |
| Caltech full | 3 | All | 3383 | 0.020 | 0.873 |
| Caltech full | 3 | p>0.5 | 85 | 0.776 | 0.941 |
| Caltech full | 6 | All | 3383 | 0.050 | 0.881 |
| Caltech full | 6 | p>0.5 | 217 | 0.774 | 0.949 |
| Caltech full | 24 | All | 3383 | 0.051 | 0.887 |
| Caltech full | 24 | p>0.5 | 265 | 0.653 | 0.894 |
| JPL matched | 1 | All | 3383 | 0.043 | 0.747 |
| JPL matched | 1 | p>0.5 | 604 | 0.242 | 0.475 |
| JPL matched | 3 | All | 3383 | 0.053 | 0.759 |
| JPL matched | 3 | p>0.5 | 738 | 0.243 | 0.486 |
| JPL matched | 6 | All | 3383 | 0.055 | 0.754 |
| JPL matched | 6 | p>0.5 | 651 | 0.284 | 0.524 |
| JPL matched | 24 | All | 3383 | 0.073 | 0.783 |
| JPL matched | 24 | p>0.5 | 729 | 0.340 | 0.569 |

To discern the impact of the zero value scale on the MAE, a post hoc diagnostic control with a fixed output of 0 was added. This comparison requires no estimation. Caltech peers have 4/4 horizons with a median Hurdle MAE above constant zero. Caltech's p>0.5 group has 4/4 horizons where actual values are below the predicted median more than half the time. The calculation of the median of the estimated distribution was verified and the empirical conditional distribution still had calibration bias in these subgroups.

| Settings | Span | Median MAE | Median RMSE | Constant zero MAE | Constant zero RMSE | Full gate MAE |
|---|---|---|---|---|---|---|
| Caltech full | 1 | 0.182678 | 0.565016 | 0.177949 | 0.565539 | 0.257248 |
| Caltech full | 3 | 0.198049 | 0.597066 | 0.177949 | 0.565539 | 0.293472 |
| Caltech full | 6 | 0.218150 | 0.609803 | 0.177949 | 0.565539 | 0.327065 |
| Caltech full | 24 | 0.203370 | 0.574356 | 0.177949 | 0.565539 | 0.292448 |
| JPL matched | 1 | 0.596512 | 1.350491 | 0.745492 | 1.664428 | 0.528661 |
| JPL matched | 3 | 0.565770 | 1.285219 | 0.745492 | 1.664428 | 0.573223 |
| JPL matched | 6 | 0.587644 | 1.311853 | 0.745492 | 1.664428 | 0.591255 |
| JPL matched | 24 | 0.533550 | 1.207793 | 0.745492 | 1.664428 | 0.618722 |
| Caltech matched | 1 | 0.182974 | 0.567366 | 0.177949 | 0.565539 | 0.254577 |
| Caltech matched | 3 | 0.203665 | 0.624412 | 0.177949 | 0.565539 | 0.289271 |
| Caltech matched | 6 | 0.212238 | 0.609803 | 0.177949 | 0.565539 | 0.306236 |
| Caltech matched | 24 | 0.202187 | 0.572294 | 0.177949 | 0.565539 | 0.290654 |
| Caltech → JPL | 1 | 0.524682 | 1.146780 | 0.745492 | 1.664428 | 0.562580 |
| Caltech → JPL | 3 | 0.623116 | 1.384642 | 0.745492 | 1.664428 | 0.750836 |
| Caltech → JPL | 6 | 0.639965 | 1.448597 | 0.745492 | 1.664428 | 0.669295 |
| Caltech → JPL | 24 | 0.609223 | 1.269134 | 0.745492 | 1.664428 | 0.642616 |
| JPL → Caltech | 1 | 0.183860 | 0.570224 | 0.177949 | 0.565539 | 0.302821 |
| JPL → Caltech | 3 | 0.243275 | 0.639382 | 0.177949 | 0.565539 | 0.404945 |
| JPL → Caltech | 6 | 0.258351 | 0.679065 | 0.177949 | 0.565539 | 0.382196 |
| JPL → Caltech | 24 | 0.213716 | 0.596819 | 0.177949 | 0.565539 | 0.472528 |

Both sites use source clocks, time zones and actual operational coverage are unknown. A value of zero indicates zero archive sessions. The above conclusions apply to archived records and their selected time windows.
