# Experiment 08 Adaptive Hybrid Charging Demand Forecast

## Research questions and settings

Experiment 07 shows that the MAE of Seasonal Naive is strong, the zero value ratios of the two sites differ significantly, and the rankings of Hurdle and Seasonal Correction vary with site, horizon, and demand group. This experiment examines whether sample-level gating can exploit this complementarity. The experts are Seasonal Naive y(t+h−24), the final clipped version of the expected Hurdle pμ, the final clipped version of the seasonal value plus the signed residual. The raw values from both experts are retained; the median Hurdle serves as an independent diagnosis. The existing 34 features, completion hour release rules, 1/3/6/24h direct prediction and boundary exclusion rules are all used.

The hybrid prediction is Σᵢwᵢŷᵢ, w≥0 and Σw=1. Equal weight is a fixed control. The static weights minimize the OOF MAE on a 0.05-interval simplex grid plus an equal-weighted shrinkage penalty λ||w−1/3||², and then select λ according to the official validation MAE. Rule gating divides high and low groups according to Hurdle's predicted probability, weights are only fitted from corresponding OOF rows, and thresholds are selected by validation MAE. Learning gating uses linear logits or 6-unit tanh layers, softmax output; inputs are expert values, occurrence probabilities, and existing historical/calendar features. Smooth the absolute error by sqrt(e²+0.01²) and add L2, the complexity and penalty are chosen according to the exact validation MAE. Linear gates start from scratch, nonlinear gates use a fixed seed. The best single expert is also selected based on the validation MAE.

## Chronological order and adaptation

The main OOF starts after the 45% warm start of the training period and is divided into 4 prediction blocks. Before the first block, the 504h prefix validation window is divided and the OOF expert configuration is selected. The relevant labels are released before the first block. Each block expands the fit with released earlier training labels, removing h−1 unreleased labels. Gating only fits OOF predictions and labels. Formal verification experts use training lines to fit, and finally experts use compliance training and validation labels to fit from scratch, and the gates are frozen. Another 3/5 OOF blocks and seeds [7, 19, 42] were used to check the sensitivity, fixing the main gate architecture and hyperparameters.

Caltech uses the complete history, and JPL and bidirectional migrations use the common history; transfer losses are compared with the Caltech or JPL site of the same calendar. Cross-site only uses the source site fitting and parameter selection, and the target site’s completed historical structure input. The single-column target pretest calibration fits three regularized logit offsets with only the released validation labels of the target station. The expert who generates this calibration input only fits the initial training of the source station, and the configuration is determined after the source station verification is completed, so this step is a retrospective calibration before the test is released. Targeted test participation post hoc scoring.

## Fixed window results

Values are MAE/RMSE and the winner is chosen from new methods, experts and controls relevant to this table. Each setting has 3,383 common target hours. The CSV also lists R², average prediction deviation, zero/positive value grouping, validation score, and relative improvement percentage; a positive value for relative improvement represents a decrease in error.

| Settings | Span | Season | Verify Best Expert | Static Optimization | Rule Gate | Full Adaptation | Minimum MAE | Minimum RMSE |
|---|---|---|---|---|---|---|---|---|
| Caltech full | 1 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.2841 / 0.5524 | 0.2814 / 0.7106 | 0.2572 / 0.5779 | Adaptive full | Static optimized |
| Caltech full | 3 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3476 / 0.6883 | 0.3331 / 0.7226 | 0.2935 / 0.6667 | Seasonal Naive | Adaptive full |
| Caltech full | 6 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3819 / 0.6579 | 0.3508 / 0.6827 | 0.3271 / 0.6681 | Seasonal Naive | Static optimized |
| Caltech full | 24 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3309 / 0.6402 | 0.2779 / 0.7026 | 0.2924 / 0.6326 | Rule gate | Adaptive full |
| JPL matched | 1 | 0.6654 / 1.3886 | 0.5614 / 1.0393 | 0.5462 / 1.0096 | 0.5289 / 1.0105 | 0.5287 / 1.0314 | Adaptive full | Static optimized |
| JPL matched | 3 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.6317 / 1.0621 | 0.5626 / 1.0542 | 0.5732 / 1.1096 | Rule gate | Rule gate |
| JPL matched | 6 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.6456 / 1.0782 | 0.6240 / 1.0789 | 0.5913 / 1.1405 | Adaptive full | Static optimized |
| JPL matched | 24 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.7351 / 1.1327 | 0.6868 / 1.1185 | 0.6187 / 1.1730 | Adaptive full | Rule gate |
| Caltech matched | 1 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.2929 / 0.5524 | 0.2822 / 0.5864 | 0.2546 / 0.5720 | Adaptive full | Static optimized |
| Caltech matched | 3 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3541 / 0.7101 | 0.3436 / 0.7494 | 0.2893 / 0.6718 | Seasonal Naive | Adaptive full |
| Caltech matched | 6 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3811 / 0.7131 | 0.3471 / 0.7104 | 0.3062 / 0.6642 | Seasonal Naive | Adaptive full |
| Caltech matched | 24 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.3587 / 0.6420 | 0.2791 / 0.7048 | 0.2907 / 0.6277 | Seasonal Naive | Adaptive full |
| Caltech → JPL | 1 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.5903 / 1.0592 | 0.5813 / 1.0746 | 0.5626 / 1.0949 | Adaptive full | Static optimized |
| Caltech → JPL | 3 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.7773 / 1.4564 | 0.7857 / 1.5271 | 0.7508 / 1.5180 | Seasonal Naive | Seasonal Naive |
| Caltech → JPL | 6 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.7059 / 1.2954 | 0.7040 / 1.3402 | 0.6693 / 1.3039 | Adaptive target-calibrated | Static optimized |
| Caltech → JPL | 24 | 0.6654 / 1.3886 | 0.6654 / 1.3886 | 0.7033 / 1.2410 | 0.6376 / 1.2975 | 0.6426 / 1.2436 | Adaptive target-calibrated | Residual clipped |
| JPL → Caltech | 1 | 0.2782 / 0.7124 | 0.3424 / 0.6254 | 0.3373 / 0.5899 | 0.2947 / 0.5683 | 0.3028 / 0.5906 | Seasonal Naive | Rule gate |
| JPL → Caltech | 3 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.6430 / 0.9991 | 0.5090 / 0.9111 | 0.4049 / 0.6746 | Seasonal Naive | Adaptive target-calibrated |
| JPL → Caltech | 6 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.6372 / 0.9993 | 0.5734 / 0.9137 | 0.3822 / 0.6495 | Seasonal Naive | Adaptive target-calibrated |
| JPL → Caltech | 24 | 0.2782 / 0.7124 | 0.2782 / 0.7124 | 0.7845 / 1.1803 | 0.7237 / 1.1794 | 0.4725 / 0.8336 | Seasonal Naive | Seasonal Naive |

The MAE advantage for Full gates over fixed windows Caltech is concentrated at 1h, with the smallest MAE reduction among the three original specialists at all four horizons at the same station at JPL. Both the Optimized static and regular gates of JPL have lower RMSE than the full gate at four horizons. Outside of fixed windows, the relative results of full gates and static weights can vary with the window, see below.

**Independent median comparison.** The main gate is mixed between the three experts scheduled for this experiment. Median Hurdle trained alone achieves lower MAE than the full gate in 19/20 fixed window settings–span. Constant-zero controls at Caltech peers were lower, and there was a bias in empirical median coverage for the Caltech p>0.5 group. Therefore MAE, RMSE, group coverage and positive demand error are checked simultaneously. See Experiment 07 supplementary report for details.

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

## Gating behavior and ablation

The table below compares the weights for the two groups of overall, true zero/positive demand (ex post only), and predicted probability. The neighbor change is the weight vector L1 distance divided by 2. The last column is the maximum proportion of hours in which an expert received at least 95% weight. The full grouped quantiles of the mean as a function of specific hours, days, and spans are in the weight summary table.

| Setting | Span | Expert with the highest weight | Mean | Seasonal zero value | Seasonal positive value | Hurdle low p | Hurdle high p | Adjacent changes | ≥95% proportion |
|---|---|---|---|---|---|---|---|---|---|
| Caltech full | 1 | Seasonal Naive | 0.79 | 0.81 | 0.69 | 0.11 | 0.33 | 0.102 | 3.5% |
| Caltech full | 3 | Seasonal Naive | 0.77 | 0.78 | 0.67 | 0.17 | 0.39 | 0.117 | 14.2% |
| Caltech full | 6 | Seasonal Naive | 0.77 | 0.79 | 0.67 | 0.15 | 0.59 | 0.127 | 25.1% |
| Caltech full | 24 | Seasonal Naive | 0.74 | 0.77 | 0.60 | 0.15 | 0.58 | 0.132 | 2.5% |
| JPL matched | 1 | Seasonal Naive | 0.44 | 0.53 | 0.26 | 0.23 | 0.37 | 0.124 | 0.0% |
| JPL matched | 3 | Hurdle clipped | 0.38 | 0.41 | 0.27 | 0.37 | 0.42 | 0.161 | 4.1% |
| JPL matched | 6 | Seasonal Naive | 0.43 | 0.43 | 0.43 | 0.33 | 0.37 | 0.169 | 3.7% |
| JPL matched | 24 | Seasonal Naive | 0.53 | 0.61 | 0.35 | 0.22 | 0.33 | 0.209 | 11.7% |
| Caltech matched | 1 | Seasonal Naive | 0.78 | 0.80 | 0.65 | 0.11 | 0.37 | 0.111 | 21.3% |
| Caltech matched | 3 | Seasonal Naive | 0.81 | 0.82 | 0.73 | 0.13 | 0.33 | 0.097 | 22.8% |
| Caltech matched | 6 | Seasonal Naive | 0.79 | 0.80 | 0.71 | 0.14 | 0.46 | 0.098 | 28.1% |
| Caltech matched | 24 | Seasonal Naive | 0.75 | 0.77 | 0.60 | 0.13 | 0.48 | 0.122 | 3.2% |
| Caltech → JPL | 1 | Seasonal Naive | 0.58 | 0.72 | 0.25 | 0.13 | 0.56 | 0.180 | 13.2% |
| Caltech → JPL | 3 | Seasonal Naive | 0.59 | 0.70 | 0.36 | 0.19 | 0.54 | 0.181 | 6.7% |
| Caltech → JPL | 6 | Seasonal Naive | 0.60 | 0.67 | 0.44 | 0.22 | 0.53 | 0.170 | 8.7% |
| Caltech → JPL | 24 | Seasonal Naive | 0.59 | 0.68 | 0.39 | 0.16 | 0.56 | 0.170 | 1.0% |
| JPL → Caltech | 1 | Seasonal Naive | 0.51 | 0.52 | 0.41 | 0.23 | 0.38 | 0.122 | 0.0% |
| JPL → Caltech | 3 | Seasonal Naive | 0.38 | 0.40 | 0.30 | 0.36 | 0.32 | 0.156 | 4.2% |
| JPL → Caltech | 6 | Seasonal Naive | 0.45 | 0.46 | 0.38 | 0.32 | 0.20 | 0.175 | 4.5% |
| JPL → Caltech | 24 | Seasonal Naive | 0.59 | 0.60 | 0.48 | 0.21 | 0.28 | 0.204 | 15.9% |

| Settings | Realistic Groups | Adaptive Improvement MAE Span | Adaptive Improvement RMSE Span |
|---|---|---|---|
| Caltech full | zero | 1/4 | 4/4 |
| Caltech full | positive | 4/4 | 4/4 |
| JPL matched | zero | 1/4 | 4/4 |
| JPL matched | positive | 4/4 | 4/4 |
| Caltech → JPL | zero | 1/4 | 4/4 |
| Caltech → JPL | positive | 3/4 | 3/4 |
| JPL → Caltech | zero | 0/4 | 2/4 |
| JPL → Caltech | positive | 4/4 | 4/4 |

Ablation uses each variant's own validation MAE options. When an expert is removed, the associated predictions and Hurdle probabilities are also removed from the gate input. After removing explicit history or calendar features, experts are still generated from the original 34 features, so these ablations target gated inputs.

| Variants | Caltech MAE outperforms full gates | Caltech RMSE | JPL MAE | JPL RMSE |
|---|---|---|---|---|
| Seasonal Naive | 3/4 | 0/4 | 0/4 | 0/4 |
| Hurdle clipped | 0/4 | 1/4 | 0/4 | 0/4 |
| Residual clipped | 0/4 | 1/4 | 0/4 | 0/4 |
| Static equal | 0/4 | 2/4 | 0/4 | 3/4 |
| Static optimized | 0/4 | 2/4 | 0/4 | 4/4 |
| Adaptive without Hurdle | 1/4 | 0/4 | 0/4 | 0/4 |
| Adaptive without Residual | 3/4 | 2/4 | 3/4 | 0/4 |
| Adaptive without history | 0/4 | 2/4 | 2/4 | 4/4 |
| Adaptive without calendar | 4/4 | 4/4 | 2/4 | 3/4 |

In the Caltech full history setting, gates that remove the explicit calendar have lower MAE and RMSE in all four horizons; the corresponding improvement in JPL is only seen in some spans. Removing Hurdle increases the MAE and RMSE of the four horizons of JPL. This result supports the role of expert complementarity and gating characteristics as a function of site.

The complementarity of each expert can be observed by the theoretical reference of line-by-line selection after the fact. This reference uses real values that have been revealed and cannot be used for deployment or parameter selection. The last three columns count the proportion of hours the expert achieved the smallest absolute error among his peers alone, and ties are not included.

| Site | Span | Post hoc best single expert MAE | Full gate MAE | Row by row expert minimum MAE | Seasonal one win | Hurdle one win | Residual one win |
|---|---|---|---|---|---|---|---|
| Caltech full | 1 | 0.2782 | 0.2572 | 0.1464 | 79.3% | 11.4% | 8.2% |
| Caltech full | 3 | 0.2782 | 0.2935 | 0.1493 | 67.9% | 17.5% | 2.2% |
| Caltech full | 6 | 0.2782 | 0.3271 | 0.1447 | 58.9% | 15.4% | 3.7% |
| Caltech full | 24 | 0.2782 | 0.2924 | 0.1716 | 70.7% | 10.9% | 6.8% |
| JPL matched | 1 | 0.5614 | 0.5287 | 0.2831 | 69.6% | 20.5% | 9.9% |
| JPL matched | 3 | 0.6160 | 0.5732 | 0.3097 | 55.8% | 22.1% | 9.7% |
| JPL matched | 6 | 0.6418 | 0.5913 | 0.3092 | 56.6% | 21.6% | 9.9% |
| JPL matched | 24 | 0.6654 | 0.6187 | 0.3478 | 56.9% | 18.4% | 12.7% |

## Robustness and error concentration

| Site | Rolling Window | Full gate beats seasonal MAE | Full gate beats seasonal RMSE | Full gate beats static MAE |
|---|---|---|---|---|
| Caltech full | R1 | 4/4 | 4/4 | 4/4 |
| Caltech full | R2 | 4/4 | 4/4 | 4/4 |
| Caltech full | R3 | 0/4 | 2/4 | 4/4 |
| JPL matched | R1 | 4/4 | 4/4 | 3/4 |
| JPL matched | R2 | 4/4 | 4/4 | 4/4 |
| JPL matched | R3 | 0/4 | 0/4 | 4/4 |

The following table counts the number of spans in which the 95% interval is completely below zero. Each set of 2500 paired moving block resamples, the main block length is 168h, and 24h is used for sensitivity analysis. The interval describes the difference under the time dependence of the current fixed window, without inter-period guarantee and multiple comparison correction.

| Settings | Baseline | 168h MAE | 168h RMSE | 24h MAE | 24h RMSE |
|---|---|---|---|---|---|
| Caltech full | Seasonal Naive | 1/4 | 4/4 | 1/4 | 2/4 |
| Caltech full | Best validation expert | 1/4 | 4/4 | 1/4 | 2/4 |
| JPL matched | Seasonal Naive | 4/4 | 4/4 | 4/4 | 4/4 |
| JPL matched | Best validation expert | 4/4 | 3/4 | 4/4 | 3/4 |
| Caltech → JPL | Seasonal Naive | 2/4 | 3/4 | 1/4 | 3/4 |
| Caltech → JPL | Best validation expert | 2/4 | 3/4 | 1/4 | 3/4 |
| JPL → Caltech | Seasonal Naive | 0/4 | 2/4 | 0/4 | 2/4 |
| JPL → Caltech | Best validation expert | 1/4 | 2/4 | 1/4 | 2/4 |

Each setting of the fixed window – the maximum range of the span test MAE between seeds is **0.000958**, and the maximum range of 3/4/5 OOF blocks is**0.012235**. The maximum absolute standardized mean difference (using OOF standard deviation) from OOF to the final test input is Caltech full 1.10, Caltech matched 0.99, Caltech → JPL 0.56, JPL matched 0.48, JPL → Caltech 0.71. This diagnostic combines period/site load changes, OOF fit sample size changes, and selected expert configuration changes and cannot be attributed to a single factor.

The iteration cap affected 4 candidates, 3 of which were selected by the validation MAE. These candidates are all in a rolling window, and the log records the selection parameters and error comparison after the upper limit is extended.

The prediction gain is divided by adjacent 168h, and the last column indicates whether the full-window MAE advantage disappears after removing the week with the largest improvement. The last block of the test that is less than a full week is measured in actual hours.

| Settings | Span | Full Window ΔMAE | Improvement Weeks | Number of Weeks | Reverse after removing best week |
|---|---|---|---|---|---|
| Caltech full | 1 | -0.02091 | 18 | 21 | No |
| Caltech full | 3 | +0.01532 | 5 | 21 | No |
| Caltech full | 6 | +0.04891 | 2 | 21 | No |
| Caltech full | 24 | +0.01429 | 3 | 21 | No |
| JPL matched | 1 | -0.13672 | 21 | 21 | No |
| JPL matched | 3 | -0.09216 | 19 | 21 | No |
| JPL matched | 6 | -0.07413 | 18 | 21 | No |
| JPL matched | 24 | -0.04666 | 18 | 21 | No |
| Caltech matched | 1 | -0.02358 | 19 | 21 | No |
| Caltech matched | 3 | +0.01112 | 6 | 21 | No |
| Caltech matched | 6 | +0.02808 | 4 | 21 | No |
| Caltech matched | 24 | +0.01250 | 3 | 21 | No |
| Caltech → JPL | 1 | -0.10281 | 20 | 21 | No |
| Caltech → JPL | 3 | +0.08545 | 2 | 21 | No |
| Caltech → JPL | 6 | +0.00391 | 9 | 21 | No |
| Caltech → JPL | 24 | -0.02277 | 15 | 21 | No |
| JPL → Caltech | 1 | +0.02467 | 7 | 21 | No |
| JPL → Caltech | 3 | +0.12679 | 1 | 21 | No |
| JPL → Caltech | 6 | +0.10404 | 1 | 21 | No |
| JPL → Caltech | 24 | +0.19437 | 0 | 21 | No |

## Cross-site difference

A positive difference indicates that the error is higher than the matching target station same-site gating. Same origin pairings share frozen expert AND gates, and the calibration branch only adds offset to the validation window estimate.

| Direction | Span | Mode | MAE | RMSE | ΔMAE | ΔRMSE |
|---|---|---|---|---|---|---|
| Caltech → JPL | 1 | source-only transfer | 0.56258 | 1.09492 | +0.03392 | +0.06357 |
| Caltech → JPL | 3 | source-only transfer | 0.75084 | 1.51798 | +0.17761 | +0.40843 |
| Caltech → JPL | 6 | source-only transfer | 0.66930 | 1.30386 | +0.07804 | +0.16340 |
| Caltech → JPL | 24 | source-only transfer | 0.64262 | 1.24356 | +0.02389 | +0.07054 |
| JPL → Caltech | 1 | source-only transfer | 0.30282 | 0.59056 | +0.04824 | +0.01860 |
| JPL → Caltech | 3 | source-only transfer | 0.40494 | 0.67462 | +0.11567 | +0.00279 |
| JPL → Caltech | 6 | source-only transfer | 0.38220 | 0.64954 | +0.07596 | -0.01471 |
| JPL → Caltech | 24 | source-only transfer | 0.47253 | 0.83364 | +0.18187 | +0.20595 |
| Caltech → JPL | 1 | target pretest calibration | 0.56265 | 1.09992 | +0.03399 | +0.06856 |
| Caltech → JPL | 3 | target pretest calibration | 0.73858 | 1.50704 | +0.16536 | +0.39748 |
| Caltech → JPL | 6 | target pretest calibration | 0.65617 | 1.30413 | +0.06491 | +0.16367 |
| Caltech → JPL | 24 | target pretest calibration | 0.63581 | 1.24489 | +0.01709 | +0.07187 |
| JPL → Caltech | 1 | target pretest calibration | 0.29857 | 0.59781 | +0.04400 | +0.02584 |
| JPL → Caltech | 3 | target pretest calibration | 0.35706 | 0.65760 | +0.06779 | -0.01422 |
| JPL → Caltech | 6 | target pretest calibration | 0.33468 | 0.63799 | +0.02844 | -0.02626 |
| JPL → Caltech | 24 | target pretest calibration | 0.41141 | 0.78588 | +0.12076 | +0.15819 |

## Applicable boundaries and follow-up research

The contribution of this study is to compare the original three prediction strategies with strict time OOF, traceable tag release, cross-site transfer and pairing error, and identify the conditions under which simple rules, static weights and instance gating produce quantifiable differences. Stratified expert and gate selection for the same official validation window may be optimistic in the verification ranking, and the explanation is based on the test results of the frozen model. All times follow the source clock, time zone and operational coverage are unknown. A value of zero means that no session was recorded, and the forecast assumes that the completion hour count is available in a timely manner. Median diagnostics can only assign positive count supports seen by training. The training periods of different rolling windows overlapped, and the evidence was still limited to two stations and the observation period.

Experiment 09 can evaluate quantile regression and quantile gradient boosting, use pinball loss to evaluate quantiles, and use separate time calibration windows to test conformal coverage and interval width. It is recommended to report separately by horizon, site and zero/positive values, and to examine coverage separately under cross-site drift. The calibrated uncertainty can be used as a subsequent gating variable.

The reproduction environment is python 3.12.10, numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, scikit-learn 1.8.0, matplotlib 3.10.8, PyYAML 6.0.3. The official verification entrance is `experiments/08_adaptive_hybrid/verify_experiment.py`. The complete clean rerun is `evaluate_models.py --verify`, the special test label for scoring will be disturbed, and the completed historical observations will still be available at the time of release.
