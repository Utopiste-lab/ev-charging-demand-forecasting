# Session-Level Current Anomaly Detection: Results

Frozen TCN embeddings identify review candidates that differ from those selected by current statistics, but show no consistent detection advantage for the short synthetic perturbations tested here. An exploratory local waveform score was most sensitive to simulated interruptions at both sites. Current statistics performed best on strong repeated fluctuations at JPL.

## Data and thresholds

The experiment retains the existing 5-second grid, strict 10-minute prefixes, chronological partitions, and linked-record groups. The primary test contains 1,915 Caltech records and 6,396 JPL records: 8,311 in total. Site-specific Isolation Forests compare current statistics, 64-dimensional frozen masked-reconstruction TCN embeddings, and missingness-only features. Thresholds are calibrated separately on each site's validation records at an approximately 1% alert budget. The local waveform score measures how strongly a short segment departs from the current levels on either side, using the same validation alert budget.

Synthetic evaluation uses 1,000 test records per site with stable directly measured segments. Each record receives two severities of interruption, upward pulse, and oscillation. Methods use identical perturbations and retain the original observation masks. Recorded-test alerts are review candidates; these records have no confirmed equipment-fault labels.

## Alerts on recorded test data

| Method | Caltech: 1,915 records | JPL: 6,396 records |
| --- | ---: | ---: |
| Current statistics | 93 (4.86%) | 65 (1.02%) |
| Masked TCN | 95 (4.96%) | 40 (0.63%) |
| Missingness only | 84 (4.39%) | 76 (1.19%) |
| Local waveform | 10 (0.52%) | 31 (0.48%) |

Both signal-based Isolation Forests flagged approximately 5% of Caltech test records, showing that validation-calibrated alert rates can shift at test time. The methods agreed on 89 Caltech records and 18 JPL records. The TCN additionally flagged 6 and 22 records, respectively. Records flagged by the missingness-only control had mean missing-direct-observation fractions of 16.7% at Caltech and 17.0% at JPL, compared with 1.3% at each site across all strict prefixes. See the [summary](tables/real_alert_summary.csv), [rankings](tables/real_scores.csv), and [alert-rate figure](figures/real_alert_rates.png).

## Detection of synthetic perturbations

The table reports total alert rates after strong perturbations. Each denominator is 1,000 paired records per site and perturbation, including records already flagged before modification.

| Method | Caltech interruption | Caltech upward pulse | Caltech oscillation | JPL interruption | JPL upward pulse | JPL oscillation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current statistics | 1.0% | 0.5% | 0.9% | 3.2% | 1.0% | 16.4% |
| Masked TCN | 0.2% | 0.3% | 0.2% | 1.4% | 0.2% | 1.2% |
| Missingness only | 2.7% | 2.7% | 2.7% | 0.5% | 0.5% | 0.5% |
| Local waveform | **33.0%** | 0.4% | **2.6%** | **40.7%** | 0.3% | 12.4% |

- Among records not originally flagged, the local waveform score newly flagged **32.7% at Caltech and 40.5% at JPL** after strong interruptions. Neither severity of upward pulse produced new alerts at either site.
- Missingness-only scores were identical before and after every perturbation. Its alerts in the table were already present in the original records, confirming that the current perturbations retained the observation masks.
- On the matched cohort with usable telemetry during the subsequent 10 minutes, a forecasting-pretrained TCN achieved detection rates of 0.3%–0.7% across the six perturbation settings and two sites. Pretraining objectives that help future-current prediction require separate evaluation for anomaly detection.

See the [complete synthetic metrics](tables/synthetic_summary.csv), [primary-cohort figure](figures/synthetic_strict_prefix.png), and [matched-cohort figure](figures/synthetic_matched_h10.png).

## Alert budget and review workload

This analysis fixes the primary cohort, local waveform scores, and paired test records while varying the threshold. Every threshold is calibrated on the site's original validation records. Evaluation measures strong simulated-interruption detection and the fraction of unmodified test records sent for review.

| Validation alert budget | Caltech strong-interruption detection | JPL strong-interruption detection | Caltech recorded-test alert rate | JPL recorded-test alert rate |
| --- | ---: | ---: | ---: | ---: |
| 1% | 33.0% | 40.7% | 0.52% | 0.48% |
| 2% | 57.2% | 51.1% | 1.41% | 1.28% |
| **5%** | **70.8%** | **76.9%** | **4.23% (81 records)** | **3.50% (224 records)** |
| 10% | 72.6% | 90.2% | 9.82% | 7.08% |

A 5% budget allocates approximately five reviews per hundred validation records. Relative to the 1% budget, strong-interruption detection increases by **37.8 and 36.2 percentage points** at Caltech and JPL. Among paired records initially unflagged at the 5% threshold, **69.9% and 76.3%** are newly flagged after strong interruptions. Total detection rates for mild interruptions are 39.3% and 42.7%; upward pulses still produce no new alerts. Recorded-test alert rates measure review workload rather than confirmed fault prevalence. See the [budget figure](figures/alert_budget_tradeoff.png) and [complete metrics](tables/alert_budget_tradeoff.csv).

## Case review

| Record ID suffix | Selection | Pattern in the first 10 minutes |
| --- | --- | --- |
| Caltech `d1b6f64f` | Masked TCN alert; current statistics and missingness control unflagged | After approximately 3 minutes, current falls in steps from about 6 A to 0.9 A and stays low for the rest of the window. |
| JPL `df97631b` | Masked TCN alert; current statistics and missingness control unflagged | No missing direct observations. Current remains near zero for approximately 7.5 minutes, then rises to about 31 A. |
| JPL `bbd32e08` | Masked TCN and current-statistics alerts | No missing direct observations. A short period near 8 A is followed by measured zero current through the end of the window. |
| JPL `be5bf458` | Local-waveform-only alert | No missing direct observations. Around minute 8, current briefly falls from above 30 A to near zero and recovers. The local score selects a 20-second segment starting at 485 seconds. |

These waveforms explain the patterns selected by each method. Establishing the causes of delayed starts, low current, or zero current requires equipment status, original pilot-current measurements, and other supporting evidence. See the [Caltech cases](figures/review_caltech.png), [JPL cases](figures/review_jpl.png), and [sample index](tables/review_sample.csv).

## Conclusions and limitations

At a 5% validation alert budget, the local waveform score flagged 70.8% of strong simulated interruptions at Caltech and 76.9% at JPL. It sent 4.23% and 3.50% of recorded test prefixes for review, respectively.

The primary comparison uses one pretraining seed, and perturbations are confined to stable segments with consecutive direct measurements. The local waveform baseline was added after the initial test analysis, so its results on the same test set are exploratory. Recorded-test alerts and synthetic detection rates describe screening behavior. Evaluating equipment-fault identification requires independent test data and corroborated fault labels.
