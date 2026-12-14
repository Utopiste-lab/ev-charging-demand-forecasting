"""Score real prefixes and measure sensitivity to paired current perturbations."""

import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
import sklearn
import torch

OUTPUT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUTPUT.parent / "session_modeling"))
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ev-charging-anomaly-matplotlib")
)

from src.full_dataset.common import sha
from src.self_supervised.datasets import View
from src.self_supervised.evaluation import attributes
from src.self_supervised.masking import channel_tensor
from src.self_supervised.pretraining import Spec, load_model, precision
from src.self_supervised.utils import CACHE, CONF, PARTS, RUNS, configuration, key_hash, setup_runtime

from review_figures import render_cases, render_summary, select_cases

SEED = 17
ALERT_BUDGET = 0.01
SYNTHETIC_LIMIT = 1000
STEP_SECONDS = 5
SIGNAL = "Current statistics"
MASK = "Missingness only"
TCN = "Masked TCN"
FORECAST = "Forecast TCN"
LOCAL = "Local waveform"
PERTURBATIONS = ("Interruption", "Upward pulse", "Oscillation")
SEVERITIES = ("mild", "strong")


def prefix_arrays(view):
    return tuple(view.data[key][view.positions] for key in ("x", "obs", "interp"))


def max_run(mask):
    run = np.zeros(len(mask), dtype=int)
    longest = np.zeros_like(run)
    for step in mask.T:
        run = (run + 1) * step
        longest = np.maximum(longest, run)
    return longest


def features(x, obs, interp):
    stage3 = attributes(x, obs, interp)
    adjacent = obs[:, :-1] & obs[:, 1:]
    jump = np.where(adjacent, np.abs(np.diff(x, axis=1)), 0)
    jump_mean = jump.sum(axis=1) / adjacent.sum(axis=1).clip(min=1)
    deviation = np.abs(np.diff(x, n=2, axis=1))
    triple_obs = adjacent[:, :-1] & adjacent[:, 1:]
    turns = np.where(triple_obs, deviation, 0).sum(axis=1)
    turns /= triple_obs.sum(axis=1).clip(min=1)
    # The Phase 4.4 attributes contain coverage fields at 9, 10 and 14.
    current = np.column_stack((
        stage3[:, :9], stage3[:, 11:14], jump.max(axis=1), jump_mean,
        turns, max_run(obs & (x <= 0.5)),
    ))
    missing = np.column_stack((
        1 - obs.mean(axis=1), interp.mean(axis=1), max_run(~obs),
        np.argmax(obs, axis=1), np.argmax(obs[:, ::-1], axis=1),
    ))
    return {SIGNAL: current, MASK: missing}


def local_waveform(x, observed):
    """Find large short excursions with directly observed, similar flanks."""
    sums = []
    for values in (observed, np.where(observed, x, 0.0), np.where(observed, x**2, 0.0)):
        sums.append(np.pad(values.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0))))
    count, total, squared = sums
    flank = 6
    best = np.zeros(len(x))
    start = np.full(len(x), -1)
    duration = np.zeros(len(x), dtype=int)
    records = np.arange(len(x))
    for width in (2, 4, 8, 12):
        left = np.arange(x.shape[1] - 2 * flank - width + 1)
        center = left + flank
        right = center + width
        end = right + flank
        n_left = count[:, center] - count[:, left]
        n_center = count[:, right] - count[:, center]
        n_right = count[:, end] - count[:, right]
        valid = (n_left >= 5) & (n_right >= 5) & (n_center >= np.ceil(width * 0.75))
        left_mean = (total[:, center] - total[:, left]) / n_left.clip(min=1)
        right_mean = (total[:, end] - total[:, right]) / n_right.clip(min=1)
        left_var = (squared[:, center] - squared[:, left]) / n_left.clip(min=1) - left_mean**2
        right_var = (squared[:, end] - squared[:, right]) / n_right.clip(min=1) - right_mean**2
        level = (left_mean + right_mean) / 2
        center_total = total[:, right] - total[:, center]
        center_squared = squared[:, right] - squared[:, center]
        residual = (center_squared - 2 * level * center_total) / n_center.clip(min=1) + level**2
        noise = np.sqrt(np.maximum((left_var + right_var) / 2, 0))
        penalty = 1 + noise + np.abs(left_mean - right_mean)
        scores = np.where(valid, np.sqrt(np.maximum(residual, 0)) / penalty, 0)
        winner = scores.argmax(axis=1)
        value = scores[records, winner]
        improved = value > best
        best[improved] = value[improved]
        start[improved] = center[winner[improved]]
        duration[improved] = width
    return best[:, None], start * STEP_SECONDS, duration * STEP_SECONDS


def embed(x, obs, interp, model, scale, cfg, device, amp):
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), cfg["batch_size"]):
            span = slice(start, start + cfg["batch_size"])
            current, observed, interpolated = (
                torch.from_numpy(array[span]).to(device) for array in (x, obs, interp)
            )
            data, pooling = channel_tensor(
                current, observed, interpolated, torch.zeros_like(observed), scale, "full",
            )
            with precision(device, amp):
                _, vectors = model.encoder(data, pooling)
            chunks.append(vectors.float().cpu().numpy())
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite frozen representation")
    return result


def archived_embedding(spec, view):
    path = RUNS / spec.name / f"embeddings_{view.part}.npz"
    with np.load(path, allow_pickle=False) as saved:
        keys = pd.Index(saved["record_id"])
        positions = keys.get_indexer(view.ids)
        if (positions < 0).any():
            raise ValueError(f"Frozen representation is missing records in {path}")
        vectors = saved["embedding"][positions]
    if vectors.shape != (len(view), 64) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid representations in {path}")
    return vectors


def embedding_features(spec, view, arrays, encoder, runtime):
    model, scale = encoder
    cfg, device, amp = runtime
    saved = archived_embedding(spec, view)
    subset = slice(0, min(256, len(view)))
    replay = embed(*(array[subset] for array in arrays), model, scale, cfg, device, amp)
    max_delta = float(np.abs(saved[subset] - replay).max())
    # Keep real and perturbed vectors at the same inference precision.
    if np.array_equal(saved[subset], replay) and amp:
        return saved, "archive", max_delta
    return embed(*arrays, model, scale, cfg, device, amp), "replayed", max_delta


def validate_views(views):
    earlier_keys = set()
    earlier_groups = set()
    previous_end = None
    for part, view in views.items():
        index = view.index
        keys = set(view.ids)
        groups = set(index.duplicate_group_id.dropna())
        if len(keys) != len(view) or earlier_keys & keys or earlier_groups & groups:
            raise ValueError(f"Overlapping records or related groups in {view.site}/{part}")
        if previous_end is not None and previous_end >= index.first_timestamp_us.min():
            raise ValueError(f"Time partitions overlap in {view.site}/{part}")
        earlier_keys.update(keys)
        earlier_groups.update(groups)
        previous_end = index.last_timestamp_us.max()


def fit_detectors(train, validation):
    detectors = {}
    for method, data in validation.items():
        detector = None
        if method != LOCAL:
            detector = IsolationForest(
                n_estimators=200, max_samples=1024, random_state=SEED, n_jobs=4,
            ).fit(train[method])
        scores = anomaly_scores(detector, data)
        count = int(len(scores) * ALERT_BUDGET)
        threshold = float(np.sort(scores)[len(scores) - count - 1])
        detectors[method] = detector, threshold, scores
    return detectors


def anomaly_scores(detector, data):
    return data[:, 0] if detector is None else -detector.score_samples(data)


def test_scores(view, matrices, detectors, metadata, cohort):
    scores = []
    summaries = []
    for method, (detector, threshold, validation) in detectors.items():
        raw = anomaly_scores(detector, matrices[method])
        alert = raw > threshold
        sorted_validation = np.sort(validation)
        percentile = np.searchsorted(sorted_validation, raw, side="right") / len(validation)
        rows = metadata.assign(
            cohort=cohort, site=view.site, method=method, score=raw,
            validation_percentile=percentile, alert=alert,
        ).sort_values(["score", "record_id"], ascending=[False, True], ignore_index=True)
        scores.append(rows.assign(rank=np.arange(1, len(rows) + 1)))
        summaries.append(dict(
            cohort=cohort, site=view.site, method=method, threshold=threshold,
            validation_n=len(validation), validation_alerts=int((validation > threshold).sum()),
            validation_alert_rate=float((validation > threshold).mean()), test_n=len(view),
            test_alerts=int(alert.sum()), test_alert_rate=float(alert.mean()),
            score_missingness_spearman=float(spearmanr(raw, metadata.missing_fraction).statistic),
            missing_fraction_alert=float(metadata.loc[alert, "missing_fraction"].mean()),
            missing_fraction_all=float(metadata.missing_fraction.mean()),
        ))
    return pd.concat(scores, ignore_index=True), summaries


def sample_stable_records(x, obs, metadata, site):
    values = sliding_window_view(x, 22, axis=1)
    direct = sliding_window_view(obs, 22, axis=1)
    stable = direct.all(axis=2) & (values.min(axis=2) >= 4) & (np.ptp(values, axis=2) <= 1.5)
    rng = np.random.default_rng(SEED + (site == "JPL"))
    eligible = np.flatnonzero(stable.any(axis=1))
    shuffled = metadata.iloc[rng.permutation(eligible)].copy()
    shuffled["sampling_group"] = shuffled.duplicate_group_id.fillna(shuffled.record_id)
    selected = shuffled.drop_duplicates("sampling_group").index.to_numpy()[:SYNTHETIC_LIMIT]
    starts = np.array([rng.choice(np.flatnonzero(stable[index])) + 5 for index in selected])
    if not len(selected):
        raise ValueError(f"No directly observed stable prefixes at {site}")
    return selected, starts, len(eligible)


def perturb(x, obs, starts, kind, severity):
    """Change only observed samples inside a stable region of a test prefix."""
    if kind == "Interruption":
        offsets = np.arange(8)
        delta = None
        factor = 0.4 if severity == "mild" else 0.05
    elif kind == "Upward pulse":
        offsets = np.arange(2)
        delta = 3 if severity == "mild" else 8
    else:
        offsets = np.array([0, 1, 4, 5, 8, 9])
        delta = None
        factor = 0.65 if severity == "mild" else 0.2
    rows = np.arange(len(x))[:, None]
    columns = starts[:, None] + offsets
    if not obs[rows, columns].all():
        raise ValueError("Synthetic current would modify a non-observed step")
    result = x.copy()
    if delta is None:
        result[rows, columns] *= factor
    else:
        result[rows, columns] += delta
    return result


def synthetic_scores(view, arrays, metadata, natural_scores, detectors, encoders, runtime, cohort):
    x, obs, interp = arrays
    indices, starts, eligible = sample_stable_records(x, obs, metadata, view.site)
    orig, direct, interpolated = x[indices], obs[indices], interp[indices]
    records = metadata.iloc[indices].record_id.to_numpy()
    natural = natural_scores.pivot(index="record_id", columns="method", values="score")
    summaries, details = [], []
    for kind in PERTURBATIONS:
        for severity in SEVERITIES:
            changed = perturb(orig, direct, starts, kind, severity)
            synthetic = features(changed, direct, interpolated)
            synthetic[LOCAL], _, _ = local_waveform(changed, direct)
            for method, (model, scale) in encoders.items():
                synthetic[method] = embed(changed, direct, interpolated, model, scale, *runtime)
            for method, (detector, threshold, _) in detectors.items():
                baseline = natural.loc[records, method].to_numpy()
                scores = anomaly_scores(detector, synthetic[method])
                if method == MASK and not np.array_equal(baseline, scores):
                    raise ValueError("Signal-only perturbation changed the missingness control")
                original_alert = baseline > threshold
                alert = scores > threshold
                new_alert = ~original_alert & alert
                summaries.append(dict(
                    cohort=cohort, site=view.site, method=method, perturbation=kind,
                    severity=severity, eligible_test_records=eligible, paired_n=len(records),
                    original_alert_rate=original_alert.mean(), synthetic_alert_rate=alert.mean(),
                    new_alert_rate_among_original_nonalerts=new_alert.sum() / (~original_alert).sum()
                    if (~original_alert).any() else np.nan,
                    score_increased_rate=(scores > baseline).mean(),
                ))
                details.append(pd.DataFrame(dict(
                    cohort=cohort, site=view.site, record_id=records, method=method,
                    perturbation=kind, severity=severity, event_start_second=starts * STEP_SECONDS,
                    original_score=baseline, synthetic_score=scores,
                    original_alert=original_alert, synthetic_alert=alert,
                )))
    return summaries, pd.concat(details, ignore_index=True)


def run_site(site, cohort, specs, runtime):
    print(f"{site} / {cohort}: loading chronological cohorts", flush=True)
    cfg, device, _ = runtime
    view_cohort = "A" if cohort == "strict_prefix" else "B"
    views = {part: View(site, part, view_cohort) for part in PARTS}
    validate_views(views)
    encoders = {method: load_model(spec, cfg, device) for method, spec in specs.items()}
    sources = {}

    def matrices(part, arrays):
        output = features(*arrays)
        for method, spec in specs.items():
            output[method], source_mode, delta = embedding_features(
                spec, views[part], arrays, encoders[method], runtime,
            )
            sources[f"{part}/{method}"] = dict(mode=source_mode, replay_max_abs_delta=delta)
        return output

    train = matrices("train", prefix_arrays(views["train"]))
    validation_arrays = prefix_arrays(views["validation"])
    validation = matrices("validation", validation_arrays)
    validation[LOCAL], _, _ = local_waveform(*validation_arrays[:2])
    detectors = fit_detectors(train, validation)
    test = views["test"]
    arrays = prefix_arrays(test)
    meta = test.index[["record_id", "duplicate_group_id", "first_timestamp_us"]].copy()
    meta["missing_fraction"] = 1 - arrays[1].mean(axis=1)
    meta["interpolated_fraction"] = arrays[2].mean(axis=1)
    print(f"{site} / {cohort}: scoring {len(test):,} real prefixes and paired perturbations", flush=True)
    test_matrices = matrices("test", arrays)
    test_matrices[LOCAL], start, duration = local_waveform(*arrays[:2])
    meta["local_event_start_second"] = np.where(start >= 0, start, np.nan)
    meta["local_event_duration_second"] = np.where(duration > 0, duration, np.nan)
    scores, real_summary = test_scores(test, test_matrices, detectors, meta, cohort)
    synthetic_summary, paired = synthetic_scores(
        test, arrays, meta, scores, detectors, encoders, runtime, cohort,
    )
    case_meta = pd.DataFrame()
    if cohort == "strict_prefix":
        case_meta = select_cases(scores, site, SIGNAL, TCN, MASK, LOCAL, SEED)
        render_cases(case_meta, test.ids, arrays, OUTPUT / "figures")
    provenance = dict(
        site=site, cohort=cohort, spec={method: spec.name for method, spec in specs.items()},
        partitions={part: dict(records=len(view), ordered_id_sha256=key_hash(view.ids))
                    for part, view in views.items()},
        embedding_sources=sources,
    )
    return real_summary, synthetic_summary, scores, paired, case_meta, provenance


def main():
    tables, figures = OUTPUT / "tables", OUTPUT / "figures"
    for folder in (tables, figures):
        folder.mkdir(exist_ok=True)
    cfg = configuration()
    device, amp = setup_runtime(cfg, SEED)
    print(f"Frozen TCN inference: {device}; bfloat16 autocast: {amp}", flush=True)
    modes = []
    for site in cfg["sites"]:
        masked = Spec(site, "TCN", SEED)
        forecast = Spec(site, "TCN", SEED, cohort="B", objective="forecast")
        modes.append(run_site(site, "strict_prefix", {TCN: masked}, (cfg, device, amp)))
        modes.append(run_site(site, "matched_h10", {TCN: masked, FORECAST: forecast},
                              (cfg, device, amp)))
    real, synthetic, scores, paired, cases, inputs = zip(*modes)
    real_table = pd.DataFrame([row for mode in real for row in mode])
    synthetic_table = pd.DataFrame([row for mode in synthetic for row in mode])
    for name, table in {
        "real_alert_summary.csv": real_table,
        "synthetic_summary.csv": synthetic_table,
        "real_scores.csv": pd.concat(scores, ignore_index=True),
        "synthetic_pairs.csv": pd.concat(paired, ignore_index=True),
        "review_sample.csv": pd.concat(cases, ignore_index=True),
    }.items():
        table.to_csv(tables / name, index=False)
    render_summary(real_table, synthetic_table, figures)
    manifest = dict(
        protocol=dict(seed=SEED, alert_budget=ALERT_BUDGET, paired_limit_per_site=SYNTHETIC_LIMIT,
                      device=str(device), bfloat16=amp, python=sys.version,
                      sklearn=sklearn.__version__, numpy=np.__version__, pytorch=torch.__version__,
                      exploratory_after_initial_test=[LOCAL]),
        frozen_files={
            path.relative_to(OUTPUT.parent).as_posix(): sha(path)
            for path in [
                CONF,
                *(CACHE / site / part / "ready.json" for site in cfg["sites"] for part in PARTS),
                *(RUNS / run / filename
                  for run in sorted({name for item in inputs for name in item["spec"].values()})
                  for filename in ("best.pt", *(f"embeddings_{part}.npz" for part in PARTS))),
            ]
        },
        inputs=inputs,
    )
    (OUTPUT / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print("Finished both sites and both cohorts.", flush=True)


if __name__ == "__main__":
    main()
