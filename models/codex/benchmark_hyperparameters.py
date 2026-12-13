"""Compare race forecast capacity and training settings on chronological folds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier, MLPRegressor
from threadpoolctl import threadpool_limits

from model_training import SCALES, build_features, lightgbm_settings, make_preprocessor
from podium import reconcile_podium
from published_inputs import event_revisions, load_publications
from race_model import SERIES, read_results
from review_metrics import ENTRY_KEY, RACE_KEY, event_scores
from tune_race_models import REFERENCE, TUNED_ROOT, method_rows, read_predictions

from project_paths import DATA


OUTPUT = Path("output/hyperparameter_study")
SEED = 21
TREE_DEFAULT = "lgbm_default"
MLP_DEFAULT = "mlp_default"
MLP_SETTINGS = dict(hidden_layer_sizes=(32, 16), alpha=0.12, batch_size=128,
                    max_iter=130, learning_rate_init=0.002, n_iter_no_change=14)
TREE_SETTINGS = {
    TREE_DEFAULT: {},
    **{f"lgbm_rate_{rate}": {"learning_rate": rate} for rate in (0.025, 0.030, 0.040, 0.05)},
    **{f"lgbm_trees_{count}": {"n_estimators": count} for count in (120, 180, 225, 300, 600)},
    **{f"lgbm_leaves_{leaves}": {"num_leaves": leaves} for leaves in (7, 12, 20, 31, 63)},
    **{f"lgbm_min_child_{count}": {"min_child_samples": count} for count in (12, 26)},
    **{f"lgbm_lambda_{penalty}": {"reg_lambda": penalty} for penalty in (0.5, 2.0)},
    "lgbm_slow_300": {"learning_rate": 0.02, "n_estimators": 300},
    "lgbm_slow_600": {"learning_rate": 0.012, "n_estimators": 600},
}
NETWORK_SETTINGS = {
    MLP_DEFAULT: {},
    **{f"mlp_rate_{rate}": {"learning_rate_init": rate} for rate in (0.001, 0.0015, 0.0025, 0.003)},
    **{f"mlp_epochs_{epochs}": {"max_iter": epochs} for epochs in (65, 100, 160, 260)},
    "mlp_alpha_0.06": {"alpha": 0.06},
    "mlp_alpha_0.24": {"alpha": 0.24},
    "mlp_batch_64": {"batch_size": 64},
    "mlp_width_64_32": {"hidden_layer_sizes": (64, 32)},
    "mlp_width_128_64_32": {"hidden_layer_sizes": (128, 64, 32)},
    "mlp_slow_260": {"learning_rate_init": 0.001, "max_iter": 260},
}
METRICS = ("points_mae", "brier", "top3_hit_rate")
CONTROL = {**dict.fromkeys(TREE_SETTINGS, TREE_DEFAULT), **dict.fromkeys(NETWORK_SETTINGS, MLP_DEFAULT)}


def candidate_scores(valid, name, points, probability=None):
    if probability is None:
        error = np.abs(points - valid.points.to_numpy())
        scores = valid[RACE_KEY].assign(points_mae=error).groupby(RACE_KEY).mean()
    else:
        scores = event_scores(valid.assign(predicted_points=points, probability=probability))
    return scores.reset_index().assign(method=name)


def score_tree_settings(train, valid, scale, residual):
    preprocessor = make_preprocessor(train, "lightgbm")
    x_train, x_valid = preprocessor.fit_transform(train), preprocessor.transform(valid)
    train_anchor = train.points_baseline.to_numpy() if residual else 0
    valid_anchor = valid.points_baseline.to_numpy() if residual else 0
    target = (train.points.to_numpy() - train_anchor) / scale
    groups = {}
    for name, overrides in TREE_SETTINGS.items():
        settings = lightgbm_settings(SEED) | overrides
        count = settings.pop("n_estimators")
        groups.setdefault(tuple(sorted(settings.items())), []).append((name, count))
    rows, stats, forecasts = [], [], {}
    for settings, candidates in groups.items():
        max_trees = max(count for _, count in candidates)
        start = perf_counter()
        model = LGBMRegressor(objective="regression_l1", n_estimators=max_trees, **dict(settings))
        model.fit(x_train, target)
        fit_seconds = perf_counter() - start
        for name, count in candidates:
            raw = model.booster_.predict(x_valid, num_iteration=count, num_threads=2)
            points = np.clip(raw * scale + valid_anchor, 0, scale)
            rows.append(candidate_scores(valid, name, points))
            stats.append(dict(method=name, points_steps=min(count, model.n_estimators_), podium_steps=None,
                              fit_seconds=fit_seconds, shared_tree_fit_max=max_trees))
            forecasts[name] = points
    return rows, stats, forecasts


def score_network_settings(train, valid, scale):
    preprocessor = make_preprocessor(train, "mlp")
    x_train, x_valid = preprocessor.fit_transform(train), preprocessor.transform(valid)
    target = train.points.to_numpy() / scale
    rows, stats, forecasts = [], [], {}
    for name, overrides in NETWORK_SETTINGS.items():
        settings = MLP_SETTINGS | overrides | {"random_state": SEED}
        start = perf_counter()
        reg = MLPRegressor(**settings).fit(x_train, target)
        clf = MLPClassifier(**settings).fit(x_train, train.podium)
        fit_seconds = perf_counter() - start
        points = np.clip(reg.predict(x_valid) * scale, 0, scale)
        probability = reconcile_podium(valid, np.clip(clf.predict_proba(x_valid)[:, 1], 0.001, 0.999))
        rows.append(candidate_scores(valid, name, points, probability))
        stats.append(dict(method=name, points_steps=reg.n_iter_, podium_steps=clf.n_iter_, fit_seconds=fit_seconds))
        forecasts[name] = (points, probability)
    return rows, stats, forecasts


def reference_rows(valid, saved, method):
    observed = valid.set_index(ENTRY_KEY)[["points", "podium"]].sort_index()
    rows = method_rows(saved, method).set_index(ENTRY_KEY).sort_index()
    pd.testing.assert_frame_equal(observed, rows[["points", "podium"]], check_dtype=False)
    return rows.reindex(pd.MultiIndex.from_frame(valid[ENTRY_KEY])).reset_index()


def study_series(series, results, reference, current_points, saved_trees):
    case = REFERENCE / series
    year = reference["test_season"]
    history = read_predictions(case / "models" / f"{series}_race_folds.csv")
    replay = read_predictions(case / "race_predictions.csv")
    trees_forward, trees_replay = (table[table.series.eq(series)] for table in saved_trees)
    tree_control = "lightgbm_residual_l1" if series in ("f1", "wrc") else "lightgbm_l1"
    features = build_features(results[results.season.le(year)])
    scores, fits, checks = [], [], []
    with threadpool_limits(limits=1, user_api="blas"), catch_warnings():
        filterwarnings("ignore", category=ConvergenceWarning)
        for validation_year in (*sorted(history.season.unique()), year):
            train = features[features.season.lt(validation_year)]
            valid = features[features.season.eq(validation_year)]
            saved = replay if validation_year == year else history[history.season.eq(validation_year)]
            saved_tree = trees_replay if validation_year == year else trees_forward[trees_forward.season.eq(validation_year)]
            incumbent_points = reference_rows(valid, saved if series == "wrc" else saved_tree, current_points)
            incumbent_podium = reference_rows(valid, saved, reference["podium_method"])
            podium_scores = event_scores(incumbent_podium).drop(columns="points_mae")
            points_scores = event_scores(incumbent_points.assign(probability=0.0))[["points_mae"]]
            incumbent = points_scores.join(podium_scores).reset_index().assign(method="incumbent")
            print(f"{series} {validation_year}: {len(train)} training entries", flush=True)
            tree_scores, tree_stats, tree_predictions = score_tree_settings(train, valid, SCALES[series],
                                                                           tree_control.endswith("residual_l1"))
            network_scores, network_stats, network_predictions = score_network_settings(train, valid, SCALES[series])
            expected_tree = reference_rows(valid, saved_tree, tree_control)
            expected_mlp = reference_rows(valid, saved, "mlp")
            mlp_points, mlp_probability = network_predictions[MLP_DEFAULT]
            errors = dict(
                tree_points=float(np.max(np.abs(tree_predictions[TREE_DEFAULT] - expected_tree.predicted_points))),
                mlp_points=float(np.max(np.abs(mlp_points - expected_mlp.predicted_points))),
                mlp_probability=float(np.max(np.abs(mlp_probability - expected_mlp.probability))),
            )
            if max(errors.values()) > 1e-8:
                raise ValueError(f"{series} {validation_year}: archived controls could not be reproduced: {errors}")
            checks.append(dict(series=series, season=int(validation_year), **errors))
            meetings = valid[[*RACE_KEY, "meeting"]].drop_duplicates()
            scores.append(pd.concat([incumbent, *tree_scores, *network_scores], ignore_index=True).merge(
                meetings, on=RACE_KEY, validate="many_to_one"))
            fits.extend(dict(series=series, season=int(validation_year), **stats) for stats in tree_stats + network_stats)
    print(f"{series}: finished {len(checks)} seasons", flush=True)
    return pd.concat(scores, ignore_index=True), pd.DataFrame(fits), checks


def compare_cases(before, after, metric):
    keys = [*RACE_KEY, "meeting"]
    paired = before.set_index(keys)[[metric]].join(after.set_index(keys)[metric].rename("candidate"), how="outer")
    if paired.empty or paired.isna().any().any() or paired.index.has_duplicates:
        raise ValueError("The two methods must forecast the same races for every comparison.")
    delta = paired.candidate - paired[metric]
    blocks = delta.groupby(level=["series", "season", "meeting"]).agg(["sum", "size"])
    low = high = np.nan
    if len(blocks) >= 2:
        rng = np.random.default_rng(42)
        samples = rng.integers(0, len(blocks), size=(5000, len(blocks)))
        means = blocks["sum"].to_numpy()[samples].sum(axis=1) / blocks["size"].to_numpy()[samples].sum(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
    return dict(metric=metric, races=len(delta), meetings=len(blocks), before=paired[metric].mean(),
                after=paired.candidate.mean(), difference=delta.mean(), ci95_low=low, ci95_high=high)


def select_chronologically(all_scores, replay_year):
    plan = (
        ("tree_points", "points_mae", TREE_SETTINGS),
        ("mlp_points", "points_mae", NETWORK_SETTINGS),
        ("best_points", "points_mae", CONTROL),
        ("mlp_podium", "brier", NETWORK_SETTINGS),
    )
    picked, comparisons = [], []
    for series, frame in all_scores.groupby("series", sort=False):
        development = sorted(frame.loc[frame.season.lt(replay_year), "season"].unique())
        for strategy, objective, candidates in plan:
            chosen = []
            for year in (*development[2:], replay_year):
                past = frame[frame.season.lt(year) & frame.method.isin(candidates)]
                order = past.groupby("method")[objective].mean().sort_values(kind="stable")
                method = order.index[0]
                picked.append(dict(series=series, season=year, strategy=strategy, method=method,
                                   selection_through=int(past.season.max()), prior_mean=order.iloc[0]))
                chosen.append(frame[frame.season.eq(year) & frame.method.eq(method)])
            selected = pd.concat(chosen, ignore_index=True)
            metrics = ("brier", "top3_hit_rate") if objective == "brier" else (objective,)
            for period, subset in selected.groupby(np.where(selected.season.lt(replay_year), "walk_forward", "replay")):
                for metric in metrics:
                    incumbent = frame[frame.season.isin(subset.season) & frame.method.eq("incumbent")]
                    comparisons.append(dict(series=series, period=period, strategy=strategy,
                                            **compare_cases(incumbent, subset, metric)))
    return pd.DataFrame(picked), pd.DataFrame(comparisons)


def fixed_comparisons(scores, replay_year):
    comparisons = []
    groups = scores.assign(period=np.where(scores.season.lt(replay_year), "development", "replay"))
    for (series, period), rows in groups.groupby(["series", "period"], sort=False):
        by_method = dict(tuple(rows.groupby("method", sort=False)))
        for method, control in CONTROL.items():
            metrics = ("points_mae",) if control == TREE_DEFAULT else METRICS
            for metric in metrics:
                for reference in dict.fromkeys(("incumbent", control)):
                    comparisons.append(dict(series=series, period=period, method=method, reference=reference,
                                            **compare_cases(by_method[reference], by_method[method], metric)))
    return pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs="+", choices=SERIES, default=SERIES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.series)) != len(args.series):
        parser.error("Use at least one worker and list each series once.")
    results = event_revisions(read_results(DATA / "races.csv"), load_publications())
    original = {row["series"]: row for row in json.loads((REFERENCE / "selection.json").read_text(encoding="utf-8"))}
    tuned = json.loads((TUNED_ROOT / "selection.json").read_text(encoding="utf-8"))["points"]
    points = {row["series"]: row["method"] for row in tuned}
    trees = tuple(read_predictions(TUNED_ROOT / f"points_{part}_predictions.csv") for part in ("forward", "replay"))
    years = {original[series]["test_season"] for series in args.series}
    if len(years) != 1:
        raise ValueError("The study requires a common replay year.")
    replay_year = years.pop()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(args.series))) as pool:
        tasks = [pool.submit(study_series, series, results[results.series.eq(series)], original[series], points[series],
                             tuple(table[table.series.eq(series)] for table in trees)) for series in args.series]
        cases = [item.result() for item in tasks]
    scores = pd.concat([case[0] for case in cases], ignore_index=True)
    picks, selected = select_chronologically(scores, replay_year)
    fixed = fixed_comparisons(scores, replay_year)
    output = OUTPUT if tuple(args.series) == SERIES else OUTPUT / "subsets" / "-".join(args.series)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"race_scores": scores, "fixed_comparisons": fixed, "chronological_choices": picks,
              "selected_comparisons": selected, "fit_diagnostics": pd.concat([case[1] for case in cases])}
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    controls = [check for case in cases for check in case[2]]
    metadata = dict(seed=SEED, replay_year=replay_year, tree_defaults=lightgbm_settings(SEED), tree_overrides=TREE_SETTINGS,
                    mlp_defaults=MLP_SETTINGS, mlp_overrides=NETWORK_SETTINGS, archived_controls=controls,
                    seconds=perf_counter() - start)
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(scores)} race-method scores to {output}", flush=True)


if __name__ == "__main__":
    main()
