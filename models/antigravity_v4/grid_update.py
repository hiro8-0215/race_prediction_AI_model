import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from plackett_luce import sample_pl_race_outcomes
from race_model import read_results
from rating_model import FEATURES, as_marginals, fit_ratings, rating_features
from train_models import race_metrics


GRID_SERIES = ("f1", "formula_e", "nascar")
GRID_METHODS = ("grid_logit", "grid_rank", "grid_pl", "grid_blend", "grid_order")
GRID_COLUMNS = (*FEATURES, "grid_pct", "grid_front_row", "grid_top_five", "grid_jump", "grid_available", "grid_slot")


def grid_coverage(entries):
    valid = entries.grid_position.gt(0) & entries.grid_position.notna()
    return valid.groupby([entries.season, entries["round"]]).transform("mean")


def field_grid(entries, base):
    grid = entries.grid_position
    groups = [entries.season, entries["round"]]
    count = grid.gt(0).groupby(groups).transform("sum")
    # Vacant or missing slots can arise after qualifying. Normalize using the
    # known field size, and let the model handle unknown slots explicitly.
    width = pd.concat([grid.groupby(groups).transform("max"), count], axis=1).max(axis=1).clip(lower=3)
    pct = ((width + 0.5 - grid) / width).clip(0, 1).where(grid.gt(0))
    result = base.copy()
    result["grid_pct"] = pct
    result["grid_front_row"] = grid.between(1, 2).astype(float)
    result["grid_top_five"] = grid.between(1, 5).astype(float)
    result["grid_jump"] = pct - base.grid_short
    result["grid_available"] = grid.gt(0).astype(float)
    result["grid_slot"] = np.log1p(grid.where(grid.gt(0)))
    return result


def grid_forecasts(bundle, entries, features):
    columns = list(bundle.get("columns", GRID_COLUMNS))
    values = features[columns].to_numpy(dtype=float)
    prior = features.points_recent.to_numpy()
    with threadpool_limits(limits=2):
        logistic = bundle["logistic"].decision_function(values)
        rank = bundle["ranker"].booster_.predict(values, num_threads=2)
        points = (prior + bundle["ridge"].predict(values)).clip(0, 1) * bundle["scale"]
    out = {
        "grid_logit": (as_marginals(entries, logistic), points),
        "grid_rank": (as_marginals(entries, rank), points),
        "grid_blend": (as_marginals(entries, 0.55 * logistic + 0.45 * rank), points),
        "grid_order": (as_marginals(entries, 5 * features.grid_pct.fillna(0).to_numpy()), prior * bundle["scale"]),
    }
    if "pl_weights" in bundle:
        x_pl = np.clip(bundle["pl_prep"].transform(values), -4.0, 4.0)
        pl_scores = x_pl @ bundle["pl_weights"]
        out["grid_pl"] = sample_pl_race_outcomes(entries, pl_scores, bundle["points_table"], for_season=False)
    return out


def summarize_prior(previous, replay):
    comparison = previous.merge(replay[["season", "round", "driver_id"]], on=["season", "round", "driver_id"],
                                validate="one_to_one")
    if len(comparison) != len(replay):
        raise ValueError("Pre-race and grid forecasts have different entrant sets.")
    groups = comparison[comparison.predicted_top3].groupby("round").podium.agg(["mean", "size"])
    if not groups["size"].eq(3).all():
        raise ValueError("Expected three pre-race selections for every compared event.")
    return float(groups["mean"].mean())


def run_series(data, config, previous, prior_rolling, root):
    series, test = config["series"], config["test_season"]
    print(f"{series}: checking published starting-grid coverage", flush=True)
    data = data.copy()
    data["field_size"] = data.groupby(["season", "round"]).driver_id.transform("size")
    covered = data[grid_coverage(data).ge(0.8) & data.season.le(test)]
    features = field_grid(covered, rating_features(covered, data))
    validation, replays, predictions = [], [], []
    for year in sorted(prior_rolling.season.unique()):
        fold = covered[covered.season == year]
        training = covered[covered.season < year]
        model = fit_ratings(training, features, GRID_COLUMNS)
        for method, (p, pts) in grid_forecasts(model, fold, features.loc[fold.index]).items():
            validation.append(dict(series=series, season=int(year), method=method, **race_metrics(fold, p, pts)))
    validation = pd.DataFrame(validation)
    winner = validation.groupby("method")[["top3_hit_rate", "brier"]].mean().sort_values(
        ["top3_hit_rate", "brier"], ascending=[False, True]).index[0]
    hold = covered[covered.season.eq(test)]
    model = fit_ratings(covered[covered.season < test], features, GRID_COLUMNS)
    for method, (p, pts) in grid_forecasts(model, hold, features.loc[hold.index]).items():
        replays.append(dict(series=series, season=test, method=method, **race_metrics(hold, p, pts)))
        view = hold[["season", "series", "round", "event", "event_date", "driver_id", "driver", "grid_position", "points", "podium"]]
        result = view.assign(probability=p, predicted_points=pts, method=method)
        ordered = result.sort_values(["round", "probability", "predicted_points", "driver_id"],
                                     ascending=[True, False, False, True])
        result["predicted_top3"] = result.index.isin(ordered.groupby("round").head(3).index)
        predictions.append(result)
    metrics = pd.DataFrame(replays).set_index("method")
    prior = previous[previous.method.eq(config["podium_method"])]
    before = summarize_prior(prior, hold)
    mean_validation = validation[validation.method.eq(winner)].top3_hit_rate.mean()
    old_validation = prior_rolling[prior_rolling.method.eq(config["podium_method"])].top3_hit_rate.mean()
    points_prior = previous[previous.method.eq(config["points_method"])].merge(
        hold[["season", "round", "driver_id"]], on=["season", "round", "driver_id"], validate="one_to_one")
    before_points = (points_prior.predicted_points - points_prior.points).abs().mean()
    prior_points_dev = prior_rolling[prior_rolling.method.eq(config["points_method"])].points_mae.mean()
    use_points = bool(validation[validation.method.eq(winner)].points_mae.mean() < prior_points_dev
                      and winner != "grid_order")
    use_podium = bool(mean_validation > old_validation)
    enabled = use_podium or use_points
    selection = {"series": series, "trained_before": test, "method": winner, "enabled": enabled,
                 "use_grid_podium": use_podium,
                 "race_count": int(hold["round"].nunique()), "available_races": int(data[data.season.eq(test)]["round"].nunique()),
                 "prerace_dev_hit": float(old_validation), "grid_dev_hit": float(mean_validation),
                 "prerace_replay_hit": float(before), "grid_replay_hit": float(metrics.loc[winner, "top3_hit_rate"]),
                 "order_only_replay_hit": float(metrics.loc["grid_order", "top3_hit_rate"]),
                 "prerace_replay_points_mae": float(before_points), "grid_replay_points_mae": float(metrics.loc[winner, "points_mae"]),
                 "use_grid_points": use_points,
                 "deployed_replay_hit": float(metrics.loc[winner, "top3_hit_rate"] if use_podium else before),
                 "deployed_replay_points_mae": float(metrics.loc[winner, "points_mae"] if use_points else before_points)}
    joblib.dump(dict(model=model, selection=selection), root / "validation_models" / f"{series}.joblib", compress=3)
    if enabled:
        release = fit_ratings(covered, features, GRID_COLUMNS)
        joblib.dump(dict(model=release, selection={**selection, "trained_before": test + 1}),
                    root / "deployment" / f"{series}.joblib", compress=3)
    print(json.dumps(selection, ensure_ascii=False), flush=True)
    return validation, metrics.reset_index(), pd.concat(predictions, ignore_index=True), selection


def main():
    parser = argparse.ArgumentParser(description="Validate an explicitly post-qualifying grid update")
    parser.add_argument("--data", type=Path, default=Path("data/races_with_history.csv"))
    parser.add_argument("--reference", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, default=Path("output/improved/grid"))
    args = parser.parse_args()
    for folder in ("validation_models", "deployment"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    raw = read_results(args.data)
    previous = pd.read_csv(args.reference / "race_predictions.csv", dtype={"driver_id": str}, low_memory=False)
    old_roll = pd.read_csv(args.reference / "rolling_metrics.csv")
    settings = json.loads((args.reference / "selection.json").read_text(encoding="utf-8"))
    frames, selections = [[], [], []], []
    for config in settings:
        series = config["series"]
        if series not in GRID_SERIES:
            continue
        result = run_series(raw[raw.series == series], config, previous[previous.series == series],
                            old_roll[old_roll.series == series], args.output)
        for collection, frame in zip(frames, result[:3], strict=True):
            collection.append(frame)
        selections.append(result[3])
    for name, collection in zip(("rolling_metrics", "replay_metrics", "replay_predictions"), frames, strict=True):
        pd.concat(collection, ignore_index=True).to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(args.output / "comparison.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
