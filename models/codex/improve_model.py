import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from race_model import SERIES, read_results
from rating_model import OUTCOMES, fit_ratings, rate_candidates, rating_features
from train_models import race_metrics

from project_paths import DATA


def best_candidate(validation, old_validation, baseline_method, metric, higher, test, old_test):
    wide = validation.pivot(index="season", columns="method", values=metric).sort_index()
    prior = old_validation[old_validation.method == baseline_method].set_index("season")[metric].reindex(wide.index)
    if prior.isna().any():
        raise ValueError(f"Incomplete previous-run comparison for {baseline_method}.")
    sign = 1 if higher else -1
    delta = (wide.sub(prior, axis=0) * sign)
    winner = delta.mean().idxmax()
    yearly = delta[winner]
    carry = sign * (test.loc[winner, metric] - old_test.loc[baseline_method, metric])
    promote = bool(yearly.mean() > 1e-9 and (yearly > 1e-9).sum() >= 2)
    return {"candidate": winner, "previous_method": baseline_method,
            "rolling_change": float(yearly.mean()), "rolling_seasons_improved": int((yearly > 1e-9).sum()),
            "replay_change": float(carry), "promoted": promote}


def assess_series(data, reference, old_metrics, old_roll, out):
    series, test_season = reference["series"], reference["test_season"]
    print(f"{series}: building pre-race ratings", flush=True)
    features = rating_features(data, data)
    validation, summaries = [], []
    for season in sorted(old_roll.season.unique()):
        print(f"{series}: {season} forward validation", flush=True)
        train = data[data.season < season]
        held = data[data.season == season]
        models = fit_ratings(train, features)
        for method, (probability, points) in rate_candidates(models, held, features.loc[held.index]).items():
            validation.append(dict(series=series, season=int(season), method=method,
                                   **race_metrics(held, probability, points)))
    holdout = data[data.season == test_season]
    bundle = fit_ratings(data[data.season < test_season], features)
    holdout_rows = []
    for method, (probability, points) in rate_candidates(bundle, holdout, features.loc[holdout.index]).items():
        summaries.append(dict(series=series, season=test_season, method=method,
                              **race_metrics(holdout, probability, points)))
        columns = ["series", "season", "round", "event", "event_date", "cutoff_date", "driver_id", "driver", "podium", "points"]
        prediction = holdout[columns].assign(method=method, probability=probability, predicted_points=points)
        best = prediction.sort_values(["round", "probability", "predicted_points", "driver_id"],
                                      ascending=[True, False, False, True]).groupby("round").head(3)
        prediction["predicted_top3"] = prediction.index.isin(best.index)
        holdout_rows.append(prediction)
    development, replay = pd.DataFrame(validation), pd.DataFrame(summaries)
    replay_index = replay.set_index("method")
    choices = dict(series=series, trained_before=test_season,
                   podium=best_candidate(development, old_roll, reference["podium_method"], "top3_hit_rate", True,
                                         replay_index, old_metrics),
                   points=best_candidate(development, old_roll, reference["points_method"], "points_mae", False,
                                         replay_index, old_metrics))
    joblib.dump(dict(model=bundle, choices=choices), out / "validation_models" / f"{series}.joblib", compress=3)
    if any(choices[target]["promoted"] for target in ("podium", "points")):
        deployment = fit_ratings(data, features)
        joblib.dump(dict(model=deployment, choices={**choices, "trained_before": int(data.season.max()) + 1}),
                    out / "deployment" / f"{series}.joblib", compress=3)
    print(series, json.dumps(choices, ensure_ascii=False), flush=True)
    return development, replay, pd.concat(holdout_rows, ignore_index=True), choices


def main():
    parser = argparse.ArgumentParser(description="Compare historical performance ratings under the original pre-race cutoff")
    parser.add_argument("--data", type=Path, default=DATA / "races_with_history.csv")
    parser.add_argument("--reference", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, default=Path("output/improved"))
    parser.add_argument("--series", nargs="+", choices=SERIES, default=SERIES)
    args = parser.parse_args()
    for folder in ("validation_models", "deployment"):
        (args.output / folder).mkdir(exist_ok=True, parents=True)
    data = read_results(args.data)
    data["field_size"] = data.groupby(["series", "season", "round"]).driver_id.transform("size")
    reference = json.loads((args.reference / "selection.json").read_text(encoding="utf-8"))
    old_metrics = pd.read_csv(args.reference / "race_metrics.csv")
    old_validation = pd.read_csv(args.reference / "rolling_metrics.csv")
    all_frames = [[], [], []]
    choices = []
    for config in reference:
        series = config["series"]
        if series not in args.series:
            continue
        result = assess_series(data[data.series == series], config,
                               old_metrics[old_metrics.series == series].set_index("method"),
                               old_validation[old_validation.series == series], args.output)
        for collection, frame in zip(all_frames, result[:3], strict=True):
            collection.append(frame)
        choices.append(result[3])
    for name, collection in zip(("rolling_metrics", "replay_metrics", "replay_predictions"), all_frames, strict=True):
        pd.concat(collection, ignore_index=True).to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (args.output / "selection.json").write_text(json.dumps(choices, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
