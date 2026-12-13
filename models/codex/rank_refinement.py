import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.special import logit

from model_training import BASELINE, build_features, make_preprocessor
from podium import podium_marginals
from race_model import read_results

from project_paths import DATA


METHOD = "race_ranker"


def fit_ranker(frame):
    ordered = frame.sort_values(["season", "round", "driver_id"])
    labels = np.select([ordered.finish.eq(1), ordered.finish.eq(2), ordered.finish.eq(3),
                        ordered.finish.between(4, 6), ordered.finish.between(7, 10)], [5, 4, 3, 2, 1], default=0)
    prep = make_preprocessor(ordered, "lightgbm")
    model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=5, learning_rate=0.035,
                       n_estimators=140, num_leaves=12, min_child_samples=18, reg_lambda=2,
                       random_state=21, n_jobs=2, verbosity=-1)
    model.fit(prep.fit_transform(ordered), labels, group=ordered.groupby(["season", "round"], sort=False).size())
    return prep, model


def scores(bundle, frame):
    prep, model = bundle
    raw = pd.Series(model.booster_.predict(prep.transform(frame), num_threads=2), index=frame.index)
    races = [frame.season, frame["round"]]
    mean = raw.groupby(races, sort=False).transform("mean")
    return ((raw - mean) / raw.groupby(races, sort=False).transform("std").fillna(1).clip(lower=0.2)).clip(-4, 4)


def probabilities(frame, relative, score_weight):
    # Use the previous form as a prior while letting relative ranking evidence
    # reorder the field. The resulting podium marginals add to three per race.
    base = logit(np.clip(frame.form_baseline.to_numpy(), 0.035, 0.92))
    score = score_weight * relative.to_numpy() + (1 - score_weight) * base
    return podium_marginals(frame, score)


def measured(frame, probability, points):
    # Use the same tie-break and race-average metric as the model comparison.
    ranked = frame.assign(probability=probability, predicted_points=points).sort_values(
        ["season", "round", "probability", "predicted_points", "driver_id"], ascending=[True, True, False, False, True])
    picks = ranked.groupby(["season", "round"], sort=False).head(3)
    return ranked, picks.index, float(picks.podium.mean()), float(np.square(frame.podium - probability).mean())


def choose_weight(previous):
    # No estimate can use a prediction from the current validation or test season.
    if not previous:
        return 0.35
    prior = pd.concat(previous, ignore_index=True)
    return min((0.15, 0.35, 0.6, 0.85), key=lambda w: np.square(
        prior.podium - probabilities(prior, prior.relative_strength, w)).mean())


def select_with_stability(options, metric, higher):
    table = options.pivot(index="season", columns="method", values=metric)
    sign = 1 if higher else -1
    delta = (table - table[BASELINE].to_numpy()[:, None]) * sign
    mean = delta.mean()
    enough = mean > (delta.std(ddof=1) / np.sqrt(len(table))).fillna(np.inf)
    return mean[enough].idxmax() if enough.any() else BASELINE


def run(data, output):
    settings = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    rolling = pd.read_csv(output / "rolling_metrics.csv")
    held = pd.read_csv(output / "race_predictions.csv", dtype={"driver_id": str})
    summaries = pd.read_csv(output / "race_metrics.csv")
    rolling = rolling[rolling.method.ne(METHOD)]
    held = held[held.method.ne(METHOD)]
    summaries = summaries[summaries.method.ne(METHOD)]
    additions, validation, comparisons = [], [], []
    for config in settings:
        series = config["series"]
        test = config["test_season"]
        print(f"{series}: checking race-level ranking", flush=True)
        frame = build_features(data[data.series == series])
        cv = []
        previous = []
        for year in sorted(rolling.loc[rolling.series.eq(series), "season"].unique()):
            train = frame[frame.season < year]
            valid = frame[frame.season == year].copy()
            valid["relative_strength"] = scores(fit_ranker(train), valid)
            p = probabilities(valid, valid.relative_strength, choose_weight(previous))
            _, _, rate, brier = measured(valid, p, valid.points_baseline)
            cv.append(dict(series=series, season=year, method=METHOD, races=valid["round"].nunique(),
                           top3_hit_rate=rate, brier=brier, points_mae=float("nan"),
                           random_top3_hit_rate=(3 / valid.drop_duplicates("round").field_size).mean()))
            previous.append(valid)
        past = pd.concat([rolling[rolling.series == series], pd.DataFrame(cv)], ignore_index=True)
        # Require at least a one-standard-error improvement over the prior in the
        # forward seasons before replacing it in the deployment recommendation.
        podium = select_with_stability(past, "top3_hit_rate", higher=True)
        points_method = select_with_stability(past[past.method.ne(METHOD)], "points_mae", higher=False)
        config["best_learned_podium"] = past[past.method.ne(BASELINE)].groupby("method").top3_hit_rate.mean().idxmax()
        config["best_learned_points"] = past[~past.method.isin([BASELINE, METHOD])].groupby("method").points_mae.mean().idxmin()
        config.update(podium_method=podium, points_method=points_method)
        bundle = fit_ranker(frame[frame.season < test])
        weight = choose_weight(previous)
        artifact_path = output / "models" / f"{series}.joblib"
        artifact = joblib.load(artifact_path)
        artifact.update(race_ranker=bundle, ranker_weight=weight, podium_method=podium, points_method=points_method)
        joblib.dump(artifact, artifact_path, compress=3)
        test_rows = frame[frame.season == test].copy()
        p = probabilities(test_rows, scores(bundle, test_rows), weight)
        _, picks, rate, brier = measured(test_rows, p, test_rows.points_baseline)
        test_rows["probability"] = p
        test_rows["predicted_top3"] = test_rows.index.isin(picks)
        old = held[held.series.eq(series)]
        test_rows[["event_date", "cutoff_date"]] = test_rows[["event_date", "cutoff_date"]].apply(
            lambda date: date.dt.strftime("%Y-%m-%d"))
        additions.append(test_rows.assign(method=METHOD, predicted_points=float("nan"))[old.columns])
        baseline = summaries[summaries.series.eq(series) & summaries.method.eq(BASELINE)].iloc[0]
        comparisons.append(dict(series=series, method=METHOD, races=test_rows["round"].nunique(),
                                top3_hit_rate=rate, brier=brier, hit_delta_pp=100 * (rate - baseline.top3_hit_rate),
                                random_top3_hit_rate=baseline.random_top3_hit_rate))
        validation.extend(cv)
        print(f"{series}: selected podium={podium}; selected points={points_method}; "
              f"ranker held-out podium={rate:.3f}", flush=True)
    (output / "selection.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat([rolling, pd.DataFrame(validation)], ignore_index=True).to_csv(output / "rolling_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat([held, *additions], ignore_index=True).to_csv(output / "race_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat([summaries, pd.DataFrame(comparisons)], ignore_index=True).to_csv(output / "race_metrics.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="Benchmark a grouped race ranker against the baseline and four forecast families")
    parser.add_argument("--data", type=Path, default=DATA / "races.csv")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    run(read_results(args.data), args.output)


if __name__ == "__main__":
    main()
