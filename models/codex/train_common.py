"""Chronological pooled training. Select one global policy before replaying 2026."""
import argparse
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common_form import build_features
from race_calibration import low_points
from common_model import (ROOT, RANKERS, POINT_HEADS, fit_points, fit_rank, with_rank,
                          ranking, point_forecasts, predict_common)
from project_paths import DATA
from published_inputs import event_revisions, load_publications
from race_model import read_results, SCHEDULE_COLUMNS, ENTRY_COLUMNS
from review_metrics import ENTRY_KEY, RACE_KEY

KEYS = [*ENTRY_KEY, "meeting", "finish", "points", "podium"]
TEMPS = (.60, .75, .9, 1., 1.15, 1.3, 1.5)


def earlier(rows, year, cutoff):
    return rows[rows.season.lt(year) & rows.event_date.lt(cutoff)]


def train_fold(rows, stack, year, cutoff):
    train = earlier(rows, year, cutoff)
    rankers = {key: fit_rank(train, value) for key, value in RANKERS.items()}
    past = earlier(stack, year, cutoff) if len(stack) else stack
    return dict(rankers=rankers, points=fit_points(past) if len(past) else None,
                trained_before=year, last_result=train.event_date.max(), train_entries=len(train),
                meta_entries=len(past))


def aggregate(rows, cols):
    return rows.groupby(RACE_KEY)[cols].mean().groupby(level=0).mean()


def select(oof):
    brier, mae = {}, {}
    for name in RANKERS:
        for t in TEMPS:
            key = f"{name}_{t}"
            brier[key] = (oof[key] - oof.podium.astype(float)) ** 2
    blends = {}
    for a in range(5):
        for b in range(5-a):
            w = dict(zip(POINT_HEADS, [a/4, b/4, 1-(a+b)/4]))
            key = "_".join(str(int(weight*4)) for weight in w.values())
            estimate = sum(oof[k]*weight for k, weight in w.items())
            for limit in (2, 4, 6):
                blends[key + f"_{limit}"] = (w, limit)
                mae[key + f"_{limit}"] = abs(low_points(estimate, limit) - oof.points)
    ranks = aggregate(oof.assign(**brier), list(brier)).T
    points = aggregate(oof.assign(**mae), list(mae)).T
    # Equal series weight, normalized against one fixed configuration of each head.
    ranks["relative"] = ranks.div(ranks.loc["front_1.0"]).mean(axis=1)
    points["relative"] = points.div(points.loc["4_0_0_4"]).mean(axis=1)
    name, temp = ranks.relative.idxmin().split("_")
    weights, limit = blends[points.relative.idxmin()]
    return (dict(ranking=name, temperature=float(temp), points=weights, limit=limit),
            ranks, points)


def development(rows, replay_cutoff):
    stack = pd.DataFrame()
    predictions, audit = [], []
    for year in range(2020, 2026):
        valid = rows[rows.season.eq(year)]
        cutoff = valid.cutoff_date.min().normalize()
        bundle = train_fold(rows, stack, year, cutoff)
        print(year, bundle["train_entries"], bundle["meta_entries"], flush=True)
        audit.append({k: v for k, v in bundle.items() if k not in ("rankers", "points")} |
                     dict(cutoff=cutoff))
        field = with_rank(valid, ranking(valid, bundle["rankers"]["front"]))
        stack = pd.concat([stack, field], ignore_index=True)
        if year < 2022:
            continue
        result = valid[KEYS].copy()
        for name, beta in bundle["rankers"].items():
            for t in TEMPS:
                result[f"{name}_{t}"] = ranking(valid, beta, t)[:, 1]
        predictions.append(result.assign(**point_forecasts(bundle["points"], field)))
    oof = pd.concat(predictions, ignore_index=True)
    # A previous season finale can occur after another series' opening round.
    # Apply the date fence to hyperparameter search as well as model fitting.
    available = earlier(rows, 2026, replay_cutoff)[ENTRY_KEY]
    selection_rows = oof.merge(available, validate="one_to_one")
    policy, ranks, points = select(selection_rows)
    print("Selection races:", selection_rows.groupby(RACE_KEY).ngroups, flush=True)
    ranks.to_csv(ROOT / "rank_search.csv")
    points.to_csv(ROOT / "point_search.csv")
    pd.DataFrame(audit).to_csv(ROOT / "training_dates.csv", index=False)
    nested, yearly = [], {}
    for year in range(2023, 2026):
        past = oof[oof.season < year]
        # The prior F1 finale may fall after the next Formula E opening.
        cutoff = rows.loc[rows.season.eq(year), "cutoff_date"].min().normalize()
        keys = earlier(rows, year, cutoff)[ENTRY_KEY]
        choice = select(past.merge(keys, validate="one_to_one"))[0]
        yearly[year] = choice
        nested.append(chosen(oof[oof.season == year], choice))
    pd.concat(nested).to_csv(ROOT / "nested.csv", index=False)
    (ROOT / "nested_policies.json").write_text(json.dumps(yearly, indent=2), encoding="utf8")
    chosen(oof, policy).to_csv(ROOT / "development.csv", index=False)
    print(ranks.sort_values("relative").head(4), points.sort_values("relative").head(6), policy, sep="\n")
    return stack, policy


def chosen(oof, policy):
    proba = oof[f"{policy['ranking']}_{policy['temperature']}"]
    points = sum(oof[name] * weight for name, weight in policy["points"].items())
    return oof[KEYS].assign(probability=proba, predicted_points=low_points(points, policy["limit"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Require and verify a frozen development policy.")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "policy.json"
    data = read_results(DATA / "races.csv")
    dev = data[data.season.lt(2026)]
    dev = event_revisions(dev, load_publications())
    rows = build_features(dev, dev)
    cutoff = data.loc[data.season.eq(2026), "cutoff_date"].min().normalize()
    stack, policy = development(rows, cutoff)
    if not args.replay:
        path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf8")
        return
    if json.loads(path.read_text(encoding="utf8")) != policy:
        raise ValueError("Frozen policy and recomputed development selection differ.")
    valid = event_revisions(data[data.season.eq(2026)], load_publications())
    model = train_fold(rows, stack, 2026, cutoff) | dict(policy=policy)
    joblib.dump(model, ROOT / "validation.joblib", compress=3)
    forecast = predict_common(model, valid[[*SCHEDULE_COLUMNS, *ENTRY_COLUMNS]], data)
    replay = valid[KEYS].merge(forecast[ENTRY_KEY + ["probability", "predicted_points"]],
                               validate="one_to_one", how="left")
    replay.to_csv(ROOT / "replay.csv", index=False)
    field = build_features(valid, data)
    stack = pd.concat([stack, with_rank(field, ranking(field, model["rankers"]["front"]))])
    all_rows = pd.concat([rows, field], ignore_index=True)
    release = train_fold(all_rows, stack, 2027, all_rows.event_date.max() + pd.Timedelta(days=1))
    release["policy"] = policy
    joblib.dump(release, ROOT / "release.joblib", compress=3)
    audit = {name: {k: str(bundle[k]) for k in ("trained_before", "last_result", "train_entries", "meta_entries")}
             for name, bundle in [("validation", model), ("release", release)]}
    audit["selection_cutoff"] = cutoff.isoformat()
    audit["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (path, DATA / "races.csv", DATA / "published_inputs.json")}
    (ROOT / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
