"""Compare paired grid forecasts and lock each target on past races."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from grid_update import GRID_COLUMNS, GRID_SERIES, field_grid, grid_coverage, grid_forecasts
from published_inputs import available_at, load_publications
from race_model import read_results
from rating_model import fit_ratings, rating_features
from review_metrics import ENTRY_KEY, paired_events

from project_paths import DATA


def prerace_rows(frame, choices):
    podium = frame[frame.method.eq(choices["podium"])].copy()
    points = frame[frame.method.eq(choices["points"])].set_index(ENTRY_KEY).predicted_points
    if "predicted_top3" not in podium:
        ranks = podium.sort_values(["season", "round", "probability", "predicted_points", "driver_id"],
                                  ascending=[True, True, False, False, True])
        selected = ranks.groupby(["season", "round"], sort=False).head(3).index
        podium["predicted_top3"] = podium.index.isin(selected)
    return podium.assign(predicted_points=points.reindex(pd.MultiIndex.from_frame(podium[ENTRY_KEY])).to_numpy(),
                         method="prerace_selected")


def paired_grid(rows):
    cohorts = dict(tuple(rows.groupby("method", sort=False)))
    estimates = []
    for reference in ("prerace_selected", "grid_order"):
        for method, candidate in cohorts.items():
            if method != reference:
                estimates.append(paired_events(cohorts[reference], candidate).assign(reference=reference, method=method))
    return pd.concat(estimates, ignore_index=True)


def pick_grid(comparison):
    hit = comparison[comparison.metric.eq("top3_hit_rate")]
    raw_hit = hit[hit.reference.eq("prerace_selected")].set_index("method")
    order_hit = hit[hit.reference.eq("grid_order")].set_index("method")
    improve_order = set(raw_hit[raw_hit.ci95_low.gt(0)].index).intersection(order_hit[order_hit.ci95_low.gt(0)].index)
    if improve_order:
        podium = max(sorted(improve_order), key=lambda method: raw_hit.loc[method, "after"])
    else:
        podium = "grid_order" if raw_hit.loc["grid_order", "ci95_low"] > 0 else "prerace_selected"
    return podium, pick_grid_points(comparison)


def pick_grid_points(comparison):
    points = comparison[comparison.metric.eq("points_mae") & comparison.reference.eq("prerace_selected")
                        & comparison.method.eq("grid_rank")]
    return "grid_rank" if points.ci95_high.iloc[0] < 0 else "prerace_selected"


def pick_grid_probability(comparison):
    """Choose probability quality subject to historical top-three accuracy tolerances."""
    margins = comparison.set_index(["reference", "metric", "method"]).sort_index()
    prerace_hit = margins.loc[("prerace_selected", "top3_hit_rate")]
    order_hit = margins.loc[("grid_order", "top3_hit_rate")]
    prerace_brier = margins.loc[("prerace_selected", "brier")]
    order_brier = margins.loc[("grid_order", "brier")]
    eligible = (
        prerace_brier.ci95_high.lt(0)
        & order_brier.ci95_high.lt(0)
        & (prerace_hit.ci95_low.gt(0) | prerace_hit.difference.ge(-0.01))
        & order_hit.ci95_low.gt(-0.035)
        & order_hit.difference.ge(-0.015)
    )
    candidates = prerace_brier.loc[eligible.reindex(prerace_brier.index, fill_value=False)].copy()
    if not candidates.empty:
        candidates["hit_rate"] = prerace_hit.after
        return candidates.sort_values(["after", "hit_rate"], ascending=[True, False], kind="stable").index[0]
    if prerace_hit.loc["grid_order", "ci95_low"] > 0 or (
        prerace_brier.loc["grid_order", "ci95_high"] < 0 and prerace_hit.loc["grid_order", "difference"] >= -0.01
    ):
        return "grid_order"
    return "prerace_selected"


def grid_rows(model, fold, features, prerace):
    keys = fold[ENTRY_KEY]
    before = prerace.merge(keys, on=ENTRY_KEY, validate="one_to_one")
    view = fold[[*ENTRY_KEY, "event", "driver", "podium", "points", "grid_position"]].copy()
    view["grid_publication_id"] = fold.grid_publication_id
    view["grid_published_at"] = fold.grid_published_at
    view["grid_source_status"] = view.grid_publication_id.notna().map(
        {True: "official_publication", False: "result_archive_timestamp_unknown"})
    before = before.merge(view[[*ENTRY_KEY, "grid_position", "grid_publication_id", "grid_published_at", "grid_source_status"]],
                          on=ENTRY_KEY, validate="one_to_one")
    frames = [before]
    for method, (p, points) in grid_forecasts(model, fold, features.loc[fold.index]).items():
        forecast = view.assign(method=method, probability=p, predicted_points=points)
        order = forecast.sort_values(["season", "round", "probability", "predicted_points", "driver_id"],
                                     ascending=[True, True, False, False, True])
        frames.append(forecast.assign(predicted_top3=forecast.index.isin(
            order.groupby(["season", "round"], sort=False).head(3).index)))
    return pd.concat(frames, ignore_index=True)


def run_series(data, series, root):
    case = root / series
    settings = json.loads((case / "selection.json").read_text(encoding="utf-8"))[0]
    end = settings["test_season"]
    fold = pd.read_csv(case / "models" / f"{series}_race_folds.csv", dtype={"driver_id": str})
    audit = json.loads((case / "models" / f"{series}_fold_audit.json").read_text(encoding="utf-8"))
    historical = pd.read_csv(case / "race_predictions.csv", dtype={"driver_id": str})
    data = data.assign(field_size=data.groupby(["season", "round"]).driver_id.transform("size"))
    covered = data[grid_coverage(data).ge(0.8) & data.season.le(end)].copy()
    features = field_grid(covered, rating_features(covered, data))
    dev = []
    for record in audit:
        year = record["season"]
        train, valid = covered[covered.season.lt(year)], covered[covered.season.eq(year)]
        if train.empty or valid.empty:
            continue
        model = fit_ratings(train, features, GRID_COLUMNS)
        before = prerace_rows(fold[fold.season.eq(year)], record["race_choices"])
        dev.append(grid_rows(model, valid, features, before))
    dev = pd.concat(dev, ignore_index=True)
    summary = paired_grid(dev)
    podium, points = pick_grid(summary)
    selected = dict(series=series, trained_before=end, method=podium,
                    podium_method=podium, points_method=points, enabled=True,
                    use_grid_podium=podium != "prerace_selected", use_grid_points=points != "prerace_selected",
                    selection_races=int(dev[["season", "round"]].drop_duplicates().shape[0]),
                    selection_through=int(dev.season.max()))
    model = fit_ratings(covered[covered.season.lt(end)], features, GRID_COLUMNS)
    before = prerace_rows(historical, {target: settings[f"{target}_method"] for target in ("podium", "points")})
    replay = grid_rows(model, covered[covered.season.eq(end)], features, before)
    output = root / "grid"
    joblib.dump(dict(model=model, selection=selected), output / "validation_models" / f"{series}.joblib", compress=3)
    release = fit_ratings(covered, features, GRID_COLUMNS)
    joblib.dump(dict(model=release, selection={**selected, "trained_before": end + 1}),
                output / "deployment" / f"{series}.joblib", compress=3)
    return dev, replay, summary, paired_grid(replay), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "races_with_history.csv")
    parser.add_argument("--root", type=Path, default=Path("output/review_v2"))
    args = parser.parse_args()
    results = read_results(args.data)
    grid_sources = {(row["series"], row["season"], row["round"]): row
                    for row in load_publications() if row["kind"] == "grid"}
    results["grid_publication_id"] = pd.Series(pd.NA, index=results.index, dtype="string")
    results["grid_published_at"] = pd.Series(pd.NaT, index=results.index, dtype="datetime64[ns, UTC]")
    for key, row in grid_sources.items():
        series, season, round_no = key
        matching = results.series.eq(series) & results.season.eq(season) & results["round"].eq(round_no)
        results.loc[matching, "grid_position"] = results.loc[matching, "driver_id"].map(row["positions"])
        results.loc[matching, "grid_publication_id"] = row["id"]
        results.loc[matching, "grid_published_at"] = available_at(row)
    output = args.root / "grid"
    for folder in ("validation_models", "deployment"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    tables, selections = [[], [], [], []], []
    for series in GRID_SERIES:
        print(f"{series}: fitting grid comparison", flush=True)
        dev, replay, dev_metrics, replay_metrics, selected = run_series(results[results.series.eq(series)], series,
                                                                      args.root)
        selections.append(selected)
        for collection, frame in zip(tables, (dev, replay, dev_metrics, replay_metrics), strict=True):
            collection.append(frame.assign(series=series))
    for name, collection in zip(("forward_predictions", "replay_predictions", "forward_comparison", "replay_comparison"),
                                tables, strict=True):
        pd.concat(collection, ignore_index=True).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (output / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
