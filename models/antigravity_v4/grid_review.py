"""Compare paired grid forecasts and lock each target on past races."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from addons import DEFAULT_ADDONS_DIR, GRID_ADDON_FEATURES, add_grid_addon_features, attach_addons
from grid_update import GRID_COLUMNS, GRID_SERIES, field_grid, grid_coverage, grid_forecasts
from published_inputs import available_at, load_publications
from race_model import read_results
from rating_model import fit_ratings, rating_features
from review_metrics import ENTRY_KEY, paired_events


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
    brier = comparison[comparison.metric.eq("brier")]
    ll = comparison[comparison.metric.eq("log_loss")]
    raw_hit = hit[hit.reference.eq("prerace_selected")].set_index("method")
    order_hit = hit[hit.reference.eq("grid_order")].set_index("method")
    raw_brier = brier[brier.reference.eq("prerace_selected")].set_index("method")
    order_brier = brier[brier.reference.eq("grid_order")].set_index("method")
    raw_ll = ll[ll.reference.eq("prerace_selected")].set_index("method")
    learned = [
        method for method in sorted(raw_brier.index.intersection(order_brier.index))
        if method != "grid_order"
        and raw_brier.loc[method, "ci95_high"] < 0
        and order_brier.loc[method, "ci95_high"] < 0
        and raw_ll.loc[method, "difference"] < 0
        and (raw_hit.loc[method, "ci95_low"] > 0 or raw_hit.loc[method, "difference"] >= -0.01)
        and order_hit.loc[method, "ci95_low"] > -0.035
        and order_hit.loc[method, "difference"] >= -0.015
    ]
    if learned:
        podium = min(learned, key=lambda method: (
            raw_brier.loc[method, "after"], raw_ll.loc[method, "after"], -raw_hit.loc[method, "after"]))
    elif raw_hit.loc["grid_order", "ci95_low"] > 0 or (
        raw_brier.loc["grid_order", "ci95_high"] < 0 and raw_hit.loc["grid_order", "difference"] >= -0.01
    ):
        podium = "grid_order"
    else:
        podium = "prerace_selected"
    points = comparison[comparison.metric.eq("points_mae") & comparison.reference.eq("prerace_selected")
                        & comparison.method.isin(["grid_rank", "grid_pl"])]
    supported_pts = points[points.ci95_high < 0]
    points_choice = supported_pts.sort_values("after").iloc[0]["method"] if not supported_pts.empty else "prerace_selected"
    return podium, points_choice


def grid_rows(model, fold, features, prerace):
    keys = fold[ENTRY_KEY]
    before = prerace.merge(keys, on=ENTRY_KEY, validate="one_to_one")
    view = fold[[*ENTRY_KEY, "event", "driver", "finish", "podium", "points", "grid_position"]].copy()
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


def run_series(data, series, root, *, use_addons=True):
    case = root / series
    settings = json.loads((case / "selection.json").read_text(encoding="utf-8"))[0]
    end = settings["test_season"]
    fold = pd.read_csv(case / "models" / f"{series}_race_folds.csv", dtype={"driver_id": str})
    audit = json.loads((case / "models" / f"{series}_fold_audit.json").read_text(encoding="utf-8"))
    historical = pd.read_csv(case / "race_predictions.csv", dtype={"driver_id": str})
    data = data.assign(field_size=data.groupby(["season", "round"]).driver_id.transform("size"))
    covered = data[grid_coverage(data).ge(0.8) & data.season.le(end)].copy()
    base_features = field_grid(covered, rating_features(covered, data))
    base_cols = tuple(c for c in GRID_COLUMNS if c in base_features.columns and base_features[c].notna().any())
    addon_features = add_grid_addon_features(covered, data, base_features) if use_addons else base_features
    addon_cols = tuple(
        c for c in (*GRID_COLUMNS, *GRID_ADDON_FEATURES)
        if c in addon_features.columns and addon_features[c].notna().any()
    ) if use_addons else base_cols
    has_extra = use_addons and len(addon_cols) > len(base_cols)

    def eval_variant(features, columns):
        dev_frames = []
        for record in audit:
            year = record["season"]
            train, valid = covered[covered.season.lt(year)], covered[covered.season.eq(year)]
            if train.empty or valid.empty:
                continue
            model = fit_ratings(train, features, columns)
            before = prerace_rows(fold[fold.season.eq(year)], record["race_choices"])
            dev_frames.append(grid_rows(model, valid, features, before))
        dev_df = pd.concat(dev_frames, ignore_index=True)
        summary_df = paired_grid(dev_df)
        podium_choice, points_choice = pick_grid(summary_df)
        return dev_df, summary_df, podium_choice, points_choice

    dev_base, summary_base, base_pod, base_pts = eval_variant(base_features, base_cols)
    podium_use_addons = False
    points_use_addons = False
    podium, points = base_pod, base_pts
    dev, summary = dev_base, summary_base

    if has_extra:
        dev_addon, summary_addon, addon_pod, addon_pts = eval_variant(addon_features, addon_cols)
        # Promote addons per target ONLY when <=2025 forward 95% CI strictly improves over Tier-1 base.
        if addon_pod not in ("prerace_selected", "grid_order") and base_pod not in ("prerace_selected", "grid_order"):
            pod_cmp = paired_events(
                dev_base[dev_base.method.eq(base_pod)],
                dev_addon[dev_addon.method.eq(addon_pod)],
            ).set_index("metric")
            if pod_cmp.loc["brier", "ci95_high"] < 0 and pod_cmp.loc["top3_hit_rate", "difference"] >= -0.01:
                podium_use_addons = True
                podium = addon_pod
        if addon_pts != "prerace_selected" and base_pts != "prerace_selected":
            pts_cmp = paired_events(
                dev_base[dev_base.method.eq(base_pts)],
                dev_addon[dev_addon.method.eq(addon_pts)],
            ).set_index("metric")
            if pts_cmp.loc["points_mae", "ci95_high"] < 0:
                points_use_addons = True
                points = addon_pts
        elif addon_pts != "prerace_selected" and base_pts == "prerace_selected":
            points_use_addons = True
            points = addon_pts
        if podium_use_addons and points_use_addons:
            dev, summary = dev_addon, summary_addon
        elif podium_use_addons and not points_use_addons:
            # Keep base points while using addon probabilities on the winning podium method.
            dev = dev_base.copy()
            addon_p = dev_addon[dev_addon.method.eq(podium)].set_index(ENTRY_KEY)[["probability", "predicted_top3"]]
            mask = dev.method.eq(podium)
            keys = pd.MultiIndex.from_frame(dev.loc[mask, ENTRY_KEY])
            dev.loc[mask, "probability"] = addon_p.reindex(keys)["probability"].to_numpy()
            dev.loc[mask, "predicted_top3"] = addon_p.reindex(keys)["predicted_top3"].to_numpy()
            summary = paired_grid(dev)
        elif points_use_addons and not podium_use_addons:
            dev = dev_base.copy()
            addon_pts_s = dev_addon[dev_addon.method.eq(points)].set_index(ENTRY_KEY)["predicted_points"]
            mask = dev.method.eq(points)
            dev.loc[mask, "predicted_points"] = addon_pts_s.reindex(pd.MultiIndex.from_frame(dev.loc[mask, ENTRY_KEY])).to_numpy()
            summary = paired_grid(dev)

    selected = dict(series=series, trained_before=end, method=podium,
                    podium_method=podium, points_method=points, enabled=True,
                    use_grid_podium=podium != "prerace_selected", use_grid_points=points != "prerace_selected",
                    use_addons=bool(podium_use_addons or points_use_addons),
                    podium_use_addons=bool(podium_use_addons), points_use_addons=bool(points_use_addons),
                    selection_races=int(dev[["season", "round"]].drop_duplicates().shape[0]),
                    selection_through=int(dev.season.max()))

    base_model = fit_ratings(covered[covered.season.lt(end)], base_features, base_cols)
    addon_model = fit_ratings(covered[covered.season.lt(end)], addon_features, addon_cols) if (podium_use_addons or points_use_addons) else None
    before = prerace_rows(historical, {target: settings[f"{target}_method"] for target in ("podium", "points")})
    replay = grid_rows(base_model, covered[covered.season.eq(end)], base_features, before)
    if addon_model is not None:
        replay_addon = grid_rows(addon_model, covered[covered.season.eq(end)], addon_features, before)
        if podium_use_addons:
            mask = replay.method.eq(podium)
            src = replay_addon[replay_addon.method.eq(podium)].set_index(ENTRY_KEY)[["probability", "predicted_top3"]]
            keys = pd.MultiIndex.from_frame(replay.loc[mask, ENTRY_KEY])
            replay.loc[mask, "probability"] = src.reindex(keys)["probability"].to_numpy()
            replay.loc[mask, "predicted_top3"] = src.reindex(keys)["predicted_top3"].to_numpy()
        if points_use_addons:
            mask = replay.method.eq(points)
            src = replay_addon[replay_addon.method.eq(points)].set_index(ENTRY_KEY)["predicted_points"]
            replay.loc[mask, "predicted_points"] = src.reindex(pd.MultiIndex.from_frame(replay.loc[mask, ENTRY_KEY])).to_numpy()

    output = root / "grid"
    joblib.dump(dict(model=base_model, addon_model=addon_model, selection=selected),
                output / "validation_models" / f"{series}.joblib", compress=3)
    release_base = fit_ratings(covered, base_features, base_cols)
    release_addon = fit_ratings(covered, addon_features, addon_cols) if (podium_use_addons or points_use_addons) else None
    joblib.dump(dict(model=release_base, addon_model=release_addon, selection={**selected, "trained_before": end + 1}),
                output / "deployment" / f"{series}.joblib", compress=3)
    print(f"  {series}: podium={podium}(addons={podium_use_addons}), points={points}(addons={points_use_addons})", flush=True)
    return dev, replay, summary, paired_grid(replay), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/races_with_history.csv"))
    parser.add_argument("--root", type=Path, default=Path("output/review_v4"))
    parser.add_argument("--addons", type=Path, default=DEFAULT_ADDONS_DIR)
    parser.add_argument("--no-addons", action="store_true")
    args = parser.parse_args()
    results = read_results(args.data)
    use_addons = not args.no_addons and args.addons.exists()
    if use_addons:
        results = attach_addons(results, args.addons)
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
        print(f"{series}: fitting grid comparison (addons={use_addons})", flush=True)
        dev, replay, dev_metrics, replay_metrics, selected = run_series(results[results.series.eq(series)], series,
                                                                      args.root, use_addons=use_addons)
        selections.append(selected)
        for collection, frame in zip(tables, (dev, replay, dev_metrics, replay_metrics), strict=True):
            collection.append(frame.assign(series=series))
    for name, collection in zip(("forward_predictions", "replay_predictions", "forward_comparison", "replay_comparison"),
                                tables, strict=True):
        pd.concat(collection, ignore_index=True).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (output / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
