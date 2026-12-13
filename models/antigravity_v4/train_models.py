import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from addons import DEFAULT_ADDONS_DIR, PRERACE_ADDON_FEATURES, attach_addons
from model_training import (ANCHORED, BASELINE, LINEAR, METHODS, PIT_BOOST, PLACKETT_LUCE, POOLED_PL,
                            SHARED_RELATIVE_FEATURES, SURFACE_FORM, build_features, choose_anchor,
                            choose_weights, fit_family, fit_nascar_joint, forecast_values, hit_rate, point_error)
from nascar_race import JOINT
from plackett_luce import fit_plackett_luce, fit_pooled_series_pl, fit_shared_pl
from published_inputs import DEFAULT_INPUTS, event_revisions, load_publications
from race_model import read_results
from review_metrics import event_scores, paired_events
from season_projection import score_series


ARTIFACT_VERSION = 4
CANDIDATES = (*METHODS, LINEAR, PLACKETT_LUCE, POOLED_PL, ANCHORED, BASELINE)
INITIAL_WEIGHTS = (0.5, 0.5)
INITIAL_ANCHOR = (("random_forest", 0.35), ("lightgbm", 0.35))


def residual_scales(validation):
    if not validation:
        raise ValueError("Season simulation requires earlier out-of-fold residuals.")
    rows = pd.concat(validation, ignore_index=True)
    return {name: float(np.sqrt(np.square(rows.points - rows[f"{name}_season_pts" if f"{name}_season_pts" in rows else f"{name}_pts"]).mean()))
            for name in (*CANDIDATES, SURFACE_FORM, JOINT) if f"{name}_pts" in rows}


def race_metrics(frame, probability, points):
    scored = event_scores(frame.assign(probability=probability, predicted_points=points))
    return {"races": int(len(scored)),
            "top3_hit_rate": float(scored["top3_hit_rate"].mean()),
            "points_mae": float(scored["points_mae"].mean()),
            "brier": float(scored["brier"].mean()),
            "log_loss": float(scored["log_loss"].mean()),
            "spearman": float(scored["spearman"].mean()),
            "ndcg3": float(scored["ndcg3"].mean()),
            "random_top3_hit_rate": float((3 / frame.drop_duplicates(["season", "round"]).field_size).mean())}


def build_all_featured(results):
    by_series = {s: build_features(grp) for s, grp in results.groupby("series", sort=True)}
    combined = pd.concat(by_series.values(), ignore_index=True)
    return by_series, combined


def fold_settings(past):
    if not past:
        return INITIAL_WEIGHTS, INITIAL_ANCHOR
    predictions = pd.concat(past, ignore_index=True)
    return choose_weights(predictions), choose_anchor(predictions)


def forward_folds(featured, year, all_featured=None):
    validation = []
    years = sorted(featured.loc[featured.season < year, "season"].unique())
    for validation_year in years[1:]:
        train = featured[featured.season < validation_year]
        valid = featured[featured.season == validation_year].copy()
        weights, anchor = fold_settings(validation)
        s = train.series.iloc[0]
        print(f"{s}: training forward validation for {validation_year} ({len(train)} prior entries)", flush=True)
        shared_pl = None
        if all_featured is not None:
            pool_train = all_featured[all_featured.season < validation_year]
            if not pool_train.empty:
                shared_pl = fit_shared_pl(pool_train, SHARED_RELATIVE_FEATURES)
        models = fit_models(train, shared_pl=shared_pl)
        values = forecast_values(models, valid, weights, anchor, coherent=False)
        season_values = forecast_values(models, valid, weights, anchor, coherent=False, for_season=True)
        for name, (probability, points) in values.items():
            valid[f"{name}_p"] = probability
            valid[f"{name}_pts"] = points
            valid[f"{name}_season_pts"] = season_values[name][1]
        fold = dict(series=s, trained_before=int(validation_year), models=models, weights=weights, anchor=anchor,
                    calibration=residual_scales(validation) if validation else None,
                    residual_validation_years=[int(sample.season.iloc[0]) for sample in validation])
        yield fold, valid
        validation.append(valid)


def prediction_rows(frame, name, probability, points):
    return frame[["series", "season", "round", "event", "event_date", "cutoff_date", "driver_id", "driver",
                  "podium", "finish", "points", "field_size"]].assign(
        probability=probability, predicted_points=points, method=name)


def fit_models(train, shared_pl=None):
    models = {name: fit_family(train, name) for name in (*METHODS[:3], LINEAR)}
    extra_addons = [c for c in PRERACE_ADDON_FEATURES if c in train.columns and train[c].notna().any()]
    models[PLACKETT_LUCE] = fit_plackett_luce(train, [*SHARED_RELATIVE_FEATURES, *extra_addons])
    if shared_pl is not None:
        models[POOLED_PL] = fit_pooled_series_pl(train, shared_pl, extra_cols=extra_addons)
    if "stage_points" in train and train.stage_points.notna().any():
        models[JOINT] = fit_nascar_joint(train)
    if train.series.iloc[0] == "formula_e" and train.pit_boost.nunique() > 1:
        models[PIT_BOOST] = fit_family(train, PIT_BOOST)
    return models


def choose_race_methods(rows):
    choices = {"podium": BASELINE, "points": BASELINE}
    if not rows:
        return choices
    data = pd.concat(rows, ignore_index=True)
    frames = dict(tuple(data.groupby("method", sort=False)))
    comparisons = {name: paired_events(frames[BASELINE][frames[BASELINE].season.isin(frame.season)], frame)
                   .set_index("metric") for name, frame in frames.items() if name != BASELINE}
    podium = [
        name for name in comparisons
        if (comparisons[name].loc["top3_hit_rate", "ci95_low"] > 0)
        or (
            comparisons[name].loc["brier", "ci95_high"] < 0
            and comparisons[name].loc["log_loss", "difference"] < 0
            and comparisons[name].loc["spearman", "difference"] >= -0.015
            and (
                (comparisons[name].loc["top3_hit_rate", "ci95_low"] > -0.05
                 and comparisons[name].loc["top3_hit_rate", "difference"] >= -0.025)
                or (comparisons[name].loc["brier", "ci95_high"] < -0.003
                    and comparisons[name].loc["top3_hit_rate", "ci95_high"] >= 0)
            )
        )
    ]
    points = [name for name in comparisons if comparisons[name].loc["points_mae", "ci95_high"] < 0]
    if podium:
        choices["podium"] = min(podium, key=lambda name: (
            comparisons[name].loc["brier", "after"],
            comparisons[name].loc["log_loss", "after"],
            -comparisons[name].loc["spearman", "after"],
        ))
    if points:
        choices["points"] = min(points, key=lambda name: comparisons[name].loc["points_mae", "after"])
    return choices


SEASON_TARGETS = {
    "earned_points": ("trajectory_points_mae", "final_points_mae"),
    "championship_points": ("published_final_points_mae",),
    "rank": ("trajectory_rank_mae", "final_rank_mae"),
}


def choose_season_methods(rows):
    choices = dict.fromkeys(SEASON_TARGETS, BASELINE)
    if not rows:
        return choices
    scores = pd.concat(rows, ignore_index=True)
    base = scores[scores.method == BASELINE].set_index("season")
    for target, metrics in SEASON_TARGETS.items():
        ratios = [scores[metric] / scores.season.map(base[metric]).clip(lower=0.01) for metric in metrics]
        groups = scores.assign(relative_loss=sum(ratios) / len(ratios)).groupby("method").relative_loss
        mean = groups.mean()
        sem = groups.sem().fillna(0.0)
        supported = mean[mean.add(sem).lt(1)]
        if not supported.empty:
            conservative = (mean + 0.5 * sem).loc[supported.index]
            choices[target] = conservative.idxmin()
    return choices


def fit_series(results, year, folder, publications=None, *, featured=None, all_featured=None):
    s = results.series.iloc[0]
    if results.loc[results.season < year, "season"].nunique() < 4:
        raise ValueError(f"{s} requires at least four seasons before the final test year.")
    featured = build_features(results) if featured is None else featured
    validation, validation_metrics, season_metrics, race_folds, season_folds, audit = [], [], [], [], [], []
    for fold, valid in forward_folds(featured, year, all_featured=all_featured):
        validation_year = fold["trained_before"]
        choices = choose_race_methods(race_folds)
        season_choices = choose_season_methods(season_metrics)
        season_choice = season_choices["earned_points"]
        audit.append(dict(series=s, season=validation_year, race_choices=choices, season_choice=season_choice,
                          season_choices=season_choices,
                          weights=fold["weights"], anchor=fold["anchor"],
                          residual_validation_years=fold["residual_validation_years"]))
        values = forecast_values(fold["models"], valid, fold["weights"], fold["anchor"])
        for name, (probability, points) in values.items():
            race_folds.append(prediction_rows(valid, name, probability, points))
            validation_metrics.append(dict(series=s, season=int(validation_year), method=name,
                                           **race_metrics(valid, probability, points)))
        if fold["calibration"] is not None:
            season_rows, season_score = score_series(results[results.season <= validation_year], fold,
                                                    validation_year, trials=250, publications=publications)
            season_folds.append(season_rows.assign(selected_method=season_choice))
            season_metrics.append(season_score)
        validation.append(valid)
    weights, anchor = fold_settings(validation)
    metrics = pd.DataFrame(validation_metrics)
    choices = choose_race_methods(race_folds)
    best_podium, best_points = choices["podium"], choices["points"]
    seasonal = pd.concat(season_metrics, ignore_index=True)
    season_choices = choose_season_methods(season_metrics)
    best_season = season_choices["earned_points"]
    print(f"{s}: fitting before {year}; podium={best_podium}, points={best_points}, season={best_season}", flush=True)
    fitting = featured[featured.season < year]
    targets = featured[featured.season == year].copy()
    if targets.empty:
        raise ValueError(f"{s} has no held-out results for {year}.")
    shared_pl = None
    if all_featured is not None:
        pool_fit = all_featured[all_featured.season < year]
        if not pool_fit.empty:
            shared_pl = fit_shared_pl(pool_fit, SHARED_RELATIVE_FEATURES)
    models = fit_models(fitting, shared_pl=shared_pl)
    if POOLED_PL in models:
        pooled_bundle = models[POOLED_PL]
        pooled_info = {
            "series": s,
            "trained_before": int(year),
            "shared_weights": {c: float(w) for c, w in zip(pooled_bundle["shared_model"]["columns"],
                                                           pooled_bundle["shared_model"]["weights"], strict=True)},
            "series_scale_alpha": float(pooled_bundle["weights"][0]),
            "series_residuals": {c: float(w) for c, w in zip(pooled_bundle["resid_columns"],
                                                             pooled_bundle["weights"][1:], strict=True)},
        }
        (folder / f"{s}_pooled_weights.json").write_text(json.dumps(pooled_info, indent=2), encoding="utf-8")
    artifact = dict(version=ARTIFACT_VERSION, trained_before=int(year), series=s, models=models, weights=weights,
                    anchor=anchor, podium_method=best_podium, points_method=best_points, season_method=best_season,
                    season_methods=season_choices,
                    calibration=residual_scales(validation),
                    residual_validation_years=[int(rows.season.iloc[0]) for rows in validation])
    joblib.dump(artifact, folder / f"{s}.joblib", compress=3)
    metrics.to_csv(folder / f"{s}_validation.csv", index=False, encoding="utf-8-sig")
    seasonal.to_csv(folder / f"{s}_season_validation.csv", index=False, encoding="utf-8-sig")
    pd.concat(race_folds, ignore_index=True).to_csv(folder / f"{s}_race_folds.csv", index=False, encoding="utf-8-sig")
    pd.concat(season_folds, ignore_index=True).to_csv(folder / f"{s}_season_folds.csv", index=False, encoding="utf-8-sig")
    (folder / f"{s}_fold_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    held = []
    for name, (probability, points) in forecast_values(models, targets, weights, anchor).items():
        frame = prediction_rows(targets, name, probability, points)
        ranked = frame.sort_values(["round", "probability", "predicted_points", "driver_id"],
                                   ascending=[True, False, False, True])
        frame["predicted_top3"] = frame.index.isin(ranked.groupby("round").head(3).index)
        held.append(frame)
    return metrics, pd.concat(held, ignore_index=True), {
        "series": s, "latest_training_season": int(fitting.season.max()), "test_season": int(year),
        "training_races": fitting.groupby(["season", "round"]).ngroups,
        "podium_method": best_podium, "points_method": best_points, "season_method": best_season,
        "season_methods": season_choices,
        "hybrid_lightgbm_podium_weight": weights[0], "hybrid_lightgbm_points_weight": weights[1],
        "form_blend_podium": list(anchor[0]), "form_blend_points": list(anchor[1]),
    }


def main():
    parser = argparse.ArgumentParser(description="Train and validate Random Forest, LightGBM, MLP, Linear, and their blends")
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--test-season", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--nascar-stages", type=Path, default=Path("data/nascar_stages.csv"))
    parser.add_argument("--published-inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--addons", type=Path, default=DEFAULT_ADDONS_DIR)
    parser.add_argument("--no-addons", action="store_true")
    parser.add_argument("--series", nargs="+", choices=("f1", "wrc", "formula_e", "nascar"),
                        default=("f1", "wrc", "formula_e", "nascar"))
    args = parser.parse_args()
    results = read_results(args.data)
    publications = load_publications(args.published_inputs)
    results = event_revisions(results, publications)
    if not args.no_addons and args.addons.exists():
        results = attach_addons(results, args.addons)
    if "nascar" in args.series and args.nascar_stages.exists():
        stages = pd.read_csv(args.nascar_stages, dtype={"driver_id": str}).assign(series="nascar")
        results = results.merge(stages, on=["series", "season", "round", "driver_id"], how="left", validate="one_to_one")
    model_folder = args.output / "models"
    model_folder.mkdir(parents=True, exist_ok=True)
    selected, validations, predictions = [], [], []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    # P3: Precompute common relative features across all 4 series for leak-free synchronized pooling.
    featured_by_series, all_featured = build_all_featured(results)
    for s in args.series:
        validation, prediction, choice = fit_series(
            results[results.series == s], args.test_season, model_folder, publications,
            featured=featured_by_series[s], all_featured=all_featured)
        validations.append(validation)
        predictions.append(prediction)
        selected.append(choice)
        prediction.to_csv(args.output / f"{s}_race_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(validations).to_csv(args.output / "rolling_metrics.csv", index=False, encoding="utf-8-sig")
    combined = pd.concat(predictions, ignore_index=True)
    combined.to_csv(args.output / "race_predictions.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (s, method), frame in combined.groupby(["series", "method"]):
        summary.append(dict(series=s, method=method, **race_metrics(frame, frame.probability, frame.predicted_points)))
    summary = pd.DataFrame(summary)
    base = summary[summary.method.eq(BASELINE)].set_index("series")
    summary["hit_delta_pp"] = 100 * (summary.top3_hit_rate - summary.series.map(base.top3_hit_rate))
    summary["points_improvement_pct"] = 100 * (1 - summary.points_mae / summary.series.map(base.points_mae))
    summary.to_csv(args.output / "race_metrics.csv", index=False, encoding="utf-8-sig")
    (args.output / "selection.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
