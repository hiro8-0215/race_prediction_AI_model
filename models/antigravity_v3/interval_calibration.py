import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from addons import DEFAULT_ADDONS_DIR, attach_addons
from race_model import read_results
from season_projection import score_series


NOMINAL = 0.80


def horizon(rows):
    order = {round_no: step for step, round_no in enumerate(sorted(rows["round"].unique()), start=1)}
    return np.sqrt(rows["round"].map(order).to_numpy())


def normalized_errors(rows):
    error = np.maximum.reduce([rows.earned_points_p10.to_numpy() - rows.actual_earned_points.to_numpy(),
                               rows.actual_earned_points.to_numpy() - rows.earned_points_p90.to_numpy(),
                               np.zeros(len(rows))])
    return error / horizon(rows)


def adjust_bands(rows, amount, floor=None):
    padding = amount * horizon(rows)
    lower = rows.earned_points_p10.to_numpy() - padding
    upper = rows.earned_points_p90.to_numpy() + padding
    return np.maximum(lower, 0 if floor is None else floor), upper


def summarize(rows, amount):
    y = rows.actual_earned_points.to_numpy()
    first = rows[rows["round"].eq(rows["round"].min())].set_index("driver_id")
    floor = rows.driver_id.map(first.actual_earned_points - first.actual_round_points).fillna(0).to_numpy()
    lower, upper = adjust_bands(rows, amount, floor)
    raw_lower = rows.earned_points_p10.to_numpy()
    raw_upper = rows.earned_points_p90.to_numpy()
    final = rows["round"].eq(rows["round"].max()).to_numpy()
    raw_coverage = (y >= raw_lower) & (y <= raw_upper)
    adjusted_coverage = (y >= lower) & (y <= upper)
    return dict(drivers=int(final.sum()), raw_final_coverage=float(raw_coverage[final].mean()),
                adjusted_final_coverage=float(adjusted_coverage[final].mean()),
                raw_final_mean_width=float((raw_upper - raw_lower)[final].mean()),
                adjusted_final_mean_width=float((upper - lower)[final].mean()),
                raw_all_rounds_coverage=float(raw_coverage.mean()), adjusted_all_rounds_coverage=float(adjusted_coverage.mean()),
                raw_all_rounds_mean_width=float((raw_upper - raw_lower).mean()),
                adjusted_all_rounds_mean_width=float((upper - lower).mean()))


def padding_from(folds):
    if not folds:
        return 0.0
    scores = np.concatenate([normalized_errors(rows) for rows in folds])
    return float(np.quantile(scores, NOMINAL, method="higher"))


def main():
    parser = argparse.ArgumentParser(description="Calibrate cumulative earned-points intervals on earlier seasons")
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--reference", type=Path, default=Path("output/review_v3"))
    parser.add_argument("--output", type=Path, default=Path("output/review_v3/intervals"))
    parser.add_argument("--trials", type=int, default=250)
    parser.add_argument("--addons", type=Path, default=DEFAULT_ADDONS_DIR)
    parser.add_argument("--no-addons", action="store_true")
    args = parser.parse_args()
    if args.trials < 20:
        parser.error("Use at least 20 simulations per fold.")
    args.output.mkdir(parents=True, exist_ok=True)
    history = read_results(args.data)
    if not args.no_addons and args.addons.exists():
        history = attach_addons(history, args.addons)
    settings = json.loads((args.reference / "selection.json").read_text(encoding="utf-8"))
    summaries, changes, recalibrated, forward = [], [], [], []
    for config in settings:
        series, method = config["series"], config["season_method"]
        year = config["test_season"]
        model_dir = args.reference / "models"
        if not model_dir.exists():
            model_dir = args.reference / series / "models"
        artifact = joblib.load(model_dir / f"{series}.joblib")
        folds = pd.read_csv(model_dir / f"{series}_season_folds.csv", dtype={"driver_id": str})
        folds = folds[folds.season < year]
        past_by_method = {}
        for season, held in folds.groupby("season", sort=True):
            selected = held.selected_method.iloc[0]
            previous = past_by_method.get(selected, [])
            scored = held[held.method.eq(selected)]
            padding = padding_from(previous)
            forward.append(dict(series=series, season=int(season), method=selected, calibration_folds=len(previous),
                                padding_per_sqrt_round=padding, nominal_coverage=NOMINAL, **summarize(scored, padding)))
            for option, rows in held.groupby("method"):
                past_by_method.setdefault(option, []).append(rows)
        amount = padding_from(past_by_method[method])
        result, _ = score_series(history[history.series.eq(series) & history.season.le(year)], artifact,
                                 year, trials=args.trials, methods={method})
        start = result[result["round"].eq(result["round"].min())].set_index("driver_id")
        floor = result.driver_id.map(start.actual_earned_points - start.actual_round_points).fillna(0).to_numpy()
        result["adjusted_points_p10"], result["adjusted_points_p90"] = adjust_bands(result, amount, floor)
        report = {"series": series, "method": method, "calibrated_through": int(folds.season.max()),
                  "artifact_version": artifact["version"], "residual_validation_years": artifact["residual_validation_years"],
                  "padding_per_sqrt_round": amount, "nominal_coverage": NOMINAL}
        changes.append(report)
        summaries.append({**report, **summarize(result, amount)})
        recalibrated.append(result)
    (args.output / "calibration.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    pd.concat(recalibrated, ignore_index=True).to_csv(args.output / "replay_bands.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(forward).to_csv(args.output / "forward_bands.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output / "comparison.csv", index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
