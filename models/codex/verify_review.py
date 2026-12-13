"""Check saved model-review outputs, forward decisions, and prospective receipts."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from prospective import digest
from published_inputs import load_publications
from race_model import SERIES, read_results
from review_metrics import RACE_KEY

from project_paths import DATA


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probabilities_match(frame, label):
    require(frame.probability.between(0, 1).all(), f"{label}: probability outside [0, 1]")
    races = frame.groupby([*RACE_KEY, "method"]).probability
    deviation = float((races.sum() - 3).abs().max())
    require(np.isfinite(deviation) and deviation < 1e-10, f"{label}: podium mass error {deviation}")
    return {"race_method_pairs": races.ngroups, "max_podium_mass_error": deviation}


def verify_reproductions(root):
    folder = root / "reproduction"
    official = next(row for row in load_publications() if row["id"] == "nascar-2026-r26-seeds")
    reproduced = pd.read_csv(folder / "nascar_r26_prediction.csv", dtype={"driver_id": str})
    seeds = reproduced.set_index("driver_id").reindex(official["drivers"])
    require(np.array_equal(seeds.initial_championship_points, official["points"]), "Chase seed points disagree")
    require(np.array_equal(seeds.initial_championship_rank, np.arange(1, 17)), "Chase seed ranks disagree")
    officers = ["4326", "4123"]
    before = pd.read_csv(folder / "nascar_penalty_before_prediction.csv", dtype={"driver_id": str}).set_index("driver_id")
    after = pd.read_csv(folder / "nascar_penalty_after_prediction.csv", dtype={"driver_id": str}).set_index("driver_id")
    penalties = after.loc[officers, "initial_championship_points"] - before.loc[officers, "initial_championship_points"]
    require(penalties.eq(-25).all(), "NASCAR deductions did not switch once between the saved origins")
    replay = pd.read_csv(folder / "prospective_repeatability.csv")
    require(replay.entrants.eq(22).all() and len(replay) == 4, "The pre-race replay coverage changed")
    require(replay.maximum_point_difference.lt(1e-12).all() and replay.maximum_probability_difference.lt(1e-12).all(),
            "The frozen forecasts could not be repeated")
    return dict(official_chase_seed_rows=len(seeds), deductions=penalties.to_dict(),
                frozen_candidates_reproduced=len(replay))


def check(root):
    verification = dict(series={})
    for table in ("race_forward_comparison", "race_2026_comparison", "season_forward_comparison",
                  "season_2026_comparison", "podium_reconciliation", "podium_reliability",
                  "grid_2026_incumbent", "formula_e_pit_boost_comparison", "formula_e_roster_updates",
                  "historical_input_provenance"):
        require(not pd.read_csv(root / f"{table}.csv", low_memory=False).empty, f"Missing comparison rows in {table}")
    transcript = (root / "reproduction" / "regression_tests.log").read_text(encoding="utf-8-sig").splitlines()
    for test in ("test_both_cli_modes_reject_the_mixed_f1_field_and_conflicting_metadata",
                 "test_round_26_official_reset_is_simulation_opening_state",
                 "test_penalty_transitions_once_across_publication_and_updated_snapshot",
                 "test_scores_a_completed_event_and_rejects_a_modified_forecast"):
        require(any(line.startswith(test + " ") and line.endswith("... ok") for line in transcript),
                f"Missing a passing regression check: {test}")
    for series in SERIES:
        case = root / series
        files = case / "models"
        config = json.loads((case / "selection.json").read_text(encoding="utf-8"))[0]
        folds = json.loads((files / f"{series}_fold_audit.json").read_text(encoding="utf-8"))
        fold_years = [fold["season"] for fold in folds]
        # Each fold's blend selection/residuals were seeded by only these earlier held-out predictions.
        for index, fold in enumerate(folds):
            require(fold["residual_validation_years"] == fold_years[:index], f"{series}: wrong earlier folds")
        require(max(fold_years) <= 2025, f"{series}: a replay result entered model selection")
        validation = joblib.load(files / f"{series}.joblib")
        release = joblib.load(root / "release" / f"{series}.joblib")
        for option in ("podium_method", "points_method", "season_methods"):
            require(config[option] == validation[option] == release[option], f"{series}: deployment policy mismatch")
        require(release["trained_before"] == 2027 and release["validated_before"] == 2026, f"{series}: release boundary")
        replay = pd.read_csv(case / "race_predictions.csv", low_memory=False)
        development = pd.read_csv(files / f"{series}_race_folds.csv", low_memory=False)
        require(replay.season.eq(2026).all(), f"{series}: replay year mismatch")
        coverage = pd.read_csv(case / "intervals" / "comparison.csv")
        band = coverage.iloc[0]
        require(band.method == release["season_methods"]["earned_points"] and band.nominal_coverage == 0.80,
                f"{series}: interval policy mismatch")
        require(0 <= band.adjusted_final_coverage <= 1 and band.adjusted_final_mean_width > 0,
                f"{series}: coverage or width missing")
        verification["series"][series] = dict(forward_years=fold_years, **probabilities_match(replay, series),
                                               forward=probabilities_match(development, series))
    grid = pd.read_csv(root / "grid" / "replay_predictions.csv", low_memory=False)
    choices = json.loads((root / "grid" / "selection.json").read_text(encoding="utf-8"))
    require(all(row["selection_through"] <= 2025 for row in choices), "Grid method selected after 2025")
    verification["grid"] = probabilities_match(grid, "grid")
    verification["grid"]["dated_grid_races"] = int(grid.loc[grid.grid_publication_id.notna(), RACE_KEY].drop_duplicates().shape[0])
    package = root / "prospective" / "formula_e_2027_r1"
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    evaluated = json.loads((package / "evaluation.json").read_text(encoding="utf-8"))
    require(pd.Timestamp(manifest["forecast_at"]) < pd.Timestamp(manifest["last_information_cutoff"])
            < pd.Timestamp(manifest["race_start"]), "Prospective cutoff chronology")
    require(digest(Path(manifest["model_file"])) == manifest["model_sha256"], "Prospective model hash mismatch")
    for name, expected in manifest["sha256"].items():
        require(digest(package / name) == expected, f"Prospective file hash mismatch: {name}")
    forecast = pd.read_csv(package / "predictions.csv").rename(columns={"candidate": "method"})
    require(len(forecast) == manifest["documented_entrants"] * len(manifest["candidates"]), "Missing frozen entrants")
    verification["prospective"] = dict(status=evaluated["status"], forecast_at=manifest["forecast_at"],
                                       entrants=manifest["documented_entrants"], **probabilities_match(forecast, "prospective"))
    results = read_results(DATA / "races.csv")
    actual = results[results.series.eq(manifest["series"]) & results.season.eq(manifest["season"])
                     & results["round"].eq(manifest["round"])]
    require(not actual.empty or evaluated["status"] == "pending_results", "A pending race was scored")
    verification["reproductions"] = verify_reproductions(root)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/review_v2"))
    args = parser.parse_args()
    verification = check(args.root)
    (args.root / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
