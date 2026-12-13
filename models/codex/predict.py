import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common_model import METHOD as COMMON, ROOT as COMMON_ROOT, predict_common
from common_v2 import METHOD as COMMON_V2, ROOT as V2_ROOT, predict_v2
from grid_update import GRID_SERIES, field_grid, grid_coverage, grid_forecasts
from interval_calibration import adjust_bands
from model_training import (ANCHORED, BASELINE, METHODS, PIT_BOOST, SURFACE_FORM, WRC_RACE_POINTS_FORM,
                            feature_rows, forecast_values, race_point_values)
from nascar_race import JOINT
from podium import reconcile_podium
from published_inputs import DEFAULT_INPUTS, event_revisions, grid_at, load_publications, roster_at
from race_calibration import POLICY, apply_calibration
from race_model import ENTRY_COLUMNS, EVENT_COLUMNS, SCHEDULE_COLUMNS, read_results
from rank_refinement import METHOD as RANKER, probabilities as rank_probabilities, scores as rank_scores
from rating_model import rate_candidates, rating_features
from season_projection import event_plan, simulate_for_method

from project_paths import DATA


REVIEW_ROOT = Path("output/review_v2")
TUNED_ROOT = Path("output/review_v2_tuned")


def read_future(path, fields):
    frame = pd.read_csv(path, dtype={"driver_id": str, "meeting": str, "team": str, "circuit": str})
    required = {*EVENT_COLUMNS, *fields}
    missing = required.difference(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Forecast input is empty or missing {', '.join(sorted(missing))}.")
    date_only = frame.event_date.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    for name in ("event_date", "cutoff_date"):
        frame[name] = pd.to_datetime(frame[name], format="mixed", errors="raise", utc=True).dt.tz_localize(None)
    for name in SCHEDULE_COLUMNS:
        if name not in frame:
            frame[name] = None
    if frame[list(required)].isna().any().any():
        raise ValueError("Dates, identifiers and required entrant names must be populated.")
    deadline = frame.event_date + pd.to_timedelta(date_only.astype(int), unit="D")
    if ((date_only & frame.cutoff_date.ge(deadline)) | (~date_only & frame.cutoff_date.gt(deadline))).any():
        raise ValueError("Prediction cutoff occurs after race date.")
    return frame


def validate_race_context(frame):
    keys = ["series", "season", "round"]
    races = frame.groupby(keys, sort=False)
    fields = [column for column in SCHEDULE_COLUMNS if column not in keys]
    conflicts = races[fields].nunique(dropna=False).gt(1)
    for key, row in conflicts[conflicts.any(axis=1)].iterrows():
        names = ", ".join(row.index[row].tolist())
        raise ValueError(f"Inconsistent race context for {key[0]} {key[1]} round {key[2]}: {names}.")
    if frame.duplicated([*keys, "driver_id"]).any():
        raise ValueError("Duplicate drivers in a race entry list.")
    if races.driver_id.size().lt(3).any():
        raise ValueError("At least three candidates are required for a podium forecast.")


def verify_published_field(frame, publications, *, grid):
    frame = frame.copy()
    for key, event in frame.groupby(["series", "season", "round", "cutoff_date"], sort=False):
        roster = roster_at(publications, *key)
        if roster is None or not roster.get("complete"):
            raise ValueError(f"No complete published roster at cutoff for {key[:3]}.")
        if set(event.driver_id) != {row["driver_id"] for row in roster["rows"]}:
            raise ValueError(f"Input roster differs from {roster['id']}.")
        published_entries = pd.DataFrame(roster["rows"]).set_index("driver_id")
        for column in (*ENTRY_COLUMNS[2:], "points_eligible"):
            if column in published_entries:
                expected = event.driver_id.map(published_entries[column])
                if column in event and (event[column].notna() & expected.notna() & event[column].ne(expected)).any():
                    raise ValueError(f"Input {column} differs from {roster['id']}.")
                frame.loc[event.index, column] = expected
        frame.loc[event.index, "roster_publication_id"] = roster["id"]
        if grid:
            published = grid_at(publications, *key)
            if published is None:
                raise ValueError(f"No published grid at cutoff for {key[:3]}.")
            positions = event.driver_id.map(published["positions"])
            if "grid_position" in frame and not np.allclose(
                    pd.to_numeric(event.grid_position), positions, equal_nan=True):
                raise ValueError(f"Input grid differs from {published['id']}.")
            frame.loc[event.index, "grid_position"] = positions
            frame.loc[event.index, "grid_publication_id"] = published["id"]
    return frame


def estimates(artifact, method, frame):
    values = forecast_values(artifact["models"], frame, artifact["weights"], artifact.get("anchor"))
    podium = artifact["podium_method"] if method == "selected" else method
    points = artifact["points_method"] if method == "selected" else method
    if podium == RANKER:
        probability = rank_probabilities(frame, rank_scores(artifact["race_ranker"], frame), artifact["ranker_weight"])
    else:
        probability = values[podium][0]
    if points == RANKER:
        points = artifact["points_method"]
    return frame.assign(probability=probability, predicted_points=values[points][1],
                        podium_tiebreak=values[podium if podium != RANKER else points][1],
                        podium_model=podium, points_model=points)


def apply_latest_entry_details(rows, historical):
    rows = rows.copy()
    latest = historical.drop_duplicates("driver_id", keep="last").set_index("driver_id")
    for field in ENTRY_COLUMNS[2:]:
        previous = rows.driver_id.map(latest[field])
        rows[field] = rows[field].where(rows[field].notna(), previous) if field in rows else previous
    return rows


def season_prediction(artifact, method, data, future, trials, interval_config=None, publications=None):
    year = int(future.season.iloc[0])
    origin = future.cutoff_date.min()
    known = data[data.season.eq(year) & data.event_date.lt(origin.normalize())]
    current = sorted(known["round"].unique())
    remaining = sorted(future["round"].unique())
    opening_round = current[-1] + 1 if current else 1
    if remaining != list(range(opening_round, opening_round + len(remaining))):
        raise ValueError("Future races must follow the most recent completed race without missing rounds.")
    if future.duplicated(["season", "round"]).any():
        raise ValueError("Season input should contain one row per future race.")
    publications = load_publications() if publications is None else publications
    planned = event_plan(known, future[list(SCHEDULE_COLUMNS)], origin=origin, publications=publications)
    entries = feature_rows(planned, data[data.event_date < origin.normalize()])
    fallback = artifact.get("season_method", artifact["points_method"]) if method == "selected" else method
    choices = dict.fromkeys(("earned_points", "championship_points", "rank"), fallback)
    if method == "selected":
        choices.update(artifact.get("season_methods", {}))
    drivers = sorted(set(known.driver_id).union(planned.driver_id))
    values = forecast_values(artifact["models"], entries, artifact["weights"], artifact.get("anchor"))
    samples = {}
    for model in dict.fromkeys(choices.values()):
        if model not in artifact["calibration"]:
            raise ValueError(f"There are no season residuals for method {model}.")
        probability, points = values[model]
        projected = entries.assign(probability=probability, predicted_points=points)
        samples[model] = simulate_for_method(artifact, year, known, projected, remaining, drivers,
                                             model, trials, origin, publications)
    points_model = choices["earned_points"]
    simulated = samples[points_model].copy()
    simulated["predicted_championship_points"] = samples[choices["championship_points"]]["predicted_championship_points"]
    for key in ("predicted_rank", "predicted_mean_rank", "title_probability"):
        simulated[key] = samples[choices["rank"]][key]
    index = pd.MultiIndex.from_product([remaining, drivers], names=["round", "driver_id"])
    frame = pd.DataFrame({key: array.reshape(-1) for key, array in simulated.items()}, index=index).reset_index()
    names = pd.concat([known[["driver_id", "driver"]], planned[["driver_id", "driver"]]])
    names = names.drop_duplicates("driver_id", keep="last").set_index("driver_id").driver
    frame["driver"] = frame.driver_id.map(names)
    frame = frame.merge(planned[["round", "driver_id", "participation"]], on=["round", "driver_id"], how="left")
    frame["participation"] = frame.participation.fillna(0)
    frame["predicted_rank_change"] = frame.initial_championship_rank - frame.predicted_rank
    if interval_config is not None and interval_config["method"] == points_model and year > interval_config["calibrated_through"]:
        floor = frame.driver_id.map(known.groupby("driver_id").points.sum()).fillna(0).to_numpy()
        frame["raw_earned_points_p10"] = frame.earned_points_p10
        frame["raw_earned_points_p90"] = frame.earned_points_p90
        frame["earned_points_p10"], frame["earned_points_p90"] = adjust_bands(
            frame, interval_config["padding_per_sqrt_round"], floor)
    return frame.assign(series=artifact["series"], season=year, cutoff=origin.isoformat(),
                        podium_model=points_model, points_model=points_model,
                        championship_points_model=choices["championship_points"], rank_model=choices["rank"])


def default_models_folder(series, year):
    return REVIEW_ROOT / "release" if year > 2026 else REVIEW_ROOT / series / "models"


def prerace_updates(artifact, year):
    series = artifact["series"]
    updates, files = {}, {}
    points_folder = "release" if year > 2026 else "validation_models"
    points_path = TUNED_ROOT / points_folder / f"{series}.joblib"
    if points_path.exists():
        race_points = joblib.load(points_path)
        if (race_points["series"] != series or race_points["reference"] != artifact["points_method"]
                or race_points["trained_before"] > year):
            raise ValueError("The race points update does not match the selected model or prediction season.")
        updates["race_points"] = race_points
        files["race_points"] = points_path
    if POLICY.exists():
        group = "release" if year > 2026 else "validation"
        policy = json.loads(POLICY.read_text(encoding="utf-8"))[group][series]
        if max(policy["trained_through"], policy.get("replay_guard_year", 0)) >= year:
            raise ValueError("Race calibration uses outcomes from the prediction season or later.")
        updates["calibration"] = policy
        files["calibration"] = POLICY
    return updates, files


def race_predictions(artifact, method, future, history, grid=None, rating=None, *, race_points=None, calibration=None):
    validate_race_context(future)
    forecasts = []
    for cutoff, rows in future.groupby("cutoff_date", sort=True):
        historical = history[history.event_date < cutoff.normalize()]
        entries = apply_latest_entry_details(rows, historical)
        wrc_form = race_points is not None and race_points["method"] == WRC_RACE_POINTS_FORM
        featured = feature_rows(entries, historical, wrc_form=wrc_form)
        result = estimates(artifact, method, featured)
        if race_points is not None:
            result["predicted_points"] = race_point_values(race_points["model"], featured)
            result["points_model"] = race_points["method"]
        if calibration is not None:
            apply_calibration(result, calibration)
        if grid is not None:
            selection = grid["selection"]
            features = field_grid(entries, rating_features(entries, historical))
            estimates_by_method = grid_forecasts(grid["model"], entries, features)
            if selection["use_grid_podium"]:
                choice = selection.get("podium_method", selection["method"])
                probability, points = estimates_by_method[choice]
                result["probability"] = probability
                result["podium_model"] = choice
                result["podium_tiebreak"] = points
            if selection["use_grid_points"]:
                choice = selection.get("points_method", selection["method"])
                result["predicted_points"] = estimates_by_method[choice][1]
                result["points_model"] = choice
        if rating is not None:
            choices = rating["choices"]
            values = rate_candidates(rating["model"], entries, rating_features(entries, historical))
            for target, column, method_name, index in (("podium", "probability", "podium_model", 0),
                                                       ("points", "predicted_points", "points_model", 1)):
                option = choices[target]
                if option["promoted"]:
                    result[column] = values[option["candidate"]][index]
                    result[method_name] = option["candidate"]
                    if target == "podium":
                        result["podium_tiebreak"] = values[option["candidate"]][1]
        forecasts.append(result)
    result = pd.concat(forecasts, ignore_index=True)
    result["probability"] = reconcile_podium(result, result.probability)
    result = result.sort_values(["round", "probability", "podium_tiebreak", "driver_id"],
                                ascending=[True, False, False, True])
    result["predicted_top3"] = result.groupby("round").cumcount().lt(3)
    provenance = [column for column in result if column.endswith("_publication_id")]
    return result[[*EVENT_COLUMNS, "driver_id", "driver", "predicted_top3", "probability", "predicted_points",
                   "podium_model", "points_model", *provenance]]


def main():
    parser = argparse.ArgumentParser(description="Run a trained model on a declared entry list or remaining schedule")
    parser.add_argument("mode", choices=("race", "race-grid", "season"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--published-inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--require-published-field", action="store_true",
                        help="Require the declared race roster and grid to match timestamped sources.")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--grid-models", type=Path)
    parser.add_argument("--rating-models", type=Path,
                        help="Optional pre-race rating artifacts from improve_model.py.")
    parser.add_argument("--intervals", type=Path)
    parser.add_argument("--method", choices=("selected", COMMON, COMMON_V2, BASELINE, *METHODS, ANCHORED,
                                             RANKER, SURFACE_FORM, JOINT, PIT_BOOST), default="selected")
    parser.add_argument("--output", type=Path, default=Path("output/prediction.csv"))
    parser.add_argument("--trials", type=int, default=250)
    args = parser.parse_args()
    fields = () if args.mode == "season" else ENTRY_COLUMNS[:2]
    try:
        future = read_future(args.input, fields)
        if args.mode != "season":
            validate_race_context(future)
    except ValueError as error:
        parser.error(str(error))
    if future[["series", "season"]].drop_duplicates().shape[0] != 1:
        parser.error("Each invocation requires one series and one season.")
    if future.series.iloc[0] not in ("f1", "wrc", "formula_e", "nascar") or args.trials < 1:
        parser.error("Invalid series or number of simulation trials.")
    s = future.series.iloc[0]
    if args.method == SURFACE_FORM and s != "wrc":
        parser.error("The surface form candidate supports WRC.")
    year = int(future.season.iloc[0])
    if args.method in (COMMON, COMMON_V2):
        if args.mode != "race" or args.grid_models or args.rating_models or args.intervals:
            parser.error(f"{args.method} supports pre-race inputs only, with no extra models.")
        folder, predict = (V2_ROOT, predict_v2) if args.method == COMMON_V2 else (COMMON_ROOT, predict_common)
        path = (args.models or folder) / ("release.joblib" if year > 2026 else "validation.joblib")
        if not path.is_file():
            parser.error(f"Missing {args.method} model at {path}.")
        try:
            publications = load_publications(args.published_inputs)
            if args.require_published_field:
                future = verify_published_field(future, publications, grid=False)
            future = event_revisions(future, publications)
            bundle = joblib.load(path)
            if bundle.get("version", COMMON) != args.method:
                raise ValueError("The selected model file does not match the requested method.")
            result = predict(bundle, future, read_results(args.history or DATA / "races.csv"))
        except ValueError as error:
            parser.error(str(error))
        save_prediction(result, args.output)
        return
    default_models = default_models_folder(s, year)
    models = args.models or default_models
    if args.models is None and not (models / f"{s}.joblib").exists():
        models = Path("output/deployment" if year > 2026 else "output/models")
    artifact = joblib.load(models / f"{s}.joblib")
    if args.method == JOINT and JOINT not in artifact["models"]:
        parser.error("Choose a NASCAR model bundle that includes stage prediction.")
    if args.method == PIT_BOOST and PIT_BOOST not in artifact["models"]:
        parser.error("Choose a Formula E model bundle that includes Pit Boost.")
    if args.mode == "season" and args.method == PIT_BOOST and PIT_BOOST not in artifact["calibration"]:
        parser.error("The Pit Boost candidate lacks earlier out-of-fold residuals for a season interval.")
    if int(future.season.iloc[0]) < artifact["trained_before"]:
        parser.error("The chosen model was fitted on data from the prediction season or later.")
    wider = args.mode == "race-grid" or args.rating_models is not None
    default_history = DATA / ("races_with_history.csv" if wider else "races.csv")
    history = read_results(args.history or default_history)
    history = history[history.series == s]
    publications = load_publications(args.published_inputs)
    if args.require_published_field and args.mode == "season":
        parser.error("Use --require-published-field with a race mode.")
    if args.require_published_field:
        try:
            future = verify_published_field(future, publications, grid=args.mode == "race-grid")
        except ValueError as error:
            parser.error(str(error))
    if args.mode == "season":
        config = None
        default_intervals = REVIEW_ROOT / s / "intervals" / "calibration.json"
        if artifact["version"] < 3:
            default_intervals = Path("output/improved/intervals/calibration.json")
        calibration = args.intervals or default_intervals
        if calibration.exists():
            config = next((item for item in json.loads(calibration.read_text(encoding="utf-8")) if item["series"] == s), None)
        try:
            result = season_prediction(artifact, args.method, history, future, args.trials, config, publications)
        except ValueError as error:
            parser.error(str(error))
    else:
        grid = rating = None
        updates = {}
        if args.method == "selected" and args.models is None and args.rating_models is None and models == default_models:
            try:
                updates, _ = prerace_updates(artifact, year)
            except ValueError as error:
                parser.error(str(error))
        if args.mode == "race-grid":
            if s not in GRID_SERIES or args.method != "selected" or args.rating_models is not None:
                parser.error("Grid updates support selected methods for F1, Formula E, and NASCAR Cup.")
            if "grid_position" not in future:
                parser.error("Supply known starting slots in the grid_position column.")
            future["grid_position"] = pd.to_numeric(future.grid_position, errors="raise")
            known_slots = future[future.grid_position.gt(0)]
            if ((future.grid_position.dropna() % 1 != 0).any() or future.grid_position.lt(0).any()
                    or known_slots.duplicated(["season", "round", "grid_position"]).any()
                    or grid_coverage(future).lt(0.8).any()):
                parser.error("Each race requires distinct positive integer slots for at least 80% of entries.")
            grid_folder = "deployment" if year > 2026 else "validation_models"
            default_grid = REVIEW_ROOT / "grid" / grid_folder
            tuned_grid = TUNED_ROOT / "grid" / grid_folder
            if args.models is None and (tuned_grid / f"{s}.joblib").exists():
                default_grid = tuned_grid
            path = (args.grid_models or default_grid) / f"{s}.joblib"
            if not path.exists():
                parser.error("No validated grid artifact for this series in the selected grid models folder.")
            grid = joblib.load(path)
            if not grid["selection"]["enabled"] or int(future.season.iloc[0]) < grid["selection"]["trained_before"]:
                parser.error("The grid artifact is disabled or was trained on the requested season.")
        elif args.rating_models is not None:
            if args.method != "selected":
                parser.error("Use selected methods with the optional rating model bundle.")
            path = args.rating_models / f"{s}.joblib"
            if not path.exists():
                parser.error("No promoted rating model for this series in the selected folder.")
            rating = joblib.load(path)
            if int(future.season.iloc[0]) < rating["choices"]["trained_before"]:
                parser.error("The rating bundle was trained on the requested season.")
        result = race_predictions(artifact, args.method, event_revisions(future, publications), history, grid, rating,
                                  **updates)
    save_prediction(result, args.output)


def save_prediction(result, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"{len(result)} predictions saved to {output}")


if __name__ == "__main__":
    main()
