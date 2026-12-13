import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from project_paths import DATA


SERIES = ("f1", "wrc", "formula_e", "nascar")
GROUPS = {
    "venue": (
        "circuit", "course_type", "surface", "distance_km", "course_length_km", "turns_per_km",
        "longest_straight_km", "elevation_gain_m_per_km",
    ),
    "team": ("driver_id", "team", "driver_starts", "driver_podium_rate", "team_podium_rate"),
    "vehicle": ("vehicle_make", "vehicle_model", "vehicle_generation"),
    "rules": ("scoring_format", "has_sprint", "pit_boost", "playoff_phase"),
}
EVENT_COLUMNS = ("series", "season", "round", "event", "meeting", "event_date", "cutoff_date")
ENTRY_COLUMNS = ("driver_id", "driver", "team", "vehicle_make", "vehicle_model", "vehicle_generation")
SCHEDULE_COLUMNS = (*EVENT_COLUMNS, *GROUPS["venue"], *GROUPS["rules"])


def read_results(path):
    results = pd.read_csv(path, dtype={"driver_id": str, "meeting": str}, low_memory=False)
    required = {*EVENT_COLUMNS, *ENTRY_COLUMNS, "finish", "points", "source"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    for name in (*GROUPS["venue"], *GROUPS["rules"]):
        if name not in results:
            results[name] = np.nan
    for field in ("event_date", "cutoff_date"):
        results[field] = pd.to_datetime(results[field], errors="raise")
    if results[[*EVENT_COLUMNS, "points", "driver_id"]].isna().any().any():
        raise ValueError("Event identifiers, dates, driver IDs, and earned points must be populated.")
    if not results.series.isin(SERIES).all():
        raise ValueError("Unknown racing series.")
    if results.duplicated(["series", "season", "round", "driver_id"]).any():
        raise ValueError("Duplicate driver in a race.")
    if (results.cutoff_date > results.event_date).any():
        raise ValueError("A prediction cutoff falls after the race date.")
    race_groups = results.groupby(["series", "season", "round"], sort=False)
    if race_groups[list(EVENT_COLUMNS[3:])].nunique().gt(1).any().any():
        raise ValueError("Inconsistent race dates or identifiers in the same race.")
    if results.groupby(["series", "season", "meeting"]).cutoff_date.nunique().gt(1).any():
        raise ValueError("Races in a meeting must share a prediction cutoff.")
    results["podium"] = results.finish.between(1, 3)
    if not race_groups.podium.sum().eq(3).all():
        raise ValueError("Every race must have three podium labels.")
    return results.sort_values(["series", "season", "round", "driver_id"]).reset_index(drop=True)


def add_history(entries, history):
    featured = entries.copy()
    recent_driver = history.groupby("driver_id", sort=False).tail(6)
    starts = history.groupby("driver_id").size()
    featured["driver_starts"] = featured.driver_id.map(starts).fillna(0)
    featured["driver_podium_rate"] = featured.driver_id.map(recent_driver.groupby("driver_id").podium.mean())
    recent_team = history.dropna(subset=["team"]).groupby("team", sort=False).tail(12)
    featured["team_podium_rate"] = featured.team.map(recent_team.groupby("team").podium.mean())
    return featured


def historical_features(results):
    return pd.concat(
        [add_history(rows, results[results.event_date < cutoff])
         for cutoff, rows in results.groupby("cutoff_date", sort=True)],
        ignore_index=True,
    )


def fit(training, excluded):
    columns = [column for group, names in GROUPS.items() if group != excluded
               for column in names if training[column].notna().any()]
    numeric = [name for name in columns if pd.api.types.is_numeric_dtype(training[name])]
    categorical = [name for name in columns if name not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="(unknown)"),
                                   OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    scale = max(training.points.abs().max(), 1)
    targets = np.column_stack((training.podium.astype(float), training.points / scale))
    model = make_pipeline(preprocess, RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features=0.75, random_state=21, n_jobs=2,
    ))
    model.fit(training[columns], targets)
    return model, columns, scale


def predict(model, columns, scale, featured):
    estimates = model.predict(featured[columns])
    forecast = featured.copy()
    forecast["podium_probability"] = estimates[:, 0]
    forecast["predicted_points"] = estimates[:, 1] * scale
    return forecast


def midpoint(results):
    meetings = results[["meeting", "cutoff_date"]].drop_duplicates().sort_values("cutoff_date")
    if len(meetings) < 2:
        raise ValueError("A season needs at least two meetings for a midpoint backtest.")
    return meetings.iloc[len(meetings) // 2].cutoff_date


def season_forecast(known, history, schedule, model, columns, scale):
    # Freeze identities, teams, vehicle information, and past results at the forecast origin.
    roster = known.drop_duplicates("driver_id", keep="last")[list(ENTRY_COLUMNS)]
    recent_meetings = known.meeting.drop_duplicates().tail(4)
    attendance = (known[known.meeting.isin(recent_meetings)]
                  .groupby("driver_id").meeting.nunique() / len(recent_meetings))
    forecast = predict(model, columns, scale, add_history(schedule.merge(roster, how="cross"), history))
    forecast["entry_probability"] = forecast.driver_id.map(attendance).fillna(0)
    forecast["predicted_points"] *= forecast.entry_probability
    return forecast


def score_season(known, future, forecast):
    opening = known.groupby("driver_id").points.sum()
    actual = future.pivot(index="round", columns="driver_id", values="points").fillna(0)
    expected = forecast.pivot(index="round", columns="driver_id", values="predicted_points").fillna(0)
    drivers = opening.index.union(actual.columns)
    opening = opening.reindex(drivers, fill_value=0)
    actual, expected = [table.reindex(index=actual.index, columns=drivers, fill_value=0)
                        for table in (actual, expected)]
    recent_rounds = known["round"].drop_duplicates().tail(4)
    pace = (known[known["round"].isin(recent_rounds)].groupby("driver_id").points.sum()
            .reindex(drivers, fill_value=0) / len(recent_rounds))
    actual_total = actual.cumsum() + opening
    expected_total = expected.cumsum() + opening
    baseline_total = pd.DataFrame([opening + pace * (i + 1) for i in range(len(actual))], index=actual.index)
    # Ties share a rank. The score is for cumulative earned points across all four series.
    actual_rank = actual_total.rank(axis=1, ascending=False, method="min")
    expected_rank = expected_total.round(8).rank(axis=1, ascending=False, method="min")
    starting_rank = opening.rank(ascending=False, method="min")
    points_mae = (expected_total.iloc[-1] - actual_total.iloc[-1]).abs().mean()
    baseline_mae = (baseline_total.iloc[-1] - actual_total.iloc[-1]).abs().mean()
    metrics = {
        "round_points_mae": (expected - actual).abs().to_numpy().mean(),
        "trajectory_points_mae": (expected_total - actual_total).abs().to_numpy().mean(),
        "final_points_mae": points_mae,
        "baseline_final_points_mae": baseline_mae,
        "final_points_improvement_pct": 100 * (1 - points_mae / baseline_mae) if baseline_mae else np.nan,
        "trajectory_rank_mae": (expected_rank - actual_rank).abs().to_numpy().mean(),
        "final_rank_mae": (expected_rank.iloc[-1] - actual_rank.iloc[-1]).abs().mean(),
    }
    rows = []
    for name, table in {
        "earned_points": actual, "predicted_points": expected,
        "earned_total": actual_total, "predicted_total": expected_total,
        "earned_rank": actual_rank, "predicted_earned_rank": expected_rank,
        "actual_rank_change": starting_rank - actual_rank,
        "predicted_rank_change": starting_rank - expected_rank,
    }.items():
        rows.append(table.rename_axis(columns="driver_id").stack().rename(name))
    trajectory = pd.concat(rows, axis=1).reset_index()
    return metrics, trajectory


def compare(results, year, holdout_season=False):
    featured = historical_features(results)
    target = results[results.season == year]
    if target.empty:
        raise ValueError(f"No results for evaluation season {year}.")
    origin = midpoint(target)
    past = featured[featured.event_date < origin]
    if holdout_season:
        past = past[past.season < year]
    if not (past.season < year).any():
        raise ValueError(f"No earlier season for {target.series.iloc[0]}.")
    known = target[target.event_date < origin]
    future = target[target.cutoff_date >= origin]
    if known.empty or future.empty:
        raise ValueError("The forecast origin has no completed events or no future events.")
    schedule = future[list(SCHEDULE_COLUMNS)].drop_duplicates(subset="round")
    fixed_history = results[results.event_date < origin]
    # This race-only metric is conditional on the archived entry field. The season
    # forecast below uses only identifiers and a roster available before the origin.
    conditional = add_history(future, fixed_history)
    summaries, race_rows, trajectories = [], [], []
    for condition in ("all", *GROUPS):
        model, columns, scale = fit(past, condition)
        race = predict(model, columns, scale, conditional)
        top = race.sort_values(["round", "podium_probability", "driver_id"], ascending=[True, False, True])
        race["predicted_top3"] = race.index.isin(top.groupby("round").head(3).index)
        podium_hit = race.loc[race.predicted_top3, "podium"].mean()
        race_rows.append(race[["round", "event", "driver_id", "driver", "podium_probability",
                               "predicted_top3", "podium"]].assign(condition=condition))
        forecast = season_forecast(known, fixed_history, schedule, model, columns, scale)
        metrics, trajectory = score_season(known, future, forecast)
        trajectories.append(trajectory.assign(condition=condition))
        summaries.append({"condition": condition, "cutoff": origin.date().isoformat(),
                          "training_window": "prior_seasons" if holdout_season else "before_cutoff",
                          "train_races": past.groupby(["season", "round"]).ngroups,
                          "test_races": future["round"].nunique(), "top3_hit_rate": podium_hit,
                          "feature_count": len(columns), **metrics})
    summary = pd.DataFrame(summaries)
    for name in ("top3_hit_rate", "final_points_mae", "final_rank_mae"):
        summary[f"delta_{name}"] = summary[name] - summary.loc[0, name]
    names = results.drop_duplicates("driver_id", keep="last").set_index("driver_id").driver
    trajectory_table = pd.concat(trajectories, ignore_index=True)
    trajectory_table["driver"] = trajectory_table.driver_id.map(names)
    return summary, pd.concat(race_rows, ignore_index=True), trajectory_table


def main():
    parser = argparse.ArgumentParser(description="Four-series race and season forecast backtest")
    parser.add_argument("--data", type=Path, default=DATA / "races.csv")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--series", nargs="+", choices=SERIES, default=SERIES)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--holdout-season", action="store_true",
                        help="Fit on earlier seasons only while forecasting from the test season midpoint.")
    args = parser.parse_args()
    results = read_results(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, predictions, trajectories = [], [], []
    for series in args.series:
        summary, race, season = compare(results[results.series == series], args.season, args.holdout_season)
        summaries.append(summary.assign(series=series, season=args.season))
        predictions.append(race.assign(series=series, season=args.season))
        trajectories.append(season.assign(series=series, season=args.season))
    for filename, frames in (("metrics", summaries), ("podium_predictions", predictions),
                             ("season_trajectory", trajectories)):
        table = pd.concat(frames, ignore_index=True)
        table.to_csv(args.output / f"{filename}.csv", index=False, encoding="utf-8-sig")
    print(pd.concat(summaries)[["series", "condition", "test_races", "top3_hit_rate",
                                "final_points_mae", "final_rank_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
