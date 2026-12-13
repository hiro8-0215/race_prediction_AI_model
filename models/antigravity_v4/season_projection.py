import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from model_training import BASELINE, SCALES, feature_rows, forecast_values, joint_strengths, point_error
from nascar_race import JOINT, sample_cup_race
from published_inputs import event_revisions, load_publications, publications_at, roster_at
from race_model import ENTRY_COLUMNS, SCHEDULE_COLUMNS, midpoint, read_results


CHASE_SEEDS = np.array([2100, 2075, 2065, 2060, 2055, 2050, 2045, 2040,
                       2035, 2030, 2025, 2020, 2015, 2010, 2005, 2000])
PLAYOFF_REGULAR_BONUS = np.array([15, 10, 8, 7, 6, 5, 4, 3, 2, 1])


def ordered(points, finish_counts):
    return np.lexsort(tuple([-col for col in finish_counts.T[::-1]] + [-points]))


def championship(series, year, earned, finishes, bonuses, *, official_seeds=None, adjustments=None,
                 standings=None):
    """Replay each year's points format for one simulated or observed season."""
    rounds, entrants = earned.shape
    totals = np.zeros_like(earned, dtype=float)
    ranks = np.zeros_like(earned, dtype=float)
    points = np.zeros(entrants)
    finish_counts = np.zeros((entrants, entrants), dtype=int)
    playoff_totals = np.zeros(entrants)
    playoff_bonus = np.zeros(entrants)
    field = active = np.array([], dtype=int)
    previous_round_wins = np.zeros(entrants, dtype=int)
    for i in range(rounds):
        # Round number is one-based. Points are recorded after the race.
        round_no = i + 1
        classification = finishes[i]
        result_rows = np.flatnonzero((classification >= 1) & (classification <= entrants))
        finish_counts[result_rows, classification[result_rows] - 1] += 1
        won = classification == 1
        previous_round_wins += won
        points += earned[i]
        if adjustments is not None and (not standings or round_no not in standings):
            points += adjustments[i]
        playoff_bonus += bonuses[i]
        if series == "nascar":
            if round_no == 26:
                regular = ordered(points, finish_counts)
                eligible = regular[points[regular] > 0]
                if year >= 2026:
                    field = active = eligible[:16] if official_seeds is None else np.asarray(official_seeds, dtype=int)
                    points[field] = CHASE_SEEDS[:len(field)]
                else:
                    for place, index in enumerate(eligible[:10]):
                        playoff_bonus[index] += PLAYOFF_REGULAR_BONUS[place]
                    winners = sorted(eligible, key=lambda j: (j != eligible[0], -finish_counts[j, 0], -points[j]))
                    field = np.array(winners[:16], dtype=int)
                    active = field.copy()
                    points[field] = 2000 + playoff_bonus[field]
                    playoff_totals[field] = points[field]
                    previous_round_wins[:] = 0
            elif round_no > 26 and year < 2026:
                playoff_totals[field] += earned[i, field]
                if round_no in (29, 32, 35):
                    survivors = {29: 12, 32: 8, 35: 4}[round_no]
                    qual_order = sorted(active, key=lambda j: (-previous_round_wins[j], -points[j], j))
                    next_round = np.array(qual_order[:survivors], dtype=int)
                    eliminated = np.setdiff1d(active, next_round)
                    points[eliminated] = playoff_totals[eliminated]
                    active = next_round
                    reset = {29: 3000, 32: 4000, 35: 5000}[round_no]
                    points[active] = reset + (playoff_bonus[active] if round_no < 35 else 0)
                    previous_round_wins[:] = 0
        confirmed_ranks = {}
        if standings and round_no in standings:
            for index, (confirmed_rank, confirmed_points) in standings[round_no].items():
                points[index] = confirmed_points
                confirmed_ranks[index] = confirmed_rank
            if adjustments is not None and np.any(adjustments[i]):
                points += adjustments[i]
                confirmed_ranks = {}
        totals[i] = points
        order = ordered(points, finish_counts)
        if series == "nascar" and len(field):
            rest = order[~np.isin(order, field)]
            active_order = order[np.isin(order, active)]
            if year < 2026 and round_no == 36:
                active_order = active[np.argsort(np.where(classification[active] > 0, classification[active], 999))]
            order = np.concatenate((active_order, order[np.isin(order, np.setdiff1d(field, active))], rest))
        if confirmed_ranks:
            open_ranks = [rank for rank in range(1, entrants + len(confirmed_ranks) + 1)
                          if rank not in confirmed_ranks.values()]
            for index, confirmed_rank in confirmed_ranks.items():
                ranks[i, index] = confirmed_rank
            unknown = [index for index in order if index not in confirmed_ranks]
            ranks[i, unknown] = open_ranks[:len(unknown)]
        else:
            ranks[i, order] = np.arange(1, entrants + 1)
    return totals, ranks


def championship_publications(series, year, rounds, drivers, cutoff, records):
    """Selected state plus only the deductions not represented by that state."""
    if series != "nascar" or not rounds:
        return {}
    indices = {driver: index for index, driver in enumerate(drivers)}
    round_indices = {round_no: index for index, round_no in enumerate(rounds)}
    seed_records = [row for row in publications_at(records, series, year, cutoff, "chase_seeds")
                    if row["round"] in round_indices and set(row["drivers"]).issubset(indices)]
    seeds = seed_records[-1] if seed_records else None
    snapshots = {}
    for row in publications_at(records, series, year, cutoff, "standings"):
        if row["round"] in round_indices:
            snapshots[row["round"]] = row
    if seeds is None and year >= 2026 and 26 in snapshots:
        reset = sorted((rank, driver, points) for driver, rank, points in snapshots[26]["rows"]
                       if rank <= 16 and points >= 2000 and driver in indices)
        if [rank for rank, _, _ in reset] == list(range(1, 17)):
            seeds = {"round": 26, "drivers": [driver for _, driver, _ in reset],
                     "points": [points for _, _, points in reset]}
    standings = {round_no: {indices[driver]: (rank, points)
                            for driver, rank, points in row["rows"] if driver in indices}
                 for round_no, row in snapshots.items()}
    if seeds is not None:
        standings.setdefault(seeds["round"], {}).update({
            indices[driver]: (rank, points)
            for rank, (driver, points) in enumerate(zip(seeds["drivers"], seeds["points"], strict=True), 1)
        })
    adjustments = np.zeros((len(rounds), len(drivers)))
    for row in publications_at(records, series, year, cutoff, "penalty"):
        driver = row["driver_id"]
        if row["round"] not in round_indices or driver not in indices:
            continue
        index = indices[driver]
        checkpoints = [round_no for round_no in standings if round_no >= row["round"] and index in standings[round_no]]
        effective = max(checkpoints, default=row["round"])
        snapshot = snapshots.get(effective, {})
        if row["id"] not in snapshot.get("represented_penalties", []):
            adjustments[round_indices[effective], index] += row["points"]
    return dict(official_seeds=[indices[driver] for driver in seeds["drivers"]] if seeds else None,
                adjustments=adjustments, standings=standings)


def event_plan(history, schedule, *, origin=None, publications=()):
    last = history.drop_duplicates("driver_id", keep="last")[list(ENTRY_COLUMNS)]
    rounds = history["round"].drop_duplicates().tail(8)
    observed = history[history["round"].isin(rounds)]
    active = observed.groupby("driver_id")["round"].nunique() / max(len(rounds), 1)
    if len(rounds):
        active = active.where(active.ge(0.25) & observed.groupby("driver_id")["round"].max().ge(rounds.iloc[-1] - 4), 0)
    fallback = last.assign(participation=last.driver_id.map(active).fillna(0)).set_index("driver_id")
    entries = []
    for event in schedule.itertuples(index=False):
        cut = event.cutoff_date if origin is None else origin
        roster = roster_at(publications, event.series, event.season, event.round, cut)
        drivers = fallback.copy()
        if roster is not None:
            announced = pd.DataFrame(roster["rows"]).set_index("driver_id")
            if not announced.index.is_unique:
                raise ValueError(f"Duplicate driver in source {roster['id']}.")
            if roster.get("complete"):
                drivers = drivers.reindex(announced.index)
            else:
                drivers = drivers.reindex(drivers.index.union(announced.index))
                drivers.loc[drivers.index.intersection(roster.get("withdrawn", [])), "participation"] = 0
            for column in announced:
                drivers[column] = announced[column].combine_first(drivers[column]) if column in drivers else announced[column]
            drivers.loc[announced.index, "participation"] = announced["participation"] if "participation" in announced else 1.0
            drivers.loc[announced.index, "roster_publication_id"] = roster["id"]
        if drivers.empty:
            raise ValueError("A forecast without prior starts requires a published roster.")
        entries.append(drivers.reset_index().assign(**event._asdict()).assign(cutoff_date=cut))
    return event_revisions(pd.concat(entries, ignore_index=True), publications)


def matrix(rows, rounds, drivers, key, fill=0):
    values = rows.pivot(index="round", columns="driver_id", values=key).reindex(index=rounds, columns=drivers)
    return values.astype(float).fillna(fill).to_numpy()


def simulation(series, year, known, prediction, future_rounds, drivers, noise, trials=250, win_bonus_offset=0,
               *, origin=None, publications=None):
    starter_rounds = sorted(known["round"].unique())
    actual_points = matrix(known, starter_rounds, drivers, "points")
    actual_finish = matrix(known, starter_rounds, drivers, "finish").astype(int)
    actual_bonus = matrix(known, starter_rounds, drivers, "playoff_bonus") if "playoff_bonus" in known else np.zeros_like(actual_points)
    publications = load_publications() if publications is None else publications
    state = championship_publications(series, year, starter_rounds, drivers, origin, publications) if origin is not None else {}
    initial_points, initial_ranks = championship(series, year, actual_points, actual_finish, actual_bonus, **state)
    if "adjustments" in state:
        state["adjustments"] = np.pad(state["adjustments"], ((0, len(future_rounds)), (0, 0)))
    expected = matrix(prediction, future_rounds, drivers, "predicted_points")
    form = matrix(prediction, future_rounds, drivers, "probability")
    attendance = matrix(prediction, future_rounds, drivers, "participation")
    rng = np.random.default_rng(219)
    present = rng.random((trials, *attendance.shape)) < attendance
    strength = 0.6 * logit(np.clip(form, 0.01, 0.99)) + expected / max(noise, 2) * 0.45
    race_shock = rng.standard_normal((trials, *attendance.shape))
    driver_shock = rng.standard_normal((trials, 1, len(drivers)))
    skill_noise = 0.95 * race_shock + 0.35 * driver_shock
    simulated_order = np.argsort(-np.where(present, strength + skill_noise, -np.inf), axis=2)
    finishes = np.argsort(simulated_order, axis=2) + 1
    finishes = np.where(present, finishes, 0)
    # Multiplicative residuals preserve the mean for a predicted scoring entrant.
    # They share most of their variation with the simulated finishing order.
    uncertainty = np.clip(noise / (expected + noise + 1), 0.2, 0.8)
    shocks = 0.82 * race_shock + 0.35 * driver_shock + 0.45 * rng.standard_normal(race_shock.shape)
    variance = 0.82**2 + 0.35**2 + 0.45**2
    scoring = expected * np.exp(uncertainty * shocks - uncertainty**2 * variance / 2)
    scoring = np.where(present, np.clip(scoring, 0, SCALES[series]), 0)
    bonuses = np.zeros_like(scoring)
    joint = "cup_finish_strength" in prediction
    if series == "nascar" and win_bonus_offset and not joint:
        scoring += np.where(finishes == 1, win_bonus_offset, 0)
        scoring = np.minimum(scoring, SCALES[series])
    if joint:
        finish_form = matrix(prediction, future_rounds, drivers, "cup_finish_strength")
        stage_form = matrix(prediction, future_rounds, drivers, "cup_stage_strength")
        eligible = matrix(prediction, future_rounds, drivers, "cup_eligible").astype(bool)
        events = prediction.drop_duplicates("round").set_index("round").event
        bonus_to_remove = None
        for index, round_no in enumerate(future_rounds):
            samples = sample_cup_race(year, round_no, events[round_no], finish_form[index], stage_form[index],
                                      present[:, index], eligible[index], rng, season_shock=0.25 * driver_shock[:, 0])
            finishes[:, index], scoring[:, index], bonuses[:, index] = samples.finishes, samples.points, samples.playoff_bonus
            if year < 2026 and round_no == 36:
                bonus_to_remove = samples.stage_and_fast_lap
    elif series == "nascar" and year < 2026:
        bonuses[:] = np.where(finishes == 1, 5, 0)
        for _ in range(2):
            stage = np.argmax(np.where(present, strength + rng.gumbel(size=scoring.shape), -np.inf), axis=2)
            np.put_along_axis(bonuses, stage[..., None], np.take_along_axis(bonuses, stage[..., None], axis=2) + 1, axis=2)
    points_samples, rank_samples = [], []
    for trial in range(trials):
        if joint and bonus_to_remove is not None:
            preceding = {**state, "adjustments": state["adjustments"][:-1]} if "adjustments" in state else state
            _, ranks = championship(series, year, np.concatenate((actual_points, scoring[trial, :-1])),
                                      np.concatenate((actual_finish, finishes[trial, :-1])),
                                      np.concatenate((actual_bonus, bonuses[trial, :-1])), **preceding)
            finalists = ranks[-1] <= 4
            scoring[trial, -1, finalists] -= bonus_to_remove[trial, finalists]
            bonuses[trial, -1, finalists] = 0
        points, ranks = championship(series, year, np.concatenate((actual_points, scoring[trial])),
                                    np.concatenate((actual_finish, finishes[trial])),
                                    np.concatenate((actual_bonus, bonuses[trial])), **state)
        points_samples.append(points[len(starter_rounds):])
        rank_samples.append(ranks[len(starter_rounds):])
    cumulative = actual_points.sum(axis=0) + scoring.cumsum(axis=1)
    points_samples = np.asarray(points_samples)
    rank_samples = np.asarray(rank_samples)
    opening_points = initial_points[-1] if starter_rounds else np.zeros(len(drivers))
    opening_ranks = initial_ranks[-1] if starter_rounds else np.full(len(drivers), np.nan)
    return {
        "predicted_round_points": scoring.mean(axis=0), "predicted_earned_points": cumulative.mean(axis=0),
        "earned_points_p10": np.quantile(cumulative, 0.10, axis=0),
        "earned_points_p90": np.quantile(cumulative, 0.90, axis=0),
        "predicted_championship_points": np.median(points_samples, axis=0),
        "predicted_championship_points_mean": points_samples.mean(axis=0),
        "predicted_rank": np.argsort(np.argsort(rank_samples.mean(axis=0), axis=1), axis=1) + 1,
        "predicted_mean_rank": rank_samples.mean(axis=0), "title_probability": np.mean(rank_samples == 1, axis=0),
        "chase_probability": np.mean(rank_samples <= 16, axis=0),
        "initial_championship_points": np.broadcast_to(opening_points, expected.shape),
        "initial_championship_rank": np.broadcast_to(opening_ranks, expected.shape),
    }


def simulate_for_method(artifact, year, known, prediction, future_rounds, drivers, method, trials, origin, publications):
    series = artifact["series"]
    if method == JOINT:
        prediction = prediction.copy()
        prediction["cup_finish_strength"], prediction["cup_stage_strength"] = joint_strengths(artifact["models"][JOINT], prediction)
    offset = 0
    if series == "nascar" and year >= 2026 and artifact["trained_before"] <= 2026 and method != BASELINE:
        offset = 15 * (artifact["anchor"][1][1] if method == "form_blend" else 1)
    return simulation(series, year, known, prediction, future_rounds, drivers, artifact["calibration"][method],
                      trials=trials, win_bonus_offset=offset, origin=origin, publications=publications)


def score_series(results, artifact, year, trials, methods=None, publications=None):
    season = results[results.season == year]
    origin = midpoint(season)
    known = season[season.event_date < origin].copy()
    future = season[season.cutoff_date >= origin].copy()
    historical = results[results.event_date < origin]
    schedule = future[list(SCHEDULE_COLUMNS)].drop_duplicates(subset="round")
    publications = load_publications() if publications is None else publications
    entries = feature_rows(event_plan(known, schedule, origin=origin, publications=publications), historical)
    baseline_entries = event_plan(known, schedule, origin=origin)
    values = forecast_values(artifact["models"], entries, artifact["weights"], artifact.get("anchor"), for_season=True)
    drivers = sorted(set(known.driver_id).union(future.driver_id, entries.driver_id))
    all_rounds = sorted(season["round"].unique())
    future_rounds = sorted(future["round"].unique())
    tail = len(all_rounds) - len(future_rounds)
    known_points = matrix(season, all_rounds, drivers, "points")
    actual_state = championship_publications(artifact["series"], year, all_rounds, drivers, "2100-01-01", publications)
    actual_total, replay_rank = championship(artifact["series"], year, known_points,
        matrix(season, all_rounds, drivers, "finish").astype(int), matrix(season, all_rounds, drivers, "playoff_bonus"),
        **actual_state)
    actual_rank = matrix(season, all_rounds, drivers, "official_rank", fill=np.nan)
    published_points = matrix(season, all_rounds, drivers, "official_total", fill=np.nan)
    for round_no, standings in actual_state.get("standings", {}).items():
        date_index = all_rounds.index(round_no)
        for driver_index, (rank, points) in standings.items():
            published_points[date_index, driver_index] = points
            actual_rank[date_index, driver_index] = rank
        # A later published deduction changes standings even without a revised table.
        if np.any(actual_state["adjustments"][date_index]):
            for driver_index in standings:
                published_points[date_index, driver_index] = actual_total[date_index, driver_index]
                actual_rank[date_index, driver_index] = replay_rank[date_index, driver_index]
    if "season_final_official_rank" in season:
        checked = season.dropna(subset="season_final_official_rank").drop_duplicates("driver_id").set_index("driver_id")
        final_rank = checked.season_final_official_rank.reindex(drivers).to_numpy()
        final_points = checked.season_final_official_points.reindex(drivers).to_numpy()
        actual_rank[-1] = np.where(np.isfinite(final_rank), final_rank, actual_rank[-1])
        published_points[-1] = np.where(np.isfinite(final_points), final_points, published_points[-1])
    earns = known_points.cumsum(axis=0)
    raw = {"actual_round_points": known_points[tail:], "actual_earned_points": earns[tail:],
           "replayed_championship_points": actual_total[tail:], "replayed_rank": replay_rank[tail:],
           "published_championship_points": published_points[tail:], "published_rank": actual_rank[tail:],
           "participation": matrix(entries, future_rounds, drivers, "participation"),
           "baseline_participation": matrix(baseline_entries, future_rounds, drivers, "participation"),
           "actual_start": matrix(future.assign(started=True), future_rounds, drivers, "started").astype(bool)}
    names = season.drop_duplicates("driver_id", keep="last").set_index("driver_id").driver
    index = pd.MultiIndex.from_product([future_rounds, drivers], names=["round", "driver_id"])
    rows, scores = [], []
    rank_ref = np.where(np.isfinite(actual_rank[tail:]), actual_rank[tail:], replay_rank[tail:])
    rank_report = np.isfinite(actual_rank[-1])
    point_report = np.isfinite(published_points[-1])
    # Relay and part-time entrants are scored on points; final rank is evaluated
    # against an official position whenever the archive carries one.
    rank_eval = rank_report if rank_report.any() else earns[-1] > 0
    for method, (probability, points) in values.items():
        if methods is not None and method not in methods:
            continue
        if method not in artifact["calibration"]:
            continue
        prediction = entries.assign(probability=probability, predicted_points=points)
        simulated = simulate_for_method(artifact, year, known, prediction, future_rounds, drivers,
                                        method, trials, origin, publications)
        fields = {**simulated, **raw, "rank_change": simulated["initial_championship_rank"] - simulated["predicted_rank"]}
        frame = pd.DataFrame({key: array.reshape(-1) for key, array in fields.items()}, index=index).reset_index()
        frame["driver"] = frame.driver_id.map(names)
        rows.append(frame.assign(series=artifact["series"], method=method, season=year, cutoff=origin.date()))
        scores.append(dict(series=artifact["series"], method=method, season=year, cutoff=origin.date(),
            remaining_races=len(future_rounds), drivers=len(drivers), final_rank_drivers=int(rank_eval.sum()),
            final_rank_source="published" if rank_report.any() else "replay",
            round_points_mae=point_error(simulated["predicted_round_points"], known_points[tail:]),
            trajectory_points_mae=point_error(simulated["predicted_earned_points"], earns[tail:]),
            final_points_mae=point_error(simulated["predicted_earned_points"][-1], earns[-1]),
            published_points_drivers=int(point_report.sum()),
            actual_starts=int(raw["actual_start"].sum()),
            zero_probability_starts=int((raw["actual_start"] & (raw["participation"] == 0)).sum()),
            baseline_zero_probability_starts=int((raw["actual_start"] & (raw["baseline_participation"] == 0)).sum()),
            trajectory_rank_mae=point_error(simulated["predicted_rank"][:, rank_eval], rank_ref[:, rank_eval]),
            published_final_points_mae=point_error(simulated["predicted_championship_points"][-1, point_report],
                                                  published_points[-1, point_report]) if point_report.any() else np.nan,
            final_rank_mae=point_error(simulated["predicted_rank"][-1, rank_eval], rank_ref[-1, rank_eval]),
            points_interval_coverage=float(((earns[-1] >= simulated["earned_points_p10"][-1]) &
                                            (earns[-1] <= simulated["earned_points_p90"][-1])).mean())))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description="Validate season projections from each selected season midpoint")
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--test-season", type=int, default=2026)
    parser.add_argument("--trials", type=int, default=250)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    data = read_results(args.data)
    selections = json.loads((args.output / "selection.json").read_text(encoding="utf-8"))
    frames, metrics = [], []
    for selected in selections:
        s = selected["series"]
        artifact = joblib.load(args.output / "models" / f"{s}.joblib")
        if artifact["trained_before"] != args.test_season:
            raise ValueError(f"Saved {s} model was fitted for a different test season.")
        print(f"{s}: season projection from midpoint", flush=True)
        forecast, score = score_series(data[data.series == s], artifact, args.test_season, args.trials)
        frames.append(forecast)
        metrics.append(score)
    forecasts, summary = pd.concat(frames, ignore_index=True), pd.concat(metrics, ignore_index=True)
    baseline = summary[summary.method.eq(BASELINE)].set_index("series")
    summary["final_points_improvement_pct"] = 100 * (1 - summary.final_points_mae / summary.series.map(baseline.final_points_mae))
    summary["final_rank_improvement_pct"] = 100 * (1 - summary.final_rank_mae / summary.series.map(baseline.final_rank_mae))
    forecasts.to_csv(args.output / "season_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.output / "season_metrics.csv", index=False, encoding="utf-8-sig")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
