"""Generate the review tables from saved forward predictions and the 2026 replay."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from addons import DEFAULT_ADDONS_DIR, attach_addons
from grid_review import prerace_rows
from model_training import BASELINE, PIT_BOOST
from podium import reconcile_podium
from published_inputs import available_at, event_revisions, grid_at, load_publications, publications_at, roster_at
from race_model import SCHEDULE_COLUMNS, SERIES, read_results
from review_metrics import ENTRY_KEY, RACE_KEY, paired_events, paired_units
from season_projection import event_plan, score_series


SEASON_METRICS = ("round_points_mae", "trajectory_points_mae", "final_points_mae", "trajectory_rank_mae",
                  "published_final_points_mae", "final_rank_mae")


def read_csv(path):
    return pd.read_csv(path, dtype={"driver_id": str}, low_memory=False)


def csv(path, rows):
    table = pd.concat(rows, ignore_index=True) if isinstance(rows, list) else rows
    table.to_csv(path, index=False, encoding="utf-8-sig")


def choice(config):
    return {key: config[f"{key}_method"] for key in ("podium", "points")}


def slice_by(left, right, keys):
    return left.merge(right[keys].drop_duplicates(), on=keys, validate="many_to_one")


def comparison_rows(comparator, candidates, **metadata):
    for method, test in candidates.groupby("method", sort=False):
        cohort = slice_by(comparator, test, RACE_KEY)
        yield paired_events(cohort, test).assign(candidate=method, **metadata)


def season_loss(trajectory):
    # Compare rank using the same published positions, with the replayed order
    # reserved for unnamed gaps in the public archive.
    observed_rank = trajectory.published_rank.fillna(trajectory.replayed_rank)
    return trajectory.assign(
        round_points_mae=(trajectory.predicted_round_points - trajectory.actual_round_points).abs(),
        trajectory_points_mae=(trajectory.predicted_earned_points - trajectory.actual_earned_points).abs(),
        trajectory_rank_mae=(trajectory.predicted_rank - observed_rank).abs().where(
            trajectory.published_rank.notna() | trajectory.actual_earned_points.gt(0)),
        championship_points_mae=(trajectory.predicted_championship_points - trajectory.published_championship_points).abs(),
    ).groupby(RACE_KEY, sort=True)[
        ["round_points_mae", "trajectory_points_mae", "trajectory_rank_mae", "championship_points_mae"]
    ].mean()


def season_replay_tables(old, forecasts, settings, previous):
    legacy = old[old.method.eq(previous["season_method"])]
    legacy_loss = season_loss(legacy)
    releases = settings.get("season_methods", {})
    selected = forecasts[forecasts.method.eq(releases.get("earned_points", settings["season_method"]))].drop(
        columns=["predicted_rank", "predicted_championship_points"])
    for target, field in (("championship_points", "predicted_championship_points"), ("rank", "predicted_rank")):
        rows = forecasts[forecasts.method.eq(releases.get(target, settings["season_method"]))]
        selected = selected.merge(rows[[*ENTRY_KEY, field]], on=ENTRY_KEY, validate="one_to_one")
    cohorts = dict(tuple(forecasts.groupby("method", sort=False)))
    cohorts["selected_by_target"] = selected
    baseline = season_loss(cohorts[BASELINE])
    for name, rows in cohorts.items():
        target = season_loss(rows)
        for reference, values in ((f"previous:{previous['season_method']}", legacy_loss), (BASELINE, baseline)):
            # Old replays may lack a rank/point observation now backed by a dated report.
            if reference.startswith("previous:"):
                official = rows.set_index(ENTRY_KEY)[["published_rank", "published_championship_points", "replayed_rank"]]
                common = legacy.drop(columns=official.columns).join(official, on=ENTRY_KEY)
                values = season_loss(common)
            meta = dict(series=settings["series"], candidate=name, reference=reference)
            yield paired_units(values, target).rename(columns={"units": "races"}).assign(**meta)
            last = target.index.get_level_values("round").max()
            final = paired_units(values.iloc[[-1]], target.iloc[[-1]]).rename(columns={"units": "races"})
            final = final.assign(**meta, round=last)
            final["metric"] = final.metric.replace({"trajectory_points_mae": "final_points_mae",
                                                    "trajectory_rank_mae": "final_rank_mae",
                                                    "championship_points_mae": "published_final_points_mae"})
            yield final[final.metric.ne("round_points_mae")]


def publication_table(data, publications):
    event_data = event_revisions(data, publications)
    audit = []
    for (s, year, round_no), field in event_data.groupby(RACE_KEY):
        race = field.iloc[0]
        roster = roster_at(publications, s, year, round_no, race.cutoff_date)
        grid = grid_at(publications, s, year, round_no, "2100-01-01")
        standings = [row for row in publications_at(publications, s, year, race.cutoff_date, "standings")
                     if row["round"] < round_no]
        standings = max(standings, key=lambda row: (row["round"], available_at(row)), default=None)
        recorded_rules = [race[name] for name in field if name.endswith("_publication_id") and pd.notna(race[name])]
        audit.append(dict(series=s, season=year, round=round_no, event=race.event,
                          historical_cutoff=race.cutoff_date,
                          roster_id=roster["id"] if roster else None,
                          roster_status=("complete" if roster["complete"] else "partial") if roster else "publication_time_unknown",
                          grid_id=grid["id"] if grid else None,
                          grid_published_at=available_at(grid) if grid else None,
                          grid_status="timestamped" if grid else "publication_time_unknown",
                          standings_snapshot_id=standings["id"] if standings else None,
                          standings_snapshot_round=standings["round"] if standings else None,
                          rules_ids=";".join(sorted(set(recorded_rules))), pit_boost=race.pit_boost))
    return pd.DataFrame(audit)


def roster_updates_by_round(data, publications):
    scores = []
    cases = [doc for doc in publications if doc["kind"] == "roster" and doc["series"] == "formula_e"
             and doc["season"] <= 2026 and ("round" in doc or "rounds" in doc)]
    for publication in cases:
        for round_no in publication.get("rounds", [publication.get("round")]):
            series = data[data.series.eq("formula_e") & data.season.eq(publication["season"])]
            starters = series[series["round"].eq(round_no)]
            if starters.empty:
                continue
            cutoff = starters.cutoff_date.iloc[0]
            known = series[series.event_date.lt(cutoff)]
            if known.empty or available_at(publication).tz_localize(None) > cutoff:
                continue
            schedule = starters[list(SCHEDULE_COLUMNS)].drop_duplicates("round")
            base = event_plan(known, schedule, origin=cutoff)
            declared = event_plan(known, schedule, origin=cutoff, publications=publications)
            prior_zero = starters.driver_id.map(base.set_index("driver_id").participation).fillna(0).eq(0)
            new_zero = starters.driver_id.map(declared.set_index("driver_id").participation).fillna(0).eq(0)
            scores.append(dict(season=publication["season"], round=round_no, cutoff=cutoff,
                               publication_id=publication["id"], actual_starts=len(starters),
                               baseline_zero_probability_starts=int(prior_zero.sum()), zero_probability_starts=int(new_zero.sum())))
    return pd.DataFrame(scores)


def grid_incumbent(root, previous, old_race, old_settings):
    grid = root / "grid"
    replay = read_csv(grid / "replay_predictions.csv")
    configs = json.loads((grid / "selection.json").read_text(encoding="utf-8"))
    legacy_folder = previous / "improved" / "grid"
    legacy_configs = pd.read_csv(legacy_folder / "comparison.csv").set_index("series")
    legacy = read_csv(legacy_folder / "replay_predictions.csv")
    for row in configs:
        s = row["series"]
        block = replay[replay.series.eq(s)]
        cohort = block[block.method.eq("grid_order")]
        incumbent = legacy_configs.loc[s]
        historic = slice_by(legacy[legacy.series.eq(s)], cohort, ENTRY_KEY)
        race = slice_by(old_race[old_race.series.eq(s)], cohort, ENTRY_KEY)
        pre_race = prerace_rows(race, choice(old_settings[s]))
        old_grid = historic[historic.method.eq(incumbent["method"])]
        before = old_grid if incumbent.use_grid_podium else pre_race
        if not incumbent.use_grid_points:
            points = pre_race.set_index(ENTRY_KEY).predicted_points
            before = before.assign(predicted_points=points.reindex(pd.MultiIndex.from_frame(before[ENTRY_KEY])).to_numpy())
        elif not incumbent.use_grid_podium:
            points = old_grid.set_index(ENTRY_KEY).predicted_points
            before = before.assign(predicted_points=points.reindex(pd.MultiIndex.from_frame(before[ENTRY_KEY])).to_numpy())
        candidate = prerace_rows(block, {target: row[f"{target}_method"] for target in ("podium", "points")})
        yield paired_events(before, candidate).assign(series=s, reference="previous_grid", candidate="selected_by_target")
        certified = cohort[cohort.grid_source_status.eq("official_publication")]
        if not certified.empty:
            yield paired_events(slice_by(before, certified, ENTRY_KEY), slice_by(candidate, certified, ENTRY_KEY)).assign(
                series=s, reference="previous_grid", candidate="selected_audited_grid_subset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/review_v4"))
    parser.add_argument("--previous", type=Path, default=Path("output"))
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--addons", type=Path, default=DEFAULT_ADDONS_DIR)
    parser.add_argument("--no-addons", action="store_true")
    args = parser.parse_args()
    root = args.root
    publications = load_publications()
    data = event_revisions(read_results(args.data), publications)
    if not args.no_addons and args.addons.exists():
        data = attach_addons(data, args.addons)
    old_race = read_csv(args.previous / "race_predictions.csv")
    old_season = read_csv(args.previous / "season_predictions.csv")
    settings = json.loads((args.previous / "selection.json").read_text(encoding="utf-8"))
    old_settings = {row["series"]: row for row in settings}
    race_dev, race_replay, season_dev, season_replay, probation, selection = [], [], [], [], [], []
    correction, reliability, roster_checks = [], [], []
    for s in SERIES:
        print(f"{s}: generating comparison tables", flush=True)
        case = root / s
        config = json.loads((case / "selection.json").read_text(encoding="utf-8"))[0]
        selection.append(config)
        chosen, previous = choice(config), old_settings[s]
        folds = read_csv(case / "models" / f"{s}_race_folds.csv")
        oof = folds[folds.method.eq(BASELINE)]
        race_dev.extend(comparison_rows(oof, folds, series=s, reference=BASELINE))
        replay = read_csv(case / "race_predictions.csv")
        before = old_race[old_race.series.eq(s)]
        for name, frame in before.groupby("method"):
            after = frame.assign(probability=reconcile_podium(frame, frame.probability))
            correction.append(paired_events(frame, after).assign(series=s, candidate=name))
            for label, probabilities in (("before", frame), ("reconciled", after)):
                freq = probabilities.assign(bin=pd.cut(probabilities.probability, bins=10)).groupby("bin", observed=True).agg(
                    predictions=("podium", "size"), mean_probability=("probability", "mean"), observed_rate=("podium", "mean"))
                reliability.append(freq.reset_index().assign(series=s, method=name, calibration=label))
        previous_race = prerace_rows(before, choice(previous))
        selected_race = prerace_rows(replay, chosen).assign(method="selected_by_target")
        baseline = replay[replay.method.eq(BASELINE)]
        for name, ref in (("previous_selected", previous_race), (BASELINE, baseline)):
            race_replay.extend(comparison_rows(ref, pd.concat([replay, selected_race]), series=s, reference=name))
        if s == "formula_e":
            audited = data[data.series.eq(s) & data.season.eq(config["test_season"]) & data.pit_boost.notna()]
            for subgroup, races in (("published_rule", audited), ("mandatory", audited[audited.pit_boost.eq(1)])):
                comparable = slice_by(replay, races, RACE_KEY)
                probation.extend(comparison_rows(comparable[comparable.method.eq("lightgbm")],
                                                 comparable[comparable.method.eq(PIT_BOOST)],
                                                 series=s, cohort=subgroup, reference="lightgbm"))
        artifact = joblib.load(case / "models" / f"{s}.joblib")
        past = read_csv(case / "models" / f"{s}_season_validation.csv")
        prior_base = past[past.method.eq(BASELINE)].set_index("season")
        for method, current in past.groupby("method"):
            current = current.set_index("season")
            aligned = prior_base.reindex(current.index)
            season_dev.append(paired_units(aligned[list(SEASON_METRICS)], current[list(SEASON_METRICS)])
                              .rename(columns={"units": "seasons"}).assign(series=s, reference=BASELINE, candidate=method))
        year = config["test_season"]
        frames, scores = score_series(data[data.series.eq(s) & data.season.le(year)], artifact, year, 250,
                                      publications=publications)
        csv(case / "season_replay_metrics.csv", scores)
        csv(case / "season_replay_predictions.csv", frames)
        season_replay.extend(season_replay_tables(old_season[old_season.series.eq(s)], frames, config, previous))
        if s == "formula_e":
            columns = ["season", "remaining_races", "actual_starts", "baseline_zero_probability_starts", "zero_probability_starts"]
            roster_checks.extend([past[past.method.eq(BASELINE)][columns], scores[scores.method.eq(BASELINE)][columns]])
    for name, rows in (("race_forward_comparison", race_dev), ("race_2026_comparison", race_replay),
                       ("season_forward_comparison", season_dev), ("season_2026_comparison", season_replay),
                       ("podium_reconciliation", correction), ("podium_reliability", reliability),
                       ("formula_e_pit_boost_comparison", probation), ("formula_e_roster_comparison", roster_checks)):
        csv(root / f"{name}.csv", rows)
    csv(root / "historical_input_provenance.csv", publication_table(data, publications))
    csv(root / "formula_e_roster_updates.csv", roster_updates_by_round(data, publications))
    csv(root / "grid_2026_incumbent.csv", list(grid_incumbent(root, args.previous, old_race, old_settings)))
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
