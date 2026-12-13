"""Freeze a genuinely future forecast and score it after results become available."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from common_model import METHOD as V1, ROOT as V1_ROOT, predict_common
from common_v2 import METHOD as V2, ROOT as V2_ROOT, predict_v2
from model_training import BASELINE, PIT_BOOST
from predict import default_models_folder, prerace_updates, race_predictions
from published_inputs import DEFAULT_INPUTS, available_at, event_revisions, load_publications, publications_at, roster_at, utc_instant
from race_model import ENTRY_COLUMNS, SCHEDULE_COLUMNS, SERIES, read_results

from project_paths import DATA


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def freeze(args):
    now = pd.Timestamp.now(tz="UTC")
    keys = args.series, args.season
    history = read_results(args.history)
    field_history = history[history.series.eq(args.series)]
    if (field_history.season.eq(args.season) & field_history["round"].eq(args.round)).any():
        raise ValueError("The official result is already present for this race.")
    documents = load_publications(args.publications)
    schedules = publications_at(documents, *keys, now, "calendar")
    calendar = next((row for row in reversed(schedules) if row["round"] == args.round), None)
    if calendar is None or now >= utc_instant(calendar["start"]):
        raise ValueError("A dated schedule for a future race is required.")
    if now >= utc_instant(calendar["information_cutoff"]):
        raise ValueError("The published pre-race cutoff has passed.")
    roster = roster_at(documents, *keys, args.round, now)
    if roster is None or len(roster["rows"]) < 3:
        raise ValueError("A published roster with at least three drivers is required.")
    pair = getattr(args, "common_pair", False)
    model_path = (V2_ROOT / "release.joblib" if pair else
                  args.model or default_models_folder(args.series, args.season) / f"{args.series}.joblib")
    artifact = joblib.load(model_path)
    if (not pair and artifact.get("series") != args.series) or artifact["trained_before"] > args.season:
        raise ValueError("Choose a model trained before the prediction season for this series.")
    frame = pd.DataFrame(roster["rows"]).assign(
        series=args.series, season=args.season, round=args.round, event=calendar["event"], meeting=calendar["meeting"],
        event_date=utc_instant(calendar["start"]).tz_localize(None), cutoff_date=now.tz_localize(None),
        roster_publication_id=roster["id"],
    )
    for column in (*SCHEDULE_COLUMNS, *ENTRY_COLUMNS):
        if column not in frame:
            frame[column] = None
    frame = event_revisions(frame, documents)
    if pair:
        candidates = (V1, V2)
        updates, files = {}, {V1: V1_ROOT / "release.joblib"}
        predicted = pd.concat([
            predict_common(joblib.load(files[V1]),frame,field_history).assign(candidate=V1),
            predict_v2(artifact,frame,field_history).assign(candidate=V2)
        ],ignore_index=True)
    else:
        candidates = ("selected", BASELINE)
        if PIT_BOOST in artifact["models"]:
            candidates += ("lightgbm", PIT_BOOST)
        updates, files = prerace_updates(artifact, args.season) if args.model is None else ({}, {})
        predicted = pd.concat([race_predictions(artifact, method, frame, field_history,
                                                **(updates if method == "selected" else {})).assign(candidate=method)
                               for method in candidates], ignore_index=True)
    source_ids = {calendar["id"], roster["id"]}
    for name in frame:
        if name.endswith("_publication_id"):
            source_ids.update(frame[name].dropna())
    snapshot = [row for row in documents if row["id"] in source_ids and available_at(row) <= now]
    package = args.package
    package.mkdir(parents=True, exist_ok=False)
    inputs, forecasts, sources = (package / name for name in ("entries.csv", "predictions.csv", "sources.json"))
    frame.to_csv(inputs, index=False, encoding="utf-8-sig")
    predicted.to_csv(forecasts, index=False, encoding="utf-8-sig")
    write_json(sources, snapshot)
    manifest = dict(series=args.series, season=args.season, round=args.round, event=calendar["event"],
                    race_start=calendar["start"], forecast_at=now.isoformat(),
                    last_information_cutoff=calendar["information_cutoff"],
                    model_version=artifact["version"], model_trained_before=artifact["trained_before"],
                    candidates=candidates,
                    policy_validated_before=artifact.get("validated_before", artifact["trained_before"]),
                    model_file=str(model_path), model_sha256=digest(model_path),
                    updates={name: dict(path=str(path), sha256=digest(path)) for name, path in files.items()},
                    calibration=updates.get("calibration"),
                    training_history_sha256=digest(args.history), documented_entrants=len(frame),
                    expected_entrants=roster.get("expected_field_size"), roster_complete=roster.get("complete", False),
                    sha256={path.name: digest(path) for path in (inputs, forecasts, sources)})
    write_json(package / "manifest.json", manifest)
    print(f"Frozen {len(frame)} entrants at {manifest['forecast_at']} in {package}")


def score(args):
    package = args.package
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["sha256"].items():
        if digest(package / filename) != expected:
            raise ValueError(f"The frozen {filename} has been changed.")
    if utc_instant(manifest["forecast_at"]) >= utc_instant(manifest["race_start"]):
        raise ValueError("The forecast timestamp is after the race start.")
    data = read_results(args.results)
    actual = data[data.series.eq(manifest["series"]) & data.season.eq(manifest["season"])
                  & data["round"].eq(manifest["round"])]
    label = "pending_results"
    rows = []
    if not actual.empty:
        event_day = pd.Timestamp(manifest["race_start"]).date()
        if not actual.event_date.dt.date.eq(event_day).all():
            raise ValueError("The matched series/season/round has a different date from the saved forecast.")
        predictions = pd.read_csv(package / "predictions.csv", dtype={"driver_id": str})
        observed = actual.set_index("driver_id")[["podium", "points"]]
        for method, forecast in predictions.groupby("candidate", sort=False):
            frozen = forecast.set_index("driver_id")
            common = observed.index.intersection(frozen.index)
            missed = observed.index.difference(frozen.index)
            extras = frozen.index.difference(observed.index)
            label = "scored_incomplete_field" if len(missed) or len(extras) else "scored_complete_field"
            clean_probabilities = frozen.probability.reindex(observed.index, fill_value=0)
            podium_hits = observed.podium.reindex(frozen[frozen.predicted_top3].index, fill_value=False).sum()
            rows.append(dict(candidate=method, actual_entrants=len(observed), compared_entrants=len(common),
                             actual_entrants_without_forecast=missed.to_list(), forecast_entrants_without_start=extras.to_list(),
                             top3_hit_rate=float(podium_hits / 3),
                             brier_actual_field=float(((clean_probabilities - observed.podium) ** 2).mean()),
                             points_mae_common=float((frozen.loc[common, "predicted_points"] - observed.loc[common, "points"]).abs().mean())
                             if len(common) else None))
    write_json(package / "evaluation.json", dict(status=label, schedule=manifest["event"], evaluated_rows=rows,
                                                 results_source=str(args.results), results_sha256=digest(args.results)))
    print(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seal = sub.add_parser("freeze")
    seal.add_argument("package", type=Path)
    seal.add_argument("--series", required=True, choices=SERIES)
    seal.add_argument("--season", required=True, type=int)
    seal.add_argument("--round", required=True, type=int)
    choice = seal.add_mutually_exclusive_group()
    choice.add_argument("--model", type=Path, help="Use an explicit base model without default pre-race updates.")
    choice.add_argument("--common-pair", action="store_true",
                        help="Freeze common_v1 and common_v2 together at one cutoff.")
    seal.add_argument("--history", type=Path, default=DATA / "races.csv")
    seal.add_argument("--publications", type=Path, default=DEFAULT_INPUTS)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("package", type=Path)
    evaluate.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else score)(args)


if __name__ == "__main__":
    main()
