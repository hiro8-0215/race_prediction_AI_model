"""Validate race points and grid podium changes against the frozen review_v2 forecasts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd

from grid_review import paired_grid, pick_grid_probability
from model_training import (RACE_POINTS_L1, RACE_POINTS_RESIDUAL_L2, WRC_RACE_POINTS_FORM, build_features,
                            fit_race_points, race_point_values)
from published_inputs import event_revisions, load_publications
from race_model import SERIES, read_results
from review_metrics import ENTRY_KEY, RACE_KEY, paired_events

from project_paths import DATA


REFERENCE = Path("output/review_v2")
TUNED_ROOT = Path("output/review_v2_tuned")
POINT_CANDIDATES = (*RACE_POINTS_L1, RACE_POINTS_RESIDUAL_L2)


def read_predictions(path):
    return pd.read_csv(path, dtype={"driver_id": str})


def method_rows(frame, method):
    return frame.loc[frame.method.eq(method)]


def predict_points(bundles, entries):
    return pd.concat([entries[[*ENTRY_KEY, "podium", "points"]].assign(
        method=method, predicted_points=race_point_values(bundle, entries))
        for method, bundle in bundles.items()], ignore_index=True)


def points_comparison(before, after, reference, candidate, purpose, gate_confidence):
    before = method_rows(before, reference).assign(probability=0.0)
    after = method_rows(after, candidate).assign(probability=0.0)
    scores = paired_events(before, after).set_index("metric").loc[["points_mae"]].reset_index()
    if purpose == "adoption":
        upper = scores.ci95_high.iloc[0]
        if gate_confidence != 0.95:
            gate = paired_events(before, after, confidence=gate_confidence).set_index("metric")
            upper = gate.loc["points_mae", "ci_high"]
        scores = scores.assign(adoption_ci_high=upper)
    return scores.assign(reference=reference, method=candidate, comparison=purpose)


def compare_points(base, candidates, incumbent, *, wrc_form):
    eligible = (*RACE_POINTS_L1, WRC_RACE_POINTS_FORM) if wrc_form else RACE_POINTS_L1
    gate_confidence = 1 - 2 * 0.05 / len(eligible)
    comparisons = [
        (incumbent, method, "adoption") for method in eligible
    ] + [
        ("lightgbm", RACE_POINTS_L1[0], "loss_only_direct"),
        (RACE_POINTS_RESIDUAL_L2, RACE_POINTS_L1[1], "loss_only_residual"),
        (RACE_POINTS_L1[0], RACE_POINTS_L1[1], "residual_only_l1"),
    ]
    if wrc_form:
        comparisons.append((RACE_POINTS_L1[1], WRC_RACE_POINTS_FORM, "wrc_features_only"))
    all_rows = pd.concat([base, candidates], ignore_index=True).drop(columns="predicted_top3", errors="ignore")
    return pd.concat([points_comparison(all_rows, candidates, reference, method, purpose, gate_confidence)
                      for reference, method, purpose in comparisons], ignore_index=True)


def write_points_bundle(series, folder, bundle, method, incumbent, trained_before):
    path = TUNED_ROOT / folder / f"{series}.joblib"
    if bundle is None:
        path.unlink(missing_ok=True)
        return
    save_bundle(path, dict(series=series, model=bundle, method=method, reference=incumbent,
                           trained_before=trained_before))


def save_bundle(path, artifact):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        joblib.dump(artifact, staged, compress=3)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def run_points(results, choice):
    series, end, incumbent = choice["series"], choice["test_season"], choice["points_method"]
    case = REFERENCE / series
    forward_base = read_predictions(case / "models" / f"{series}_race_folds.csv")
    wrc_form = series == "wrc"
    methods = (*POINT_CANDIDATES, WRC_RACE_POINTS_FORM) if wrc_form else POINT_CANDIDATES
    featured = build_features(results.loc[results.season.le(end)], wrc_form=wrc_form)
    years = sorted(forward_base.season.unique())
    if years[-1] >= end:
        raise ValueError("Forward selection cannot include the replay season.")
    forward = []
    for year in years:
        print(f"{series}: race points validation for {year}", flush=True)
        train = featured.loc[featured.season.lt(year)]
        valid = featured.loc[featured.season.eq(year)]
        forward.append(predict_points(fit_race_points(train, methods), valid))
    forward = pd.concat(forward, ignore_index=True)
    dev_scores = compare_points(forward_base, forward, incumbent, wrc_form=wrc_form)
    supported = dev_scores.loc[dev_scores.adoption_ci_high.lt(0)]
    method = incumbent if supported.empty else supported.sort_values(["after", "method"]).method.iloc[0]
    promoted = method != incumbent
    selection = dict(series=series, reference=incumbent, method=method, promoted=promoted,
                     selection_through=int(years[-1]), replay_season=end)
    print(f"{series}: selected {method}; fitting replay candidates", flush=True)

    train = featured.loc[featured.season.lt(end)]
    valid = featured.loc[featured.season.eq(end)]
    replay_models = fit_race_points(train, methods)
    replay = predict_points(replay_models, valid)
    replay_base = read_predictions(case / "race_predictions.csv")
    replay_scores = compare_points(replay_base, replay, incumbent, wrc_form=wrc_form)
    write_points_bundle(series, "validation_models", replay_models.get(method), method, incumbent, end)
    release = fit_race_points(featured, [method])[method] if promoted else None
    write_points_bundle(series, "release", release, method, incumbent, end + 1)
    return forward, replay, dev_scores, replay_scores, selection


def run_grid():
    base = REFERENCE / "grid"
    dev = read_predictions(base / "forward_predictions.csv")
    old_selections = json.loads((base / "selection.json").read_text(encoding="utf-8"))
    changes, forward_scores = [], []
    for original in old_selections:
        series, reference = original["series"], original["podium_method"]
        rows = dev[dev.series.eq(series)]
        if rows.season.max() != original["selection_through"] or rows.season.max() >= original["trained_before"]:
            raise ValueError(f"{series}: invalid cutoff for selecting the grid model.")
        method = pick_grid_probability(paired_grid(rows))
        selection = {**original, "method": method, "podium_method": method,
                     "use_grid_podium": method != "prerace_selected"}
        changes.append(dict(series=series, reference=reference, method=method,
                            selection_through=original["selection_through"]))
        forward_scores.append(grid_change(rows, reference, method))
        for folder in ("validation_models", "deployment"):
            path = Path(folder) / f"{series}.joblib"
            artifact = joblib.load(base / path)
            artifact["selection"] = {**selection, "trained_before": artifact["selection"]["trained_before"]}
            save_bundle(TUNED_ROOT / "grid" / path, artifact)
        print(f"{series}: grid podium {reference} -> {method}", flush=True)
    replay = read_predictions(base / "replay_predictions.csv")
    replay_scores = [grid_change(replay[replay.series.eq(change["series"])], change["reference"], change["method"])
                     for change in changes]
    return pd.concat(forward_scores), pd.concat(replay_scores), changes


def grid_change(rows, reference, method):
    # Points still use the reference policy's separate points selection.
    scores = paired_events(method_rows(rows, reference), method_rows(rows, method))
    return scores[scores.metric.ne("points_mae")].assign(series=rows.series.iloc[0], reference=reference, method=method)


def main():
    results = event_revisions(read_results(DATA / "races.csv"), load_publications())
    choices = json.loads((REFERENCE / "selection.json").read_text(encoding="utf-8"))
    TUNED_ROOT.mkdir(parents=True, exist_ok=True)
    tables, points_choices = [[], [], [], []], []
    for series in SERIES:
        choice = next(choice for choice in choices if choice["series"] == series)
        *frames, selection = run_points(results[results.series.eq(series)], choice)
        points_choices.append(selection)
        for table, frame in zip(tables, frames, strict=True):
            table.append(frame.assign(series=series))
    for name, table in zip(("points_forward_predictions", "points_replay_predictions",
                            "points_forward_comparison", "points_replay_comparison"), tables, strict=True):
        pd.concat(table, ignore_index=True).to_csv(TUNED_ROOT / f"{name}.csv", index=False, encoding="utf-8-sig")
    grid_forward, grid_replay, grid_choices = run_grid()
    for period, scores in (("forward", grid_forward), ("replay", grid_replay)):
        scores.to_csv(TUNED_ROOT / f"grid_{period}_comparison.csv", index=False, encoding="utf-8-sig")
    selections = dict(points=points_choices, grid_podium=grid_choices)
    (TUNED_ROOT / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
