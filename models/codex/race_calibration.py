"""Calibrate pre-race forecasts from archived, out-of-year predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from review_metrics import ENTRY_KEY, RACE_KEY, event_scores

from project_paths import DATA


ROOT = Path("output/race_calibration")
POLICY = ROOT / "selection.json"
LIMIT = 4.0
PODIUM_INPUTS = ("base", "random_forest", "lightgbm", "uniform")


def low_points(points, limit):
    """Shrink low estimates smoothly towards zero, preserving order and the upper range."""
    values = np.asarray(points, dtype=float)
    return values * np.minimum(1.0, values / limit)


def podium_inputs(frame, base, forest, lightgbm):
    count = frame.groupby(RACE_KEY).driver_id.transform("size").to_numpy()
    return np.column_stack([base, forest, lightgbm, 3 / count])


def fit_blend(frame):
    # Give each race equal weight. A small penalty stabilizes correlated inputs.
    matrix = frame[list(PODIUM_INPUTS)].to_numpy()
    observed = frame.podium.to_numpy(float)
    weights = 1 / frame.groupby(RACE_KEY).driver_id.transform("size").to_numpy()

    def loss(coef):
        error = matrix @ coef - observed
        return np.average(error ** 2, weights=weights) + 0.0005 * np.dot(coef, coef)

    result = minimize(loss, np.full(matrix.shape[1], 1 / matrix.shape[1]), method="SLSQP",
                      bounds=[(0, 1)] * matrix.shape[1],
                      constraints={"type": "eq", "fun": lambda coef: coef.sum() - 1},
                      options={"ftol": 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return (result.x / result.x.sum()).tolist()


def fit_shrinkage(frame):
    """Minimize race-weighted Brier along the line to a uniform three-slot forecast."""
    delta = frame.uniform - frame.base
    weights = 1 / frame.groupby(RACE_KEY).driver_id.transform("size")
    denominator = np.dot(weights * delta, delta)
    if denominator == 0:
        return 0.0
    optimum = np.dot(weights * delta, frame.podium - frame.base) / denominator
    return float(np.clip(optimum, 0, 0.95))


def shrink_probability(probability, uniform, factor):
    return (1 - factor) * probability + factor * uniform


def apply_calibration(result, policy):
    if (not result.podium_model.eq(policy["podium_reference"]).all()
            or not result.points_model.eq(policy["points_reference"]).all()):
        raise ValueError("The requested calibration does not match the active race models.")
    factor = policy["uniform_weight"]
    if factor:
        size = result.groupby(RACE_KEY).driver_id.transform("size")
        result["probability"] = shrink_probability(result.probability, 3 / size, factor)
        result["podium_model"] = policy["podium_reference"] + "_smoothed"
    limit = policy["low_points_limit"]
    if limit:
        result["predicted_points"] = low_points(result.predicted_points, limit)
        result["points_model"] = policy["points_reference"] + "_calibrated"


def read_case(series, podium, points, period):
    from tune_race_models import REFERENCE, TUNED_ROOT, method_rows, read_predictions

    folder = REFERENCE / series
    path = folder / "models" / f"{series}_race_folds.csv" if period == "forward" else folder / "race_predictions.csv"
    forecasts = read_predictions(path)
    base = method_rows(forecasts, podium).set_index(ENTRY_KEY).sort_index()
    targets = ["podium", "points"]

    def aligned(rows, method):
        selected = method_rows(rows, method).set_index(ENTRY_KEY).sort_index()
        pd.testing.assert_frame_equal(base[targets], selected[targets], check_dtype=False)
        return selected

    if points.startswith("lightgbm_"):
        table = read_predictions(TUNED_ROOT / f"points_{period}_predictions.csv")
        table = table[table.series.eq(series)]
    else:
        table = forecasts
    reference = aligned(table, points)
    forest = aligned(forecasts, "random_forest")
    lightgbm = aligned(forecasts, "lightgbm")
    rows = base[targets].reset_index()
    rows[list(PODIUM_INPUTS)] = podium_inputs(rows, base.probability, forest.probability, lightgbm.probability)
    rows["tiebreak"] = base.predicted_points.to_numpy()
    rows["original_points"] = reference.predicted_points.to_numpy()
    if rows.duplicated(ENTRY_KEY).any() or rows.isna().any().any():
        raise ValueError(f"{series}: incomplete or duplicate forecasts")
    return rows


def evaluate(rows, factor, limit, *, blend=None):
    probability = shrink_probability(rows.base, rows.uniform, factor)
    if blend is not None:
        probability = rows[list(PODIUM_INPUTS)].to_numpy() @ blend
    points = rows.original_points if limit is None else low_points(rows.original_points, limit)
    # The podium tiebreak must come from the podium model, even when points are calibrated.
    scored = rows.assign(probability=probability, predicted_points=rows.tiebreak)
    scores = event_scores(scored)
    errors = rows.assign(error=np.abs(points - rows.points))
    scores["points_mae"] = errors.groupby(RACE_KEY).error.mean()
    return scores.reset_index()


def compare(before, after, meetings):
    from benchmark_hyperparameters import compare_cases

    old = before.merge(meetings, on=RACE_KEY, how="left", validate="one_to_one")
    new = after.merge(meetings, on=RACE_KEY, how="left", validate="one_to_one")
    if old.meeting.isna().any() or new.meeting.isna().any():
        raise ValueError("Missing meeting IDs")
    return pd.DataFrame([compare_cases(old, new, metric) for metric in ("points_mae", "brier", "top3_hit_rate")])


def diagnostics(rows):
    rare = rows.base.lt(1e-6)
    low = rows.original_points.between(0.5, 1.5, inclusive="right")
    return dict(entries=len(rows), near_zero_entries=int(rare.sum()), actual_podium_rate=rows.loc[rare, "podium"].mean(),
                low_entries=int(low.sum()), low_prediction_mean=rows.loc[low, "original_points"].mean(),
                low_actual_median=rows.loc[low, "points"].median(), zero_points_rate=rows.points.eq(0).mean())


def main():
    from tune_race_models import REFERENCE, TUNED_ROOT

    choices = json.loads((REFERENCE / "selection.json").read_text(encoding="utf-8"))
    tuned = json.loads((TUNED_ROOT / "selection.json").read_text(encoding="utf-8"))["points"]
    point_methods = {row["series"]: row["method"] for row in tuned}
    meetings = pd.read_csv(DATA / "races.csv", usecols=[*RACE_KEY, "meeting"]).drop_duplicates()
    selected, comparisons, diagnostics_rows, yearly, folds = {}, [], [], [], []
    for case in choices:
        series, end = case["series"], case["test_season"]
        podium, points = case["podium_method"], point_methods[series]
        dev = read_case(series, podium, points, "forward")
        years = sorted(dev.season.unique())
        if years[-1] >= end or len(years) < 3:
            raise ValueError("Invalid calibration years")
        diagnostics_rows.append(dict(series=series, **diagnostics(dev)))
        actual, candidate, blended = [], [], []
        for year in years[2:]:
            past = dev[dev.season.lt(year)]
            valid = dev[dev.season.eq(year)]
            weights = fit_blend(past)
            factor = fit_shrinkage(past)
            folds.append(dict(series=series, season=year, trained_through=past.season.max(),
                              uniform_weight=factor,
                              **dict(zip(PODIUM_INPUTS, weights, strict=True))))
            actual.append(evaluate(valid, 0, None))
            candidate.append(evaluate(valid, factor, LIMIT))
            blended.append(evaluate(valid, 0, None, blend=weights))
        before, after = pd.concat(actual), pd.concat(candidate)
        summary = compare(before, after, meetings)
        comparisons.append(compare(before, pd.concat(blended), meetings).assign(series=series, period="development_blend"))
        comparisons.append(summary.assign(series=series, period="development_candidate"))
        metrics = summary.set_index("metric")
        deltas = after.groupby("season").mean(numeric_only=True) - before.groupby("season").mean(numeric_only=True)
        yearly.append(deltas[["points_mae", "brier", "top3_hit_rate"]].reset_index().assign(series=series))
        use_points = metrics.loc["points_mae", "ci95_high"] < 0 and (deltas.points_mae < 0).mean() >= 0.75
        use_podium = (metrics.loc["brier", "ci95_high"] < 0 and (deltas.brier < 0).mean() >= 0.75
                      and abs(metrics.loc["top3_hit_rate", "difference"]) < 1e-12)
        selected[series] = dict(podium_reference=podium, points_reference=points, trained_through=int(years[-1]),
                                uniform_weight=fit_shrinkage(dev) if use_podium else 0.0,
                                low_points_limit=LIMIT if use_points else None)

    validation = {series: policy.copy() for series, policy in selected.items()}
    for series, policy in selected.items():
        replay = read_case(series, policy["podium_reference"], policy["points_reference"], "replay")
        if not replay.season.eq(policy["trained_through"] + 1).all():
            raise ValueError("Invalid replay season")
        before = evaluate(replay, 0, None)
        after = evaluate(replay, policy["uniform_weight"], policy["low_points_limit"])
        assessment = compare(before, after, meetings)
        comparisons.append(assessment.assign(series=series, period="replay_candidate"))
        # The previously seen replay can veto a regression, so report pre-veto scores separately.
        differences = assessment.set_index("metric").difference
        policy["replay_guard_year"] = int(replay.season.max())
        if differences.points_mae > 0:
            policy["low_points_limit"] = None
        if differences.brier > 0:
            policy["uniform_weight"] = 0.0
        deployed = evaluate(replay, policy["uniform_weight"], policy["low_points_limit"])
        comparisons.append(compare(before, deployed, meetings).assign(series=series, period="replay_deployed"))
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("comparisons", pd.concat(comparisons)), ("annual_deltas", pd.concat(yearly)),
                       ("weights", pd.DataFrame(folds)), ("diagnostics", pd.DataFrame(diagnostics_rows))):
        rows.to_csv(ROOT / f"{name}.csv", index=False, encoding="utf-8-sig")
    policy_data = dict(validation=validation, release=selected)
    temporary = POLICY.with_suffix(".tmp")
    temporary.write_text(json.dumps(policy_data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(POLICY)
    print(pd.concat(comparisons).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
