"""Pair forecasts with the deployed Codex policy on the exact same fields."""
import argparse
import json

import numpy as np
import pandas as pd

from benchmark_hyperparameters import compare_cases
from common_model import ROOT
from race_calibration import POLICY, low_points, read_case, shrink_probability
from race_model import SERIES
from review_metrics import ENTRY_KEY, RACE_KEY, event_scores


def reference(replay):
    settings = json.loads(POLICY.read_text(encoding="utf8"))["release"]
    weights = pd.read_csv(POLICY.parent / "weights.csv").set_index(["series", "season"])
    frames = []
    for s in SERIES:
        config = settings[s]
        ref = read_case(s, config["podium_reference"], config["points_reference"],
                        "replay" if replay else "forward")
        ref = ref[ref.season.ge(2022)].copy()
        factor = config["uniform_weight"]
        if not replay and factor:
            factor = weights.loc[s].uniform_weight.reindex(ref.season).to_numpy()
        ref["probability"] = shrink_probability(ref.base, ref.uniform, factor)
        limit = config["low_points_limit"]
        ref["predicted_points"] = low_points(ref.original_points, limit) if limit else ref.original_points
        frames.append(ref)
    return pd.concat(frames, ignore_index=True)


def metrics(rows, old):
    prob = rows.probability.clip(1e-12, 1 - 1e-12)
    loss = -np.where(rows.podium, np.log(prob), np.log1p(-prob))
    tie = "tiebreak" if old else "predicted_points"
    order = rows.sort_values([*RACE_KEY, "probability", tie, "driver_id"],
                             ascending=[True, True, True, False, False, True])
    picks = order.groupby(RACE_KEY).cumcount().lt(3)
    scores = event_scores(rows.assign(predicted_top3=picks))
    grouped = rows.assign(log_loss=loss).groupby(RACE_KEY)
    scores["log_loss"] = grouped.log_loss.mean()
    scores["meeting"] = grouped.meeting.first()
    return scores.reset_index()


def compare(period, base):
    rows = pd.read_csv(ROOT / (period + ".csv"), dtype={"driver_id": str})
    lo = rows.season.min()
    ref = base[base.season >= lo]
    truth = ["points", "podium"]
    pd.testing.assert_frame_equal(ref.set_index(ENTRY_KEY)[truth].sort_index(),
                                  rows.set_index(ENTRY_KEY)[truth].sort_index(), check_dtype=False)
    for frame in (ref, rows):
        assert not frame.duplicated(ENTRY_KEY).any()
        assert np.isfinite(frame.predicted_points).all() and frame.probability.between(0, 1).all()
        np.testing.assert_allclose(frame.groupby(RACE_KEY).probability.sum(), 3, atol=1e-9, rtol=0)
    ref = ref.merge(rows[ENTRY_KEY + ["meeting"]], validate="one_to_one")
    paired = rows.merge(ref[ENTRY_KEY + ["predicted_points", "probability"]], on=ENTRY_KEY,
                        suffixes=("_new", "_old"), validate="one_to_one")
    paired["outcome"] = np.select([paired.podium, paired.points.le(0)], ["podium", "nonpositive"],
                                  default="other_positive")
    paired["weight"] = 1 / paired.groupby(RACE_KEY).driver_id.transform("size")
    counts = paired.groupby("series")["weight"].transform("sum")
    for variant in ("old", "new"):
        err = abs(paired["predicted_points_" + variant] - paired.points)
        paired["mae_" + variant] = err
        paired["contribution_" + variant] = err * paired.weight / counts
    bands = paired.groupby(["series", "outcome"]).agg(
        entries=("driver_id", "size"), mae_old=("mae_old", "mean"), mae_new=("mae_new", "mean"),
        old_share=("contribution_old", "sum"), new_share=("contribution_new", "sum"))
    bands["delta_contribution"] = bands.new_share - bands.old_share
    bands.to_csv(ROOT / (period + "_diagnostics.csv"))
    before, after = metrics(ref, True), metrics(rows, False)
    games = before.merge(after, on=[*RACE_KEY, "meeting"], suffixes=("_old", "_new"), validate="one_to_one")
    games.to_csv(ROOT / (period + "_races.csv"), index=False)
    summary = []
    for s in SERIES:
        for metric in ["points_mae", "brier", "top3_hit_rate", "log_loss"]:
            result = compare_cases(before[before.series.eq(s)], after[after.series.eq(s)], metric)
            summary.append(dict(period=period, series=s, **result))
    table = pd.DataFrame(summary)
    print(period, table[["series", "metric", "before", "after", "difference", "ci95_low", "ci95_high"]]
          .round(5).to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    ref = reference(False)
    tables = [compare(period, ref) for period in ("development", "nested")]
    if args.replay:
        tables.append(compare("replay", reference(True)))
    summary = pd.concat(tables)
    summary.to_csv(ROOT / "comparison.csv", index=False)
    means = summary.groupby(["period", "metric"])[["before", "after", "difference"]].mean()
    means["relative_pct"] = 100 * means.difference / means.before
    means.to_csv(ROOT / "macro.csv")


if __name__ == "__main__":
    main()
