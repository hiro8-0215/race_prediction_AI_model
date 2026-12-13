"""Paired race-level comparisons on an identical field and outcome definition."""

import numpy as np
import pandas as pd


RACE_KEY = ["series", "season", "round"]
ENTRY_KEY = [*RACE_KEY, "driver_id"]


def event_scores(frame):
    ordered = frame.sort_values(
        [*RACE_KEY, "probability", "predicted_points", "driver_id"],
        ascending=[True, True, True, False, False, True],
    ).copy()
    if ordered.duplicated(ENTRY_KEY).any():
        raise ValueError("Comparison requires a single prediction per entrant and race.")
    picks = ordered.groupby(RACE_KEY, sort=False).cumcount().lt(3)
    if "predicted_top3" in ordered:
        picks = ordered.predicted_top3
    return ordered.assign(
        podium_hits=(picks & ordered.podium) / 3,
        brier=(ordered.probability - ordered.podium.astype(float)) ** 2,
        points_mae=(ordered.predicted_points - ordered.points).abs(),
    ).groupby(RACE_KEY, sort=False).agg(
        top3_hit_rate=("podium_hits", "sum"),
        brier=("brier", "mean"),
        points_mae=("points_mae", "mean"),
    )


def paired_events(before, after, *, seed=42, repetitions=5000, confidence=0.95):
    old_keys = before.set_index(ENTRY_KEY)[["podium", "points"]].sort_index()
    new_keys = after.set_index(ENTRY_KEY)[["podium", "points"]].sort_index()
    if not old_keys.equals(new_keys):
        raise ValueError("Before and after must cover the same entrants and observed outcomes.")
    old, new = event_scores(before).sort_index(), event_scores(after).sort_index()
    if old.empty:
        raise ValueError("A paired comparison requires at least one completed race.")
    return paired_units(old, new, seed=seed, repetitions=repetitions, confidence=confidence).rename(
        columns={"units": "races"})


def paired_units(old, new, *, seed=42, repetitions=5000, confidence=0.95):
    if not old.index.equals(new.index) or not old.columns.equals(new.columns):
        raise ValueError("Pair observations on the same races or seasons before calculating intervals.")
    rng = np.random.default_rng(seed)
    tail = 0.025 if confidence == 0.95 else (1 - confidence) / 2
    values = []
    for metric in old:
        valid = old[metric].notna() & new[metric].notna()
        a, b = old.loc[valid, metric], new.loc[valid, metric]
        delta = (b - a).to_numpy()
        lo = hi = np.nan
        if len(delta) >= 2:
            draws = rng.integers(0, len(delta), size=(repetitions, len(delta)))
            lo, hi = np.quantile(delta[draws].mean(axis=1), [tail, 1 - tail])
        values.append(dict(metric=metric, units=len(delta), before=a.mean(), after=b.mean(),
                           difference=(b - a).mean(), ci95_low=lo, ci95_high=hi))
    result = pd.DataFrame(values)
    if confidence != 0.95:
        result = result.rename(columns={"ci95_low": "ci_low", "ci95_high": "ci_high"})
    return result
