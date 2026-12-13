"""Paired race-level comparisons on an identical field and outcome definition.

Metrics (P1 evaluation upgrade):
- top3_hit_rate : fraction of top-3 picks that finished on the podium (higher is better)
- brier         : mean squared error of podium probabilities (lower is better)
- log_loss      : binary cross-entropy of podium probabilities (lower is better)
- points_mae    : mean absolute error of predicted race points (lower is better)
- spearman      : within-race Spearman rank correlation against full finishing order (higher is better)
- ndcg3         : within-race NDCG@3 with graded podium gains [3, 2, 1] (higher is better)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


RACE_KEY = ["series", "season", "round"]
ENTRY_KEY = [*RACE_KEY, "driver_id"]
_DCG_DISCOUNT = 1.0 / np.log2(np.array([2.0, 3.0, 4.0]))


def _race_rank_metrics(group):
    n = len(group)
    # Predicted score ordering: already sorted best-first in event_scores.
    pred_rank = np.arange(1, n + 1, dtype=float)
    if "finish" in group.columns and group["finish"].notna().any():
        finish = pd.to_numeric(group["finish"], errors="coerce").to_numpy(dtype=float)
        actual_order = np.where(np.isfinite(finish) & (finish > 0), finish, n + 1.0)
        gains = np.select([actual_order == 1, actual_order == 2, actual_order == 3], [3.0, 2.0, 1.0], default=0.0)
    else:
        pts = pd.to_numeric(group["points"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        actual_order = -pts
        gains = group["podium"].to_numpy(dtype=float) * 2.0

    # Spearman correlation between predicted rank (1=best) and actual finish (1=best)
    if np.std(actual_order) > 0 and n >= 3:
        rho = float(spearmanr(pred_rank, actual_order).statistic)
        if not np.isfinite(rho):
            rho = 0.0
    else:
        rho = 0.0

    # NDCG@3 using top-3 predicted entrants
    k = min(3, n)
    disc = _DCG_DISCOUNT[:k]
    dcg = float(np.dot(gains[:k], disc))
    ideal = float(np.dot(np.sort(gains)[::-1][:k], disc))
    ndcg3 = dcg / ideal if ideal > 0 else 0.0
    return pd.Series({"spearman": rho, "ndcg3": ndcg3})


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
    p = np.clip(ordered.probability.to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    y = ordered.podium.to_numpy(dtype=float)
    logloss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    base = ordered.assign(
        podium_hits=(picks & ordered.podium) / 3,
        brier=(ordered.probability - y) ** 2,
        log_loss=logloss,
        points_mae=(ordered.predicted_points - ordered.points).abs(),
    ).groupby(RACE_KEY, sort=False).agg(
        top3_hit_rate=("podium_hits", "sum"),
        brier=("brier", "mean"),
        log_loss=("log_loss", "mean"),
        points_mae=("points_mae", "mean"),
    )
    rank_df = ordered.groupby(RACE_KEY, sort=False).apply(_race_rank_metrics, include_groups=False)
    return base.join(rank_df)


def paired_events(before, after, *, seed=42, repetitions=5000):
    old_keys = before.set_index(ENTRY_KEY)[["podium", "points"]].sort_index()
    new_keys = after.set_index(ENTRY_KEY)[["podium", "points"]].sort_index()
    if not old_keys.equals(new_keys):
        raise ValueError("Before and after must cover the same entrants and observed outcomes.")
    # Ensure both sides use the identical observed finish order when computing Spearman/NDCG@3
    if "finish" in after.columns and "finish" not in before.columns:
        finish_map = after.set_index(ENTRY_KEY)["finish"]
        before = before.assign(finish=finish_map.reindex(pd.MultiIndex.from_frame(before[ENTRY_KEY])).to_numpy())
    elif "finish" in before.columns and "finish" not in after.columns:
        finish_map = before.set_index(ENTRY_KEY)["finish"]
        after = after.assign(finish=finish_map.reindex(pd.MultiIndex.from_frame(after[ENTRY_KEY])).to_numpy())
    old, new = event_scores(before).sort_index(), event_scores(after).sort_index()
    if old.empty:
        raise ValueError("A paired comparison requires at least one completed race.")
    return paired_units(old, new, seed=seed, repetitions=repetitions).rename(columns={"units": "races"})


def paired_units(old, new, *, seed=42, repetitions=5000):
    if not old.index.equals(new.index) or not old.columns.equals(new.columns):
        raise ValueError("Pair observations on the same races or seasons before calculating intervals.")
    rng = np.random.default_rng(seed)
    values = []
    for metric in old:
        valid = old[metric].notna() & new[metric].notna()
        a, b = old.loc[valid, metric], new.loc[valid, metric]
        delta = (b - a).to_numpy()
        lo = hi = np.nan
        if len(delta) >= 2:
            draws = rng.integers(0, len(delta), size=(repetitions, len(delta)))
            lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        values.append(dict(metric=metric, units=len(delta), before=a.mean(), after=b.mean(),
                           difference=(b - a).mean(), ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(values)
