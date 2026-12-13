"""Isolated series-specific addon loader and strictly causal feature builders.

Design contract (research-aligned tier separation):
- Tier 0 (core): uses ONLY data/races.csv common columns + common past-finish Elo.
- Tier 2 (addons): left-joins isolated CSVs from data/addons/<series>_addons.csv on
  (series, season, round, driver_id) while enforcing strict cutoff causality:
  * prerace_* columns are known strictly before the event (e.g. WRC Day-1 road order).
  * hist_* and weekend_* columns are aggregated ONLY from prior races (event_date < cutoff)
    for pre-race models.
  * current-event weekend_* columns are exposed ONLY to post-qualifying grid models.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ADDONS_DIR = Path("data/addons")
JOIN_KEY = ["series", "season", "round", "driver_id"]

PRERACE_ADDON_FEATURES = (
    "addon_road_order_pct",
    "addon_gravel_sweep",
    "addon_tarmac_clean",
    "addon_recent_dnf_rate",
    "addon_recent_quali_pct",
    "addon_long_quali_pct",
    "addon_team_quali_pct",
    "addon_field_quali_edge",
    "addon_recent_quali_gap",
    "addon_recent_q3_rate",
    "addon_recent_fp_pct",
    "addon_recent_laps_led",
    "addon_long_laps_led",
    "addon_recent_stage_pts",
    "addon_recent_racecraft",
)

GRID_ADDON_FEATURES = (
    "addon_wk_quali_pct",
    "addon_wk_quali_edge",
    "addon_wk_grid_penalty",
    "addon_wk_penalty_flag",
    "addon_wk_quali_gap_pct",
    "addon_wk_q3_reached",
    "addon_wk_fp_best_pct",
    "addon_wk_fp_gap_pct",
    "addon_recent_racecraft",
    "addon_recent_laps_led",
    "addon_recent_dnf_rate",
)


def load_addons(series, addons_dir=DEFAULT_ADDONS_DIR):
    if addons_dir is None:
        return None
    path = Path(addons_dir) / f"{series}_addons.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"driver_id": str}, low_memory=False)


def attach_addons(frame, addons_dir=DEFAULT_ADDONS_DIR):
    """Left-join isolated series addon tables onto a race frame without mutating core CSVs."""
    if addons_dir is None or frame.empty:
        return frame
    parts = []
    for series, grp in frame.groupby("series", sort=False):
        addon = load_addons(series, addons_dir)
        if addon is None:
            parts.append(grp)
            continue
        extra_cols = [c for c in addon.columns if c not in JOIN_KEY and c not in grp.columns]
        if not extra_cols:
            parts.append(grp)
            continue
        merged = grp.merge(addon[[*JOIN_KEY, *extra_cols]], on=JOIN_KEY, how="left", validate="one_to_one")
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def _exp_group_mean(history, group_col, value_col, cutoff, half_life_days, max_rows):
    if history.empty or value_col not in history.columns:
        return pd.Series(dtype=float)
    valid = history.dropna(subset=[group_col, value_col])
    if valid.empty:
        return pd.Series(dtype=float)
    recent = valid.groupby(group_col, sort=False).tail(max_rows).copy()
    age = (cutoff - recent["event_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
    w = np.exp2(-age / half_life_days)
    recent["_w"] = w
    recent["_wv"] = w * recent[value_col].to_numpy(dtype=float)
    agg = recent.groupby(group_col, sort=False)[["_w", "_wv"]].sum()
    return agg["_wv"] / agg["_w"]


def add_prerace_addon_features(target, prior):
    """Compute strictly causal pre-race addon features from `prior` (event_date < cutoff) and `prerace_*`."""
    cutoff = target["cutoff_date"].iloc[0]

    # 1. Pre-race deterministic signals (e.g. WRC Day-1 road order from prior standings)
    for src, dst in (
        ("prerace_road_order_pct", "addon_road_order_pct"),
        ("prerace_gravel_sweep", "addon_gravel_sweep"),
        ("prerace_tarmac_clean", "addon_tarmac_clean"),
    ):
        target[dst] = target[src].astype(float) if src in target.columns else np.nan

    # 2. Strictly historical signals (NEVER read current-race hist_* or weekend_* from `target`)
    hist_specs = (
        ("hist_dnf", "addon_recent_dnf_rate", 240.0, 12),
        ("weekend_quali_pct", "addon_recent_quali_pct", 180.0, 6),
        ("weekend_quali_pct", "addon_long_quali_pct", 365.0, 16),
        ("weekend_quali_gap_pct", "addon_recent_quali_gap", 180.0, 6),
        ("weekend_q3_reached", "addon_recent_q3_rate", 180.0, 6),
        ("weekend_fp_best_pct", "addon_recent_fp_pct", 180.0, 6),
        ("hist_laps_led_share", "addon_recent_laps_led", 180.0, 6),
        ("hist_laps_led_share", "addon_long_laps_led", 365.0, 16),
        ("hist_stage_points", "addon_recent_stage_pts", 180.0, 6),
        ("hist_racecraft_gain", "addon_recent_racecraft", 240.0, 12),
    )
    for src, dst, half_life, max_rows in hist_specs:
        if src in prior.columns and prior[src].notna().any():
            vals = _exp_group_mean(prior, "driver_id", src, cutoff, half_life, max_rows)
            target[dst] = target["driver_id"].map(vals)
        else:
            target[dst] = np.nan

    if "weekend_quali_pct" in prior.columns and prior["weekend_quali_pct"].notna().any() and "team" in prior.columns:
        team_prior = prior.dropna(subset=["team"]).assign(team=lambda df: df["team"].astype(str))
        tvals = _exp_group_mean(team_prior, "team", "weekend_quali_pct", cutoff, 240.0, 16)
        target["addon_team_quali_pct"] = target["team"].astype(str).map(tvals)
    else:
        target["addon_team_quali_pct"] = np.nan

    if target["addon_recent_quali_pct"].notna().any():
        q_mean = target.groupby(["season", "round"])["addon_recent_quali_pct"].transform("mean")
        target["addon_field_quali_edge"] = target["addon_recent_quali_pct"] - q_mean
    else:
        target["addon_field_quali_edge"] = np.nan

    return target


def add_grid_addon_features(entries, history, base_features):
    """Attach post-qualifying weekend_* signals plus historical racecraft/laps-led for grid models."""
    out = base_features.copy()
    # Current-event weekend signals (known once qualifying & starting grid are published)
    if "weekend_quali_pct" in entries.columns and entries["weekend_quali_pct"].notna().any():
        out["addon_wk_quali_pct"] = pd.to_numeric(entries["weekend_quali_pct"], errors="coerce")
        grp = [entries["season"], entries["round"]]
        out["addon_wk_quali_edge"] = out["addon_wk_quali_pct"] - out["addon_wk_quali_pct"].groupby(grp).transform("mean")
    else:
        out["addon_wk_quali_pct"] = np.nan
        out["addon_wk_quali_edge"] = np.nan

    if "weekend_grid_penalty" in entries.columns and entries["weekend_grid_penalty"].notna().any():
        pen = pd.to_numeric(entries["weekend_grid_penalty"], errors="coerce").fillna(0.0)
        out["addon_wk_grid_penalty"] = np.log1p(pen.clip(lower=0.0))
        out["addon_wk_penalty_flag"] = (pen > 0).astype(float)
    else:
        out["addon_wk_grid_penalty"] = np.nan
        out["addon_wk_penalty_flag"] = np.nan

    for src, dst in (
        ("weekend_quali_gap_pct", "addon_wk_quali_gap_pct"),
        ("weekend_q3_reached", "addon_wk_q3_reached"),
        ("weekend_fp_best_pct", "addon_wk_fp_best_pct"),
        ("weekend_fp_gap_pct", "addon_wk_fp_gap_pct"),
    ):
        if src in entries.columns and entries[src].notna().any():
            out[dst] = pd.to_numeric(entries[src], errors="coerce")
        else:
            out[dst] = np.nan

    # Strictly historical signals (event_date < cutoff_date)
    hist_cols = ("hist_racecraft_gain", "hist_laps_led_share", "hist_dnf")
    dst_cols = ("addon_recent_racecraft", "addon_recent_laps_led", "addon_recent_dnf_rate")
    for dst in dst_cols:
        out[dst] = np.nan
    available = [(s, d) for s, d in zip(hist_cols, dst_cols, strict=True) if s in history.columns and history[s].notna().any()]
    if available:
        for cutoff, grp in entries.groupby("cutoff_date", sort=True):
            prior = history[history["event_date"] < cutoff]
            if prior.empty:
                continue
            for src, dst in available:
                vals = _exp_group_mean(prior, "driver_id", src, cutoff, 240.0, 12)
                out.loc[grp.index, dst] = grp["driver_id"].map(vals).to_numpy()
    return out
