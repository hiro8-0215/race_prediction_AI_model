"""Extract isolated, series-specific addon tables without altering core data/races.csv.

Each addon table is keyed by (series, season, round, driver_id) and separates:
- prerace_*  : known strictly before the event cutoff (e.g. WRC Day-1 road order from prior standings)
- hist_*     : race-outcome signals aggregated ONLY over prior races (event_date < cutoff_date)
- weekend_*  : post-practice / post-qualifying signals used ONLY in grid-updated forecasts
               (and strictly from prior races when summarized as pre-race history)
"""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import fetch_sources
from race_model import read_results


def _f1_addons(races, cache):
    version = "f1db-2026.csv.zip" if (cache / "f1db-2026.csv.zip").exists() else "f1db.csv.zip"
    f1 = races[races.series.eq("f1")].copy()
    years = set(f1.season.unique())
    with zipfile.ZipFile(cache / version) as archive:
        def read_df(name):
            with io.TextIOWrapper(archive.open(f"f1db-{name}.csv"), encoding="utf-8-sig") as stream:
                df = pd.read_csv(stream, low_memory=False)
            if "year" in df.columns:
                df = df[df["year"].isin(years)].rename(columns={"year": "season"})
            return df

        qual = read_df("races-qualifying-results")
        for col in ("positionNumber", "timeMillis", "q1Millis", "q2Millis", "q3Millis", "gapMillis"):
            qual[col] = pd.to_numeric(qual[col], errors="coerce")
        qual["best_q_ms"] = qual[["q3Millis", "q2Millis", "q1Millis", "timeMillis"]].min(axis=1)
        pole_ms = qual.groupby(["season", "round"])["best_q_ms"].transform("min")
        qual["weekend_quali_gap_pct"] = ((qual["best_q_ms"] - pole_ms) / pole_ms).clip(0.0, 0.12)
        qual["weekend_q3_reached"] = (qual["q3Millis"].notna() | qual["positionNumber"].le(10)).astype(float)
        qual_slim = qual[["season", "round", "driverId", "positionNumber", "weekend_quali_gap_pct",
                          "weekend_q3_reached"]].rename(
            columns={"driverId": "driver_id", "positionNumber": "qual_pos_from_q"})
        qual_slim = qual_slim.drop_duplicates(["season", "round", "driver_id"], keep="first")

        grid = read_df("races-starting-grid-positions")
        for col in ("positionNumber", "qualificationPositionNumber", "gridPenaltyPositions"):
            grid[col] = pd.to_numeric(grid[col], errors="coerce")
        grid_slim = grid[["season", "round", "driverId", "positionNumber", "qualificationPositionNumber",
                          "gridPenaltyPositions"]].rename(
            columns={"driverId": "driver_id", "positionNumber": "start_grid_pos",
                     "qualificationPositionNumber": "qual_pos_from_grid",
                     "gridPenaltyPositions": "declared_penalty"})
        grid_slim = grid_slim.drop_duplicates(["season", "round", "driver_id"], keep="first")

        fp_frames = []
        for idx in (1, 2, 3):
            fp = read_df(f"races-free-practice-{idx}-results")
            if fp.empty:
                continue
            fp["positionNumber"] = pd.to_numeric(fp["positionNumber"], errors="coerce")
            fp["timeMillis"] = pd.to_numeric(fp["timeMillis"], errors="coerce")
            n_cars = fp.groupby(["season", "round"])["driverId"].transform("size").clip(lower=1)
            fp["fp_pct"] = ((n_cars + 0.5 - fp["positionNumber"]) / n_cars).clip(0.0, 1.0)
            best_ms = fp.groupby(["season", "round"])["timeMillis"].transform("min")
            fp["fp_gap"] = ((fp["timeMillis"] - best_ms) / best_ms).clip(0.0, 0.12)
            fp_frames.append(fp[["season", "round", "driverId", "fp_pct", "fp_gap"]])
        fp_all = pd.concat(fp_frames, ignore_index=True)
        fp_agg = fp_all.groupby(["season", "round", "driverId"], as_index=False).agg(
            weekend_fp_best_pct=("fp_pct", "max"),
            weekend_fp_mean_pct=("fp_pct", "mean"),
            weekend_fp_gap_pct=("fp_gap", "min"),
        ).rename(columns={"driverId": "driver_id"})

    out = f1[["series", "season", "round", "driver_id", "finish"]].merge(
        qual_slim, on=["season", "round", "driver_id"], how="left").merge(
        grid_slim, on=["season", "round", "driver_id"], how="left").merge(
        fp_agg, on=["season", "round", "driver_id"], how="left")
    out["weekend_qualifying_pos"] = out["qual_pos_from_q"].combine_first(out["qual_pos_from_grid"])
    field_n = out.groupby(["season", "round"])["driver_id"].transform("size").clip(lower=1)
    out["weekend_quali_pct"] = ((field_n + 0.5 - out["weekend_qualifying_pos"]) / field_n).clip(0.0, 1.0)
    inferred_pen = (out["start_grid_pos"] - out["weekend_qualifying_pos"]).clip(lower=0)
    out["weekend_grid_penalty"] = out["declared_penalty"].combine_first(inferred_pen).fillna(0.0).clip(0.0, 20.0)
    out["hist_dnf"] = out["finish"].isna().astype(float)
    return out[["series", "season", "round", "driver_id", "hist_dnf",
                "weekend_qualifying_pos", "weekend_quali_pct", "weekend_grid_penalty",
                "weekend_quali_gap_pct", "weekend_q3_reached",
                "weekend_fp_best_pct", "weekend_fp_mean_pct", "weekend_fp_gap_pct"]]


def _wrc_addons(races):
    """WRC Day-1 road order is set strictly by championship standings BEFORE the rally."""
    wrc = races[races.series.eq("wrc")].sort_values(["season", "round", "driver_id"]).copy()
    records = []
    prev_season_pts = {}
    for season, season_df in wrc.groupby("season", sort=True):
        cum_pts = {}
        for round_no, grp in season_df.groupby("round", sort=True):
            # Round 1 uses prior season standings; Rounds 2+ use current season cumulative points.
            ref = prev_season_pts if round_no == 1 else cum_pts
            pts_before = grp["driver_id"].map(lambda d: ref.get(d, 0.0)).to_numpy(dtype=float)
            # Deterministic tie-break by prior season points then driver_id
            prev_pts = grp["driver_id"].map(lambda d: prev_season_pts.get(d, 0.0)).to_numpy(dtype=float)
            order_df = pd.DataFrame({
                "driver_id": grp["driver_id"].to_numpy(),
                "pts_before": pts_before,
                "prev_pts": prev_pts,
                "surface": grp["surface"].astype(str).to_numpy(),
                "finish": grp["finish"].to_numpy(),
                "points": grp["points"].to_numpy(dtype=float),
            }).sort_values(["pts_before", "prev_pts", "driver_id"], ascending=[False, False, True])
            n = len(order_df)
            order_df["prerace_road_order"] = np.arange(1, n + 1, dtype=float)
            order_df["prerace_road_order_pct"] = (n + 0.5 - order_df["prerace_road_order"]) / max(n, 1)
            front_exposure = np.clip(1.0 - (order_df["prerace_road_order"] - 1.0) / 5.0, 0.0, 1.0)
            is_gravel = order_df["surface"].eq("gravel").astype(float)
            is_tarmac = order_df["surface"].eq("tarmac").astype(float)
            order_df["prerace_gravel_sweep"] = is_gravel * front_exposure
            order_df["prerace_tarmac_clean"] = is_tarmac * front_exposure
            order_df["hist_dnf"] = pd.isna(order_df["finish"]).astype(float)
            order_df["series"] = "wrc"
            order_df["season"] = int(season)
            order_df["round"] = int(round_no)
            records.append(order_df[["series", "season", "round", "driver_id", "hist_dnf",
                                     "prerace_road_order", "prerace_road_order_pct",
                                     "prerace_gravel_sweep", "prerace_tarmac_clean"]])
            for did, pts in zip(grp["driver_id"], grp["points"], strict=True):
                cum_pts[did] = cum_pts.get(did, 0.0) + float(pts)
        prev_season_pts = cum_pts.copy()
    return pd.concat(records, ignore_index=True)


def _nascar_addons(races, cache, stages_path):
    nascar = races[races.series.eq("nascar")].copy()
    years = sorted(nascar.season.unique())
    rows = []
    fetch_sources.CACHE = cache
    for year in years:
        for round_no, summary in enumerate(fetch_sources.nascar_schedule(int(year)), 1):
            race_id = summary["race_id"]
            path = cache / f"nascar-race-{year}-{race_id}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_bytes())
            wr = payload["weekend_race"][0]
            actual_laps = float(wr.get("actual_laps") or wr.get("scheduled_laps") or 1)
            prac_map = {}
            qual_delta_map = {}
            for run in payload.get("weekend_runs", []):
                rtype = run.get("run_type")
                res = run.get("results") or []
                if not res:
                    continue
                n_run = max(len(res), 1)
                if rtype == 1:  # Practice
                    for item in res:
                        did = str(item.get("driver_id"))
                        pos = item.get("finishing_position")
                        if pos and pos > 0:
                            pct = float(np.clip((n_run + 0.5 - pos) / n_run, 0.0, 1.0))
                            prac_map[did] = max(prac_map.get(did, 0.0), pct)
                elif rtype == 2:  # Qualifying
                    speeds = [float(x["best_lap_speed"]) for x in res if x.get("best_lap_speed") and float(x["best_lap_speed"]) > 0]
                    top_speed = max(speeds) if speeds else None
                    for item in res:
                        did = str(item.get("driver_id"))
                        spd = float(item.get("best_lap_speed") or 0)
                        if top_speed and spd > 0:
                            qual_delta_map[did] = float(np.clip((top_speed - spd) / top_speed, 0.0, 0.15))
            n_field = max(len(wr.get("results", [])), 1)
            for item in wr.get("results", []):
                did = str(item["driver_id"])
                qpos = item.get("qualifying_position")
                qpos = float(qpos) if qpos and qpos > 0 else np.nan
                spos = item.get("starting_position")
                spos = float(spos) if spos and spos > 0 else np.nan
                laps_led = float(item.get("laps_led") or 0.0)
                status = str(item.get("finishing_status") or "")
                rows.append({
                    "series": "nascar",
                    "season": int(year),
                    "round": int(round_no),
                    "driver_id": did,
                    "hist_laps_led_share": float(np.clip(laps_led / max(actual_laps, 1.0), 0.0, 1.0)),
                    "hist_dnf": float(status.lower() != "running") if status else np.nan,
                    "weekend_qualifying_pos": qpos,
                    "weekend_quali_pct": float(np.clip((n_field + 0.5 - qpos) / n_field, 0.0, 1.0)) if np.isfinite(qpos) else np.nan,
                    "weekend_grid_penalty": float(max(0.0, spos - qpos)) if (np.isfinite(qpos) and np.isfinite(spos)) else 0.0,
                    "weekend_quali_gap_pct": qual_delta_map.get(did, np.nan),
                    "weekend_fp_best_pct": prac_map.get(did, np.nan),
                })
    df = pd.DataFrame(rows).drop_duplicates(["series", "season", "round", "driver_id"], keep="first")
    if stages_path.exists():
        stages = pd.read_csv(stages_path, dtype={"driver_id": str}).assign(series="nascar")
        df = df.merge(stages[["series", "season", "round", "driver_id", "stage_points"]].rename(
            columns={"stage_points": "hist_stage_points"}),
            on=["series", "season", "round", "driver_id"], how="left")
    else:
        df["hist_stage_points"] = np.nan
    out = nascar[["series", "season", "round", "driver_id"]].merge(
        df, on=["series", "season", "round", "driver_id"], how="left")
    return out


def _formula_e_addons(races_with_history):
    fe = races_with_history[races_with_history.series.eq("formula_e")].copy()
    n = fe.groupby(["season", "round"])["driver_id"].transform("size").clip(lower=1)
    gpos = pd.to_numeric(fe["grid_position"], errors="coerce")
    fpos = pd.to_numeric(fe["finish"], errors="coerce")
    fe["weekend_qualifying_pos"] = gpos.where(gpos > 0)
    fe["weekend_quali_pct"] = ((n + 0.5 - fe["weekend_qualifying_pos"]) / n).clip(0.0, 1.0)
    finish_pct = ((n + 0.5 - fpos.where(fpos > 0)) / n).clip(0.0, 1.0).fillna(0.0)
    fe["hist_racecraft_gain"] = (finish_pct - fe["weekend_quali_pct"]).where(fe["weekend_quali_pct"].notna())
    fe["hist_dnf"] = fpos.isna().astype(float)
    return fe[["series", "season", "round", "driver_id", "hist_dnf", "hist_racecraft_gain",
               "weekend_qualifying_pos", "weekend_quali_pct"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--history-data", type=Path, default=Path("data/races_with_history.csv"))
    parser.add_argument("--stages", type=Path, default=Path("data/nascar_stages.csv"))
    parser.add_argument("--cache", type=Path, default=Path("../.data-cache"))
    parser.add_argument("--output", type=Path, default=Path("data/addons"))
    args = parser.parse_args()
    races = read_results(args.data)
    history_races = read_results(args.history_data)
    args.output.mkdir(parents=True, exist_ok=True)
    builders = {
        "f1": _f1_addons(races, args.cache),
        "wrc": _wrc_addons(races),
        "nascar": _nascar_addons(races, args.cache, args.stages),
        "formula_e": _formula_e_addons(history_races),
    }
    manifest = {}
    for series, frame in builders.items():
        if frame.duplicated(["series", "season", "round", "driver_id"]).any():
            raise ValueError(f"Duplicate keys in {series} addon table.")
        path = args.output / f"{series}_addons.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        cov = {col: round(float(frame[col].notna().mean() * 100), 1)
               for col in frame.columns if col not in ("series", "season", "round", "driver_id")}
        manifest[series] = {"file": path.name, "rows": int(len(frame)), "coverage_pct": cov}
        print(f"{series:10s}: {len(frame):5d} rows | coverage={cov}")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
