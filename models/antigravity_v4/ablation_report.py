"""Build paired Tier-0 (core only) vs Tier-2 (core + isolated addons) ablation tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

from grid_review import prerace_rows
from review_metrics import paired_events


SERIES = ("f1", "wrc", "formula_e", "nascar")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=Path("output/ablation_core"))
    parser.add_argument("--addons", type=Path, default=Path("output/review_v3"))
    parser.add_argument("--output", type=Path, default=Path("output/review_v3/ablation_comparison.csv"))
    args = parser.parse_args()

    rows = []
    # 1. Pre-race ablation (2025-and-earlier forward folds AND 2026 replay)
    for s in SERIES:
        s0 = json.loads((args.core / s / "selection.json").read_text(encoding="utf-8"))[0]
        s2 = json.loads((args.addons / s / "selection.json").read_text(encoding="utf-8"))[0]
        for split, rel in (("forward_le2025", f"models/{s}_race_folds.csv"), ("replay_2026", "race_predictions.csv")):
            f0 = pd.read_csv(args.core / s / rel, dtype={"driver_id": str}, low_memory=False)
            f2 = pd.read_csv(args.addons / s / rel, dtype={"driver_id": str}, low_memory=False)
            for method in ("linear", "lightgbm", "random_forest", "form_blend"):
                cmp = paired_events(f0[f0.method.eq(method)], f2[f2.method.eq(method)])
                rows.append(cmp.assign(stage="prerace", split=split, series=s, comparison=f"same_family:{method}"))
            sel0 = prerace_rows(f0, {"podium": s0["podium_method"], "points": s0["points_method"]})
            sel2 = prerace_rows(f2, {"podium": s2["podium_method"], "points": s2["points_method"]})
            cmp_sel = paired_events(sel0, sel2)
            rows.append(cmp_sel.assign(stage="prerace", split=split, series=s, comparison="selected_by_target"))

    # 2. Post-qualifying grid ablation (Tier-1 base grid vs Tier-2 promoted grid)
    for split, fname in (("forward_le2025", "forward_predictions.csv"), ("replay_2026", "replay_predictions.csv")):
        g0 = pd.read_csv(args.core / "grid" / fname, dtype={"driver_id": str}, low_memory=False)
        g2 = pd.read_csv(args.addons / "grid" / fname, dtype={"driver_id": str}, low_memory=False)
        sel0_g = {r["series"]: r for r in json.loads((args.core / "grid" / "selection.json").read_text(encoding="utf-8"))}
        sel2_g = {r["series"]: r for r in json.loads((args.addons / "grid" / "selection.json").read_text(encoding="utf-8"))}
        for s in ("f1", "formula_e", "nascar"):
            b0 = prerace_rows(g0[g0.series.eq(s)], {"podium": sel0_g[s]["podium_method"], "points": sel0_g[s]["points_method"]})
            b2 = prerace_rows(g2[g2.series.eq(s)], {"podium": sel2_g[s]["podium_method"], "points": sel2_g[s]["points_method"]})
            cmp = paired_events(b0, b2)
            rows.append(cmp.assign(stage="post_grid", split=split, series=s, comparison="selected_by_target"))

    table = pd.concat(rows, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(table)} ablation comparisons to {args.output}")


if __name__ == "__main__":
    main()
