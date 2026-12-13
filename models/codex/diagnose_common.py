"""Read-only checks of common_v1. All new files live under output/common_v1_audit."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common_form import build_features
from common_model import (ROOT, INPUTS, ranking, with_rank, point_forecasts)
from train_common import train_fold, earlier, KEYS
from project_paths import DATA
from published_inputs import event_revisions, load_publications
from race_model import read_results
from review_metrics import ENTRY_KEY, RACE_KEY
from race_calibration import low_points

OUT = Path("output/common_v1_audit")


def read(path):
    return pd.read_csv(path, dtype={"driver_id": str})


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for path in [ROOT / "policy.json", DATA / "races.csv", DATA / "published_inputs.json"]:
        assert checksum(path) == manifest["sha256"][path.name]
    data = event_revisions(read_results(DATA / "races.csv"), load_publications())
    rows = build_features(data, data)
    stack = pd.DataFrame()
    results, counts = [], []
    for year in range(2020, 2027):
        valid = rows[rows.season == year]
        cutoff = valid.cutoff_date.min().normalize()
        if year == 2026:
            bundle = joblib.load(ROOT / "validation.joblib")
        else:
            bundle = train_fold(rows, stack, year, cutoff)
        assert bundle["last_result"] < cutoff
        field = with_rank(valid, ranking(valid, bundle["rankers"]["front"]))
        print("year", year, "fit through", bundle["last_result"], flush=True)
        if year >= 2022:
            past = earlier(stack, year, cutoff)
            assert len(past) == bundle["meta_entries"]
            counts.append(past.groupby("series").size().rename(year))
            out = valid[KEYS].copy()
            for name, beta in bundle["rankers"].items():
                for temp in (1., .9):
                    out[f"{name}_{temp}"] = ranking(valid, beta, temp)[:, 1]
            models = bundle["points"]
            heads = point_forecasts(models, field)
            for name, column in heads.items():
                out[name] = column
            for i in range(3):
                single = point_forecasts({k: [v[i]] for k,v in models.items()}, field)
                out[f"seed_{i}"] = low_points(.5*single["direct"] + .25*single["residual"] +
                                             .25*single["smooth"], 6)
            out["blend"] = .5*out.direct + .25*out.residual + .25*out.smooth
            out["final"] = low_points(out.blend, 6)
            out["strength"] = field.strength
            out["starts_now"] = field.starts_now
            out["raw_pts"] = field.raw_pts
            out["raw_team"] = field.raw_team
            out["size"] = field["size"]
            results.append(out)
        stack = pd.concat([stack, field], ignore_index=True)
    res = pd.concat(results, ignore_index=True)
    saved = pd.concat([read(ROOT / (p+".csv")) for p in ("development", "replay")])
    merged = res.merge(saved[ENTRY_KEY+["probability","predicted_points"]], on=ENTRY_KEY,
                       how="outer", validate="one_to_one")
    diff = {}
    for x, y in [("podium_0.9","probability"), ("final","predicted_points")]:
        assert merged[[x,y]].notna().all().all()
        diff[y] = float((merged[x]-merged[y]).abs().max())
        assert diff[y] < 1e-8, diff
    print("max differences", diff)
    res.to_csv(OUT/"variants.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT/"train_counts.csv")
    stack[[*KEYS,"event_date","cutoff_date",*INPUTS]].to_pickle(OUT/"_stack.pkl")
    (OUT/"check.json").write_text(json.dumps(dict(max_error=diff, entries=len(res),
        races=res.groupby(RACE_KEY).ngroups, data=manifest["sha256"]), indent=2), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
