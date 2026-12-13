"""Fit common_v2, select on pre-cutoff years, freeze, then replay and refit."""
from itertools import product
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common_form import build_features
from common_model import fit_rank, fit_points, ranking, with_rank, ROOT as V1
from common_v2 import (ROOT, METHOD, HALVES, CAL_INPUTS, adjusted, mix_podium, fit_zero,
                       point_inputs, fit_correction, rank_field, predict_v2)
from podium import reconcile_podium
from project_paths import DATA
from published_inputs import load_publications, event_revisions
from race_model import read_results, SCHEDULE_COLUMNS, ENTRY_COLUMNS
from review_metrics import RACE_KEY, ENTRY_KEY
from train_common import earlier, KEYS

TEMPS = (.85, .9, .95, 1., 1.05)
WEIGHTS = (0., .1, .2)
CORRECTIONS = (0., .25, .50)
RANKS = {f"h{h}_t{t}_r{w}": (h,t,w) for h,t,w in product(HALVES, TEMPS, WEIGHTS)}
BASE = "h0_t0.9_r0.0"


def write_json(name, item):
    (ROOT / name).write_text(json.dumps(item, indent=2, allow_nan=False)+"\n", encoding="utf8")


def candidates(valid, train, x, correction):
    cols = {}
    recent = reconcile_podium(valid, valid.recent_podium.to_numpy())
    for half in HALVES:
        beta = fit_rank(rank_field(train, half), 8.)
        for temp in TEMPS:
            p = ranking(rank_field(valid, half), beta, temp)[:,1]
            for w in WEIGHTS:
                cols[f"h{half}_t{temp}_r{w}"] = mix_podium(p, recent, w)
    change = correction.predict(x[CAL_INPUTS])
    for w in CORRECTIONS:
        cols[f"c{w}"] = adjusted(x.base_points, change, w)
    return pd.concat([valid[KEYS+["event_date"]], x, pd.DataFrame(cols, index=valid.index)], axis=1)


def score_grid(rows):
    # Race means within each discipline. Each discipline then counts once.
    groups = rows.groupby(RACE_KEY, sort=False)
    y = rows.podium.to_numpy(float)
    p = rows[list(RANKS)].to_numpy()
    losses = (p-y[:,None])**2
    ll = -np.log(np.clip(np.where(y[:,None], p, 1-p),1e-12,1))
    point_err = abs(rows[[f"c{w}" for w in CORRECTIONS]].to_numpy()-rows.points.to_numpy()[:,None])
    per_race = []
    for key, idx in groups.indices.items():
        hit = y[idx][np.argsort(-p[idx], axis=0, kind="stable")[:3]].mean(axis=0)
        per_race.append((key[0], np.concatenate((losses[idx].mean(axis=0),ll[idx].mean(axis=0),
                                                  hit,point_err[idx].mean(axis=0)))))
    values = pd.DataFrame([v for _,v in per_race]).groupby([s for s,_ in per_race]).mean().T
    n = len(RANKS)
    ranks = values.iloc[:n].copy()
    ranks.index = list(RANKS)
    ranks["brier"] = ranks.mean(axis=1)
    ranks["log_loss"] = values.iloc[n:2*n].mean(axis=1).to_numpy()
    ranks["hit"] = values.iloc[2*n:3*n].mean(axis=1).to_numpy()
    points = values.iloc[3*n:].copy()
    points.index = list(CORRECTIONS)
    points["relative"] = points.div(points.loc[0.]).mean(axis=1)
    return ranks, points


def choose(rows, cutoff):
    subset = rows[rows.event_date < cutoff].sort_values(
        RACE_KEY+["base_points","driver_id"], ascending=[True,True,True,False,True])
    ranks, points = score_grid(subset)
    # Do not buy a lower mean Brier with lower hit rate or higher log loss.
    ref = ranks.loc[BASE]
    eligible = ranks[(ranks.hit >= ref.hit - 1e-12) & (ranks.log_loss <= ref.log_loss + 1e-12)]
    winner = eligible.brier.idxmin()
    half, temp, recent = RANKS[winner]
    policy = dict(half_life=half,temperature=temp,recent_weight=recent,
                  correction_weight=float(points.relative.idxmin()), rank_key=winner,
                  selection_races=subset.groupby(RACE_KEY).ngroups, cutoff=cutoff.isoformat())
    return policy, ranks, points


def chosen(rows, policy):
    return rows[KEYS].assign(probability=rows[policy["rank_key"]],
                             predicted_points=rows[f"c{policy['correction_weight']}"])


def assemble(train, stack, past, year, policy):
    return dict(version=METHOD, policy=policy, trained_before=year,
                last_result=train.event_date.max(), front=fit_rank(train,2.),
                podium=fit_rank(rank_field(train,policy["half_life"]),8.),
                points=fit_points(stack), zero=fit_zero(stack), correction=fit_correction(past))


def develop(dev, cutoff):
    stack = calibration = pd.DataFrame()
    blocks, audits, nested, policies = [], [], [], {}
    for year in range(2020,2026):
        valid = dev[dev.season.eq(year)]
        date = valid.cutoff_date.min().normalize()
        train = earlier(dev, year, date)
        field = with_rank(valid, ranking(valid, fit_rank(train,2.)))
        n_points = n_corr = 0
        if year >= 2021:
            past = earlier(stack, year, date)
            n_points = len(past)
            x = point_inputs(fit_points(past),fit_zero(past),field)
            if year >= 2022:
                hist = earlier(calibration, year, date)
                n_corr = len(hist)
                block = candidates(valid,train,x,fit_correction(hist))
                if blocks:
                    choice, _, _ = choose(pd.concat(blocks), date)
                    nested.append(chosen(block,choice))
                    policies[str(year)] = choice
                blocks.append(block)
            calibration = pd.concat([calibration, pd.concat([valid[KEYS+["event_date"]],x],axis=1)],
                                    ignore_index=True)
        stack = pd.concat([stack,field],ignore_index=True)
        audits.append(dict(season=year,deadline=date,last_result=train.event_date.max(),
                           ranking_rows=len(train),points_rows=n_points,correction_rows=n_corr))
        print(year, len(train), n_points, n_corr, flush=True)
    oof = pd.concat(blocks,ignore_index=True)
    reference = pd.read_csv(V1/"development.csv",dtype={"driver_id":str})
    pair = oof.merge(reference[ENTRY_KEY+["probability","predicted_points"]],on=ENTRY_KEY,
                     how="outer",validate="one_to_one")
    np.testing.assert_allclose(pair[BASE], pair.probability,atol=1e-9,rtol=0)
    np.testing.assert_allclose(pair["c0.0"], pair.predicted_points,atol=1e-9,rtol=0)
    policy, ranks, points = choose(oof, cutoff)
    ranks.to_csv(ROOT/"rank_search.csv",index_label="candidate")
    points.to_csv(ROOT/"point_search.csv",index_label="correction_weight")
    pd.DataFrame(audits).to_csv(ROOT/"folds.csv",index=False)
    write_json("nested_policies.json",policies)
    pd.concat(nested).to_csv(ROOT/"nested.csv",index=False)
    chosen(oof,policy).to_csv(ROOT/"development.csv",index=False)
    oof[KEYS+CAL_INPUTS+["c0.0","c0.25","c0.5"]].to_csv(ROOT/"correction_oof.csv",index=False)
    write_json("policy.json",policy)
    print("Locked",policy,flush=True)
    return stack, calibration


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    data = read_results(DATA/"races.csv")
    publications = load_publications()
    dev = event_revisions(data[data.season<2026],publications)
    rows = build_features(dev,dev,half_lives=HALVES[1:])
    cutoff = data.loc[data.season.eq(2026),"cutoff_date"].min().normalize()
    stack, calibration = develop(rows,cutoff)
    policy = json.loads((ROOT/"policy.json").read_text(encoding="utf8"))
    inputs = [earlier(f,2026,cutoff) for f in (rows,stack,calibration)]
    validation = assemble(*inputs,2026,policy)
    joblib.dump(validation, ROOT/"validation.joblib",compress=3)
    valid = event_revisions(data[data.season.eq(2026)],publications)
    prediction = predict_v2(validation,valid[[*SCHEDULE_COLUMNS,*ENTRY_COLUMNS]],data)
    replay = valid[KEYS].merge(prediction[ENTRY_KEY+["probability","predicted_points"]],
                               on=ENTRY_KEY,how="left",validate="one_to_one")
    replay.to_csv(ROOT/"replay.csv",index=False)
    new_rows = build_features(valid,data,half_lives=HALVES[1:])
    field = with_rank(new_rows,ranking(new_rows,validation["front"]))
    x = point_inputs(validation["points"],validation["zero"],field)
    all_inputs = [pd.concat([old, new],ignore_index=True) for old,new in zip(
        (rows,stack,calibration),(new_rows,field,pd.concat([valid[KEYS+["event_date"]],x],axis=1)), strict=True)]
    release = assemble(*all_inputs,2027,policy)
    joblib.dump(release, ROOT/"release.joblib",compress=3)
    paths = [DATA/"races.csv",DATA/"published_inputs.json",ROOT/"policy.json",
             ROOT/"validation.joblib",ROOT/"release.joblib"]
    write_json("manifest.json", dict(sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        validation_last=str(validation["last_result"]),release_last=str(release["last_result"]),
        validation_rows=list(map(len,inputs)), release_rows=list(map(len,all_inputs))))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
