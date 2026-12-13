"""Check podium score margins and a prespecified regularization sensitivity."""
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from common_model import ROOT, RANK, objective, risk_sets, ranking
from common_form import build_features
from project_paths import DATA
from race_model import read_results
from published_inputs import load_publications, event_revisions
from review_metrics import ENTRY_KEY, RACE_KEY
from train_common import earlier
from diagnose_common import OUT, read

SURFACE = ["surface_pts", "rel_surface_pts"]


def regularized(train):
    ordered, sets = risk_sets(train, 8.)
    x = ordered[list(RANK)].to_numpy(float)
    # Twice the divisor on these two standardized inputs gives 4x L2 cost
    # for an identical coefficient in the original units. Both stay in the fit.
    scale = x.std(axis=0).clip(min=.05) * [2 if c in SURFACE else 1 for c in RANK]
    opt = minimize(objective, np.zeros(len(RANK)), args=(x/scale,sets,8.), jac=True,
                   method="L-BFGS-B", options={"maxiter":250,"ftol":1e-10})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x / scale


def inspect(field):
    beta = joblib.load(ROOT/"validation.joblib")["rankers"]["podium"]
    field = field.copy()
    field["score"] = field[list(RANK)] @ beta
    field["order"] = field.groupby(RACE_KEY).score.rank(ascending=False,method="first")
    field["pred"] = ranking(field,beta,.9)[:,1]
    field["picked"] = field.order<=3
    field.groupby(["series","driver_id"]).agg(starts=("score","size"),podiums=("podium","sum"),
        expected=("pred","sum"),picks=("picked","sum")).to_csv(OUT/"drivers.csv")
    missed = read(OUT/"changes.csv").query("season==2026 and lost")
    left = missed[ENTRY_KEY].merge(field,validate="one_to_one")
    right = left[RACE_KEY].merge(field[field.order==3],on=RACE_KEY,validate="many_to_one")
    gap = (left[list(RANK)]-right[list(RANK)])*beta
    np.testing.assert_allclose(gap.sum(axis=1),left.score-right.score,atol=1e-10)
    result = left[ENTRY_KEY].assign(third=right.driver_id,score_gap=gap.sum(axis=1),
                                    surface_sum=gap[SURFACE].sum(axis=1),estimated_order=left.order)
    pd.concat([result,gap],axis=1).to_csv(OUT/"margin.csv",index=False)


def main():
    data = event_revisions(read_results(DATA/"races.csv"),load_publications())
    fields = build_features(data,data)
    inspect(fields[fields.season==2026])
    parts = []
    for year in range(2022,2027):
        valid = fields[fields.season==year]
        train = earlier(fields,year,valid.cutoff_date.min().normalize())
        p = ranking(valid,regularized(train),.9)[:,1]
        parts.append(valid[ENTRY_KEY].assign(shrink=p))
    out = pd.concat(parts).merge(read(OUT/"variants.csv"),on=ENTRY_KEY,validate="one_to_one")
    out[ENTRY_KEY+["shrink"]].to_csv(OUT/"rank_pilot.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
