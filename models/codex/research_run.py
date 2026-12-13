"""Full retraining of common-v2 study conditions with fixed time splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from common_model import fit_rank, ranking, with_rank, fit_points
from common_v2 import fit_zero, fit_correction, point_inputs, adjusted, mix_podium, CAL_INPUTS
from podium import reconcile_podium
from race_model import score_season, read_results, midpoint
from research_data import OUT, CONDITIONS, DATA, prepare
from review_metrics import RACE_KEY
from train_common import earlier, KEYS


def load(name, root=OUT):
    return pd.read_csv(root/(name+".csv.gz"),dtype={"driver_id":str},parse_dates=["cutoff_date","event_date"],
                       float_precision="round_trip")


def ranks(rows, beta, cols, temp=1.):
    if not cols:
        size = rows["size"].to_numpy()
        return np.column_stack([size*0, 3/size, (size+1)/2])
    return ranking(rows,beta,temp,columns=cols)


def podium_prob(rows, coeff, rank_cols, driver):
    p = ranks(rows,coeff,rank_cols,.9)[:,1]
    short = (reconcile_podium(rows,rows.recent_podium.to_numpy()) if driver
             else 3/rows["size"].to_numpy())
    return mix_podium(p,short,.2)


def season_forecasts(data, year, train, plan, inputs, driver):
    # Use a conditional mean for sums. The single-race output is MAE-oriented.
    mean = LGBMRegressor(n_estimators=140,num_leaves=7,learning_rate=.045,min_child_samples=45,
                         reg_lambda=2.,random_state=17,n_jobs=1,verbosity=-1).fit(train[inputs],train.points)
    expected = np.maximum(0,mean.predict(plan[inputs]))
    if driver:
        exposure = plan.attendance
    else:
        exposure = plan.groupby(RACE_KEY).attendance.transform("mean")
    plan = plan.assign(predicted_points=exposure*expected)
    metrics, trajectories = [],[]
    for s,rows in plan.groupby("series"):
        season = data[(data.series==s)&(data.season==year)]
        origin = midpoint(season)
        past, future = season[season.event_date<origin],season[season.cutoff_date>=origin]
        assert rows.cutoff_date.eq(origin).all() and past.event_date.max()<origin
        scores, path = score_season(past,future,rows)
        metrics.append(dict(series=s,season=year,origin=origin,known=past.driver_id.nunique(),
                            late=len(set(future.driver_id)-set(past.driver_id)),**scores))
        trajectories.append(path.assign(series=s,season=year))
    return metrics, trajectories


def train(case, all_columns=False, *, study=None, future=None):
    import research_data
    config = study or research_data
    root = config.OUT
    out = (root/"no_sampling" if all_columns else root)/case
    out.mkdir(exist_ok=True,parents=True)
    data = read_results(DATA/"races.csv")
    fields = config.mask(load("fields",root),case)
    if future is None:
        plans = config.mask(load("plans",root),case)
    cols,inputs = config.schema(case)
    driver = "driver" not in config.CONDITIONS[case]
    stack = calibration = pd.DataFrame()
    results, seasons, paths, audit = [], [], [], []
    if future is not None:
        if not future.season.eq(2027).all() or future.cutoff_date.nunique()!=1:
            raise ValueError("Expected a single 2027 forecast origin")
        if fields.event_date.max()>=future.cutoff_date.min():
            raise ValueError("Archive contains results after this origin")
        fields = pd.concat([fields,config.mask(future,case)],ignore_index=True)
    for year in range(2020,2027 if future is None else 2028):
        valid = fields[fields.season.eq(year)]
        date = valid.cutoff_date.min().normalize()
        past = earlier(fields,year,date)
        front = fit_rank(past,2.,columns=cols) if cols else None
        field = with_rank(valid,ranks(valid,front,cols))
        if year>=2021:
            train_rows = earlier(stack,year,date)
            models = fit_points(train_rows,inputs=inputs,column_fraction=1. if all_columns else .7)
            zero = fit_zero(train_rows,inputs=inputs)
            x = point_inputs(models,zero,field,inputs=inputs)
            if year>=2022 and (future is None or year==2027):
                hist = earlier(calibration,year,date)
                assert max(t.event_date.max() for t in (past,train_rows,hist))<date
                correction = fit_correction(hist)
                points = adjusted(x.base_points,correction.predict(x[CAL_INPUTS]),.25)
                beta = fit_rank(past,8.,columns=cols) if cols else None
                p = podium_prob(field,beta,cols,driver)
                pred = field[KEYS].assign(probability=p,predicted_points=points)
                np.testing.assert_allclose(pred.groupby(RACE_KEY).probability.sum(),3.,rtol=0,atol=1e-9)
                if case=="people":
                    assert pred.groupby(RACE_KEY).predicted_points.nunique().max()==1
                if future is not None:
                    return pred.drop(columns=["points","finish","podium"]).assign(condition=case)
                results.append(pred)
                planned = plans[plans.season.eq(year)]
                planned = with_rank(planned,ranks(planned,front,cols))
                summary, path = season_forecasts(data,year,train_rows,planned,inputs,driver)
                paths.extend(path)
                seasons.extend(summary)
                audit.append(dict(condition=case,season=year,cutoff=date,rank_last=past.event_date.max(),
                                  points_last=train_rows.event_date.max(),calibration_last=hist.event_date.max(),
                                  rank_cols=len(cols),point_cols=len(inputs)))
                print(case,year,"done",flush=True)
            calibration = pd.concat([calibration,pd.concat([field[KEYS+["event_date"]],x],axis=1)],
                                    ignore_index=True)
        stack = pd.concat([stack,field],ignore_index=True)
    pd.concat(results).to_csv(out/"predictions.csv",index=False)
    pd.concat(paths).to_csv(out/"trajectories.csv",index=False)
    pd.DataFrame(seasons).to_csv(out/"seasons.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"audit.csv",index=False)
    return case


def worker(case, all_columns=False):
    with threadpool_limits(limits=1):
        return train(case,all_columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached",action="store_true")
    parser.add_argument("--all-columns",action="store_true",help="Sensitivity check without random column sampling.")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--cases",nargs="+",choices=list(CONDITIONS),default=list(CONDITIONS))
    args = parser.parse_args()
    if not args.cached:
        prepare()
    run = partial(worker,all_columns=args.all_columns)
    if args.workers==1:
        for case in args.cases:
            run(case)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            print(list(pool.map(run,args.cases)))


if __name__=="__main__":
    main()
