"""Paired series comparisons, resampling whole meetings inside series-years."""
from itertools import combinations
import numpy as np
import pandas as pd

from research_data import OUT, CONDITIONS
from race_model import SERIES
from review_metrics import RACE_KEY, ENTRY_KEY

PRIMARY = ("venue","people","vehicle","rules")
METRICS = ["points_mae","brier","log_loss","hit"]
SEASON = ["round_points_mae","trajectory_points_mae","final_points_mae",
          "trajectory_rank_mae","final_rank_mae"]
N = 9999


def event_metrics(frame):
    x = frame.copy()
    if x.duplicated(ENTRY_KEY).any() or not x.probability.between(0,1).all():
        raise ValueError("Invalid driver keys or probabilities")
    np.testing.assert_allclose(x.groupby(RACE_KEY).probability.sum(),3.,atol=1e-9,rtol=0)
    # Fractional credit if the podium cut splits a tie. Never order on driver IDs.
    x["p_key"] = x.probability.round(12)
    x["score_key"] = x.predicted_points.round(10)
    x = x.sort_values([*RACE_KEY,"p_key","score_key"],ascending=[True]*3+[False]*2)
    ties = x.groupby([*RACE_KEY,"p_key","score_key"])
    ahead = x.groupby(RACE_KEY).cumcount()-ties.cumcount()
    x["pick"] = ((3-ahead)/ties.driver_id.transform("size")).clip(0,1)
    np.testing.assert_allclose(x.groupby(RACE_KEY).pick.sum(),3.,atol=1e-10)
    p = x.probability.clip(1e-12,1-1e-12)
    x["hit"] = x.pick*x.podium/3
    x["brier"] = (x.probability-x.podium.astype(float))**2
    x["log_loss"] = -np.log(np.where(x.podium,p,1-p))
    x["points_mae"] = abs(x.points-x.predicted_points)
    return x.groupby([*RACE_KEY,"meeting"]).agg(
        points_mae=("points_mae","mean"),brier=("brier","mean"),log_loss=("log_loss","mean"),
        hit=("hit","sum"),n=("driver_id","size")).reset_index()


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    result = np.empty(len(p))
    result[idx] = np.minimum(1.,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return result


def load_tables(root=OUT, conditions=CONDITIONS):
    truth, season_truth, games, end, audit = None,None,[],[],[]
    for case in conditions:
        folder = root/case
        df = pd.read_csv(folder/"predictions.csv",dtype={"driver_id":str})
        path = pd.read_csv(folder/"trajectories.csv",dtype={"driver_id":str})
        ref = df.set_index(ENTRY_KEY)[["meeting","points","podium"]].sort_index()
        sref = path.set_index(ENTRY_KEY)[["earned_points","earned_total","earned_rank"]].sort_index()
        if truth is None:
            truth,season_truth = ref,sref
        pd.testing.assert_frame_equal(ref,truth)
        pd.testing.assert_frame_equal(sref,season_truth)
        assert not sref.index.has_duplicates
        ev = event_metrics(df)
        assert len(ev)==442 and len(ref)==11507
        games.append(ev.assign(condition=case))
        summary = pd.read_csv(folder/"seasons.csv")
        assert len(summary)==20 and not summary.duplicated(["series","season"]).any()
        end.append(summary.assign(condition=case))
        times = pd.read_csv(folder/"audit.csv")
        for col in ["rank_last","points_last","calibration_last"]:
            assert (pd.to_datetime(times[col]) < pd.to_datetime(times.cutoff)).all()
        audit.append(times)
    games,end = pd.concat(games),pd.concat(end)
    games.to_csv(root/"race_metrics.csv",index=False)
    end.to_csv(root/"season_metrics.csv",index=False)
    pd.concat(audit).to_csv(root/"cutoffs.csv",index=False)
    return games,end


def means(table,metrics,keys):
    by = [*keys,"condition"]
    scores = table.groupby(by)[metrics].mean().reset_index()
    base = scores[scores.condition=="full"].drop(columns="condition")
    res = scores.merge(base,on=keys,suffixes=("","_full"),validate="many_to_one")
    for metric in metrics:
        res["d_"+metric] = res[metric]-res[metric+"_full"]
    return res


def bootstrap(group,rng):
    # One shared set of weights per resample for all conditions and all metrics.
    wide = group.pivot(index=["season","meeting","round"],columns="condition",values=METRICS)
    assert wide.notna().all().all()
    numerator, denominator = 0.,0.
    for _,year in wide.groupby(level=0):
        meetings = year.groupby(level="meeting")
        n = meetings.ngroups
        w = rng.multinomial(n,np.full(n,1/n),size=N)
        numerator = numerator + w @ meetings.sum().to_numpy()
        denominator = denominator + w @ meetings.size().to_numpy()
    return wide.mean(),pd.DataFrame(numerator/denominator[:,None],columns=wide.columns)


def inference(games,root=OUT, conditions=CONDITIONS, primary=PRIMARY):
    rng = np.random.default_rng(20261212)
    stats,tests,pairs = [],[],[]
    for period,df in (("all",games),("development",games[games.season<2026]),("replay",games[games.season==2026])):
        refs = {s:bootstrap(df[df.series==s],rng) for s in SERIES}
        for case in list(conditions)[1:]:
            for metric in METRICS:
                est,draw = [],[]
                for s in SERIES:
                    mean,boot = refs[s]
                    b,x = mean[metric,"full"],mean[metric,case]
                    delta = boot[metric,case]-boot[metric,"full"]
                    coef = (100/b if metric!="hit" else 100)
                    change = (x-b)*coef
                    simulated = 100*delta/boot[metric,"full"] if metric!="hit" else 100*delta
                    lo,hi = np.quantile(simulated,[.025,.975])
                    dlow,dhigh = np.quantile(delta,[.025,.975])
                    stats.append(dict(period=period,condition=case,metric=metric,series=s,full=b,
                        omitted=x,delta=x-b,delta_lo=dlow,delta_hi=dhigh,change=change,low=lo,high=hi))
                    est.append(change)
                    draw.append(simulated.to_numpy())
                if period!="all" or metric not in ["brier","points_mae"]:
                    continue
                # Null of equal percent effects. Center the paired bootstrap under the null.
                est = np.array(est)
                draw = np.column_stack(draw)
                gap = np.ptp(est)
                errors = draw-est
                p = (1+np.count_nonzero(np.ptp(errors,axis=1)>=gap))/(N+1)
                tests.append(dict(condition=case,metric=metric,spread=gap,p=p,primary=case in primary))
                for i,j in combinations(range(4),2):
                    contrast = est[i]-est[j]
                    sample = draw[:,i]-draw[:,j]
                    lo,hi = np.quantile(sample,[.025,.975])
                    prob = (1+np.count_nonzero(abs(sample-contrast)>=abs(contrast)))/(N+1)
                    pairs.append(dict(condition=case,metric=metric,a=SERIES[i],b=SERIES[j],
                                      difference_pp=contrast,lo=lo,hi=hi,p=prob,primary=case in primary))
    pd.DataFrame(stats).to_csv(root/"effects.csv",index=False)
    for name,rows in (("heterogeneity",tests),("pairwise",pairs)):
        tab = pd.DataFrame(rows)
        tab["holm"] = tab.groupby("primary").p.transform(holm)
        tab.to_csv(root/(name+".csv"),index=False)
        if name=="heterogeneity":
            print(tab.round(5).to_string(index=False))


def main():
    games,end = load_tables()
    means(games,METRICS,["series","season"]).to_csv(OUT/"annual.csv",index=False)
    means(end,SEASON,["series"]).to_csv(OUT/"season_effects.csv",index=False)
    inference(games)
    print("Checked identical fields and outcomes across",len(CONDITIONS),"conditions")


if __name__=="__main__":
    main()
