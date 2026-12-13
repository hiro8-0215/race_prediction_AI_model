"""Compare the versioned common models on the same races with paired meeting intervals."""
import numpy as np
import pandas as pd

from common_model import ROOT as V1
from common_v2 import ROOT
from evaluate_common import metrics, reference
from review_metrics import ENTRY_KEY, RACE_KEY

MEASURES = ["points_mae","brier","log_loss","top3_hit_rate"]


def load(folder, period):
    df = pd.read_csv(folder/(period+".csv"),dtype={"driver_id":str})
    if df.duplicated(ENTRY_KEY).any() or not np.isfinite(df.predicted_points).all():
        raise ValueError("Invalid or incomplete forecasts")
    if not df.probability.between(0,1).all():
        raise ValueError("Invalid podium probability")
    np.testing.assert_allclose(df.groupby(RACE_KEY).probability.sum(),3.,rtol=0,atol=1e-10)
    return df


def intervals(games,period,baseline):
    rng = np.random.default_rng(42)
    stats, draws, means = [], [], []
    def save(name, centre, sample, races, n_meetings):
        for i,metric in enumerate(MEASURES):
            a,b = centre[i],centre[i+len(MEASURES)]
            lo,hi = np.quantile(sample[:,i+len(MEASURES)]-sample[:,i],[.025,.975])
            stats.append(dict(period=period,baseline=baseline,series=name,metric=metric,
                              races=races,meetings=n_meetings,before=a,after=b,delta=b-a,lo=lo,hi=hi))
    cols = [m+s for s in ("_before","_after") for m in MEASURES]
    for series, part in games.groupby("series"):
        meetings = part.groupby(["season","meeting"])
        n = meetings.ngroups
        weights = rng.multinomial(n,np.full(n,1/n),size=5000)
        boot = (weights @ meetings[cols].sum().to_numpy())/(weights @ meetings.size().to_numpy())[:,None]
        centre = part[cols].mean().to_numpy()
        save(series,centre,boot,len(part),n)
        means.append(centre)
        draws.append(boot)
    if len(draws)!=4:
        raise ValueError("All four series required")
    save("macro",np.mean(means,axis=0),np.mean(draws,axis=0),len(games),sum(r["meetings"] for r in stats[::4]))
    return stats


def compare(before, after, period, label):
    truth = ["podium","points"]
    pd.testing.assert_frame_equal(before.set_index(ENTRY_KEY)[truth].sort_index(),
                                  after.set_index(ENTRY_KEY)[truth].sort_index(),check_dtype=False)
    if label=="legacy":
        before = before.merge(after[ENTRY_KEY+["meeting"]],on=ENTRY_KEY,validate="one_to_one")
    games = metrics(before,label=="legacy").merge(metrics(after,False),on=RACE_KEY+["meeting"],
                  how="outer",validate="one_to_one",suffixes=("_before","_after"))
    if games.isna().any().any():
        raise ValueError("Unpaired races")
    if label=="common_v1":
        games.to_csv(ROOT/(period+"_races.csv"),index=False)
        paired = before[ENTRY_KEY+["points","predicted_points"]].merge(
            after[ENTRY_KEY+["predicted_points"]],on=ENTRY_KEY,validate="one_to_one",suffixes=("_v1","_v2"))
        paired["mae_v1"] = (paired.predicted_points_v1-paired.points).abs()
        paired["mae_v2"] = (paired.predicted_points_v2-paired.points).abs()
        paired["shift"] = paired.predicted_points_v2-paired.predicted_points_v1
        paired["abs_shift"] = paired["shift"].abs()
        paired["delta"] = paired.mae_v2-paired.mae_v1
        paired["v1_at_least_6"] = paired.predicted_points_v1.ge(6)
        paired.groupby(["series","v1_at_least_6"]).agg(
            entries=("points","size"),mae_v1=("mae_v1","mean"),mae_v2=("mae_v2","mean"),
            delta=("delta","mean"),avg_change=("shift","mean"),avg_abs_change=("abs_shift","mean")
        ).to_csv(ROOT/(period+"_point_bands.csv"))
    return intervals(games,period,label)


def main():
    stats = []
    for period in ("development","nested","replay"):
        new = load(ROOT,period)
        old = load(V1,"development" if period=="nested" else period)
        stats.extend(compare(old[old.season>=new.season.min()],new,period,"common_v1"))
        if period=="nested":
            stats.extend(compare(load(V1,period),new,period,"v1_nested"))
        else:
            legacy = reference(period=="replay")
            stats.extend(compare(legacy[legacy.season>=new.season.min()],new,period,"legacy"))
    result = pd.DataFrame(stats)
    result.to_csv(ROOT/"comparison.csv",index=False)
    print(result[(result.series=="macro") | ((result.period=="replay") & (result.baseline=="common_v1"))]
          .round(6).to_string(index=False))


if __name__ == "__main__":
    main()
