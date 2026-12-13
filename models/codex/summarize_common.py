"""Paired diagnoses on identical entrants. Compare score paths and podium decisions."""
import numpy as np
import pandas as pd

from diagnose_common import OUT, read
from common_model import ROOT
from evaluate_common import reference
from podium import reconcile_podium
from race_calibration import low_points
from review_metrics import ENTRY_KEY, RACE_KEY


def prepare():
    df = read(OUT / "variants.csv")
    prior = pd.concat([reference(False), reference(True)], ignore_index=True)
    prior = prior[prior.season >= 2022].rename(columns={"predicted_points":"old", "probability":"prior"})
    truth = ["points", "podium"]
    pd.testing.assert_frame_equal(df.set_index(ENTRY_KEY)[truth].sort_index(),
                                  prior.set_index(ENTRY_KEY)[truth].sort_index(), check_dtype=False)
    df = df.merge(prior[ENTRY_KEY+["old","prior","tiebreak"]], on=ENTRY_KEY, validate="one_to_one")
    df = df.merge(read(OUT/"pilot.csv"), on=ENTRY_KEY, how="left", validate="one_to_one")
    df = df.merge(read(OUT/"rank_pilot.csv"), on=ENTRY_KEY, how="left", validate="one_to_one")
    assert df.shrink.between(0,1).all()
    stack = pd.read_pickle(OUT/"_stack.pkl")
    df = df.merge(stack[ENTRY_KEY+["recent_podium"]],on=ENTRY_KEY,how="left",validate="one_to_one")
    short = reconcile_podium(df, df.recent_podium.to_numpy())
    df["recent20"] = .8*df["podium_0.9"] + .2*short
    np.testing.assert_allclose(df.groupby(RACE_KEY).recent20.sum(),3.,atol=1e-9,rtol=0)
    np.testing.assert_allclose(df.groupby(RACE_KEY).shrink.sum(), 3., atol=1e-9,rtol=0)
    assert df[["balanced","median_pts","gate"]].notna().all().all()
    df["period"] = np.where(df.season < 2026, "dev", "replay")
    df["w"] = 1/df["size"]
    df["outcome"] = np.select([df.podium,df.points<=0],["podium","no_points"],default="middle")
    df["band"] = pd.cut(df.blend, [-1,2,4,6,10,15,1000], right=False).astype(str)
    return df


def scores(df):
    errors = {}
    for name in ["old","blend","final","seed_0","seed_1","seed_2","balanced","gate","median_pts"]:
        errors[name] = (df[name]-df.points).abs()
    errors["avg_single"] = sum(errors[f"seed_{i}"] for i in range(3))/3
    for name in ["direct","residual","smooth"]:
        errors[name+"_6"] = abs(low_points(df[name],6)-df.points)
    errors["blend_4"] = abs(low_points(df.blend,4)-df.points)
    errors["no_res"] = abs(low_points(.75*df.direct+.25*df.smooth,6)-df.points)
    errors["no_fair"] = abs(low_points(.75*df.direct+.25*df.residual,6)-df.points)
    # Average both insertion orders for the two 25%-share replacements.
    errors["res_effect"] = .5*(errors["no_fair"]-errors["direct_6"]+errors["final"]-errors["no_res"])
    errors["fair_effect"] = .5*(errors["no_res"]-errors["direct_6"]+errors["final"]-errors["no_fair"])
    np.testing.assert_allclose(errors["direct_6"]+errors["res_effect"]+errors["fair_effect"],errors["final"],atol=1e-10)
    errors["net"] = errors["final"] - errors["old"]
    errors["post"] = errors["final"] - errors["blend"]
    errors["before_post"] = errors["blend"] - errors["old"]
    for ranker in ["prior","full_1.0","front_1.0","podium_1.0","podium_0.9","shrink","recent20"]:
        p = df[ranker].clip(1e-12,1-1e-12)
        errors["b_"+ranker] = (p-df.podium.astype(float))**2
        errors["log_"+ranker] = np.where(df.podium,-np.log(p),-np.log1p(-p))
        tie = "tiebreak" if ranker=="prior" else "final"
        order = df.sort_values(RACE_KEY+[ranker,tie,"driver_id"],ascending=[True]*3+[False,False,True])
        picks = (order.groupby(RACE_KEY).cumcount()<3).reindex(df.index)
        errors["hit_"+ranker] = (picks & df.podium) * df["size"]/3
        df["pick_"+ranker] = picks
    assert df["pick_podium_0.9"].equals(df["pick_podium_1.0"])
    df["lost"] = df.pick_prior & ~df["pick_podium_0.9"] & df.podium
    df["gained"] = ~df.pick_prior & df["pick_podium_0.9"] & df.podium
    df["swaps"] = df.pick_prior & ~df["pick_podium_0.9"]
    keys = ["period", *RACE_KEY, "meeting"]
    table = pd.concat([df[keys], pd.DataFrame(errors)],axis=1).groupby(keys).mean()
    for name in ("points_mae","brier","top3_hit_rate"):
        for period, tag in [("dev","development"), ("replay","replay")]:
            old,new = {"points_mae":("old","final"),"brier":("b_prior","b_podium_0.9"),
                       "top3_hit_rate":("hit_prior","hit_podium_0.9")}[name]
            saved = read(ROOT / (tag+"_races.csv")).set_index(RACE_KEY).sort_index()
            actual = table.loc[period].droplevel("meeting").sort_index()
            pd.testing.assert_index_equal(saved.index,actual.index)
            np.testing.assert_allclose(saved[[name+"_old",name+"_new"]], actual[[old,new]], atol=1e-9,rtol=0)
    table.to_csv(OUT/"race_errors.csv")
    table.groupby(level=["period","series"]).mean().to_csv(OUT/"series.csv")
    table.groupby(level=["season","series"]).mean().to_csv(OUT/"annual.csv")
    df.groupby(["period","series"])[["swaps","lost","gained"]].sum().to_csv(OUT/"swaps.csv")
    df[ENTRY_KEY+["podium_0.9","recent20","pick_podium_0.9","pick_recent20","podium"]].to_csv(
        OUT/"recent20.csv",index=False)
    df.loc[df.lost|df.gained, ENTRY_KEY+["prior","podium_0.9","lost","gained"]].to_csv(OUT/"changes.csv", index=False)
    selected = ["net","post","before_post","res_effect","fair_effect"]
    for key in selected:
        df[key] = errors[key]*df.w/df.groupby(["period","series"]).w.transform("sum")
    df["bias"] = df.final - df.points
    df["old_bias"] = df.old - df.points
    df["zero"] = df.points<=0
    df["p_zero"] = 1-df.p_score
    df["gate_changed"] = df.final.ne(df.gate)
    df["above6"] = df.blend.ge(6)
    df.groupby(["period","series","above6"]).agg(entries=("points","size"),
        actual_zero=("zero","sum"),zero_rate=("zero","mean"),estimated_zero=("p_zero","mean"),
        gate_changed=("gate_changed","sum"),pred_mean=("final","mean"),actual_median=("points","median"),
        delta=("net","sum")).to_csv(OUT/"risk.csv")
    df.groupby(["period","series","band"]).agg(entries=("points","size"),
        actual_zero=("zero","sum"),zero_rate=("zero","mean"),estimated_zero=("p_zero","mean"),
        gate_changed=("gate_changed","sum"),pred_mean=("final","mean"),actual_median=("points","median"),
        delta=("net","sum")).to_csv(OUT/"forecast_bands.csv")
    df.groupby(["period","series","outcome","band"]).agg(
        n=("points","size"),actual=("points","mean"),predicted=("final","mean"),old_bias=("old_bias","mean"),
        bias=("bias","mean"), **{k:(k,"sum") for k in selected}).to_csv(OUT/"bands.csv")
    return table.reset_index()


def intervals(table):
    comparisons = [("old","final"),("blend","final"),("blend_4","final"),("avg_single","final"),
                   ("direct_6","final"),("zero","res_effect"),("zero","fair_effect"),
                   ("final","balanced"),("final","gate"),("final","median_pts")]
    for metric in ["b_","hit_","log_"]:
        comparisons.append((metric+"podium_0.9",metric+"recent20"))
        comparisons.append((metric+"podium_0.9",metric+"shrink"))
        comparisons.extend((metric+a,metric+b) for a,b in
                            [("prior","full_1.0"),("full_1.0","podium_1.0"),("front_1.0","podium_1.0"),
                             ("podium_1.0","podium_0.9"),("prior","podium_0.9")])
    table["zero"] = 0
    result = []
    for period, data in table.groupby("period"):
        rng = np.random.default_rng(42)
        blocks, means = [], []
        cols = list(dict.fromkeys(c for pair in comparisons for c in pair))
        def save(series, avg, draws):
            for a,b in comparisons:
                lo, hi = np.quantile(draws[b]-draws[a],[.025,.975])
                result.append(dict(period=period,series=series,baseline=a,variant=b,before=avg[a],
                                   after=avg[b],delta=avg[b]-avg[a],lo=lo,hi=hi))
        for series, group in data.groupby("series"):
            unit = group.groupby(["season","meeting"])
            sums = unit[cols].sum().to_numpy()
            size = unit.size().to_numpy()
            count = len(size)
            weights = rng.multinomial(count,np.ones(count)/count, size=5000)
            draws = pd.DataFrame((weights@sums)/(weights@size)[:,None],columns=cols)
            avg = group[cols].mean()
            save(series, avg, draws)
            means.append(avg)
            blocks.append(draws)
        save("macro",sum(means)/4,sum(blocks)/4)
    pd.DataFrame(result).to_csv(OUT/"contrasts.csv", index=False)


if __name__ == "__main__":
    intervals(scores(prepare()))
