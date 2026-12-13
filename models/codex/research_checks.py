"""Additional diagnostics: alternate column sampling, year stability and input integrity."""
import hashlib
import json
import platform

import lightgbm
import numpy as np
import pandas as pd
import scipy

from research_data import OUT, CONDITIONS, DATA
from research_stats import load_tables, inference, means, METRICS
from review_metrics import ENTRY_KEY, RACE_KEY


def controls():
    sub=OUT/"no_sampling"
    games,_ = load_tables(sub)
    inference(games,sub)
    keys = ["period","condition","series","metric"]
    def effects(path,column):
        return pd.read_csv(path/"effects.csv")[keys+["change"]].rename(columns={"change":column})
    results = effects(OUT,"main").merge(effects(sub,"no_sampling"),on=keys,validate="one_to_one")
    previous = OUT/"entry_id_check"
    if (previous/"effects.csv").exists():
        results = results.merge(effects(previous,"original_team_id"),on=keys,validate="one_to_one")
    results.to_csv(OUT/"robustness.csv",index=False)
    current = pd.read_csv(OUT/"race_metrics.csv").sort_values(["condition",*RACE_KEY])
    deterministic = games.sort_values(["condition",*RACE_KEY])
    np.testing.assert_allclose(current.brier,deterministic.brier,atol=1e-11,rtol=0)
    return current


def check_outputs(games):
    manifest = json.loads((OUT/"inputs.json").read_text())
    for name,sha in manifest.items():
        path = (DATA if name=="races.csv" else OUT)/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    grouped = games[games.condition=="full"]
    assert grouped.groupby(RACE_KEY).ngroups==442 and grouped.n.sum()==11507
    control = games[games.condition=="people"]
    np.testing.assert_allclose(control.hit,3/control.n,atol=1e-11)
    np.testing.assert_allclose(control.brier,3/control.n*(1-3/control.n),atol=1e-11)
    coverage = pd.read_csv(OUT/"nascar_organizations.csv")
    assert not coverage.duplicated(["season","round","driver_id"]).any()
    assert coverage.organization.notna().all() and len(coverage)==10930
    raw = pd.read_csv(DATA/"races.csv",low_memory=False,dtype={"driver_id":str})
    audit = {}
    for c in CONDITIONS:
        d = pd.read_csv(OUT/c/"predictions.csv",dtype={"driver_id":str})
        expected = raw[raw.season>=2022].set_index(ENTRY_KEY).points.sort_index()
        pd.testing.assert_series_equal(d.set_index(ENTRY_KEY).points.sort_index(),expected)
        assert np.isfinite(d.predicted_points).all()
        df = pd.read_csv(OUT/c/"trajectories.csv")
        group = df.groupby(["series","season","driver_id"])
        assert np.isfinite(df[["predicted_total","predicted_earned_rank"]]).all().all()
        np.testing.assert_allclose(group.predicted_total.diff().fillna(0),
            df.predicted_points.where(group.cumcount()>0,0),atol=1e-8)
        audit[c] = dict(rows=len(d),season_path_rows=len(df),max_mass_error=float(
            abs(d.groupby(RACE_KEY).probability.sum()-3).max()))
    checks=dict(scored_meetings=grouped.groupby(["series","season","meeting"]).ngroups,checks=audit,
                versions=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
                              lightgbm=lightgbm.__version__,scipy=scipy.__version__))
    (OUT/"verification.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")


def diagnostics(games):
    by_year = []
    for year in range(2022,2027):
        for subset,category in ((games[games.season!=year],"except"),(games[games.season==year],"only")):
            table=means(subset,METRICS,["series"])
            for m in ("points_mae","brier"):
                table["pct_"+m]=100*table["d_"+m]/table[m+"_full"]
            by_year.append(table.assign(year=year,scope=category))
    pd.concat(by_year).to_csv(OUT/"year_checks.csv",index=False)
    context = pd.read_csv(OUT/"context.csv")
    joined=games.merge(context,on=RACE_KEY,validate="many_to_one")
    # Course subgroups are descriptive and were not used to tune the models.
    groups=means(joined,METRICS,["series","course_type","surface"])
    count=context[context.season>=2022].groupby(["series","course_type","surface"]).size()
    groups.merge(count.rename("races").reset_index()).to_csv(OUT/"course_checks.csv",index=False)
    episodes=pd.read_csv(OUT/"season_metrics.csv")
    episodes[episodes.condition=="full"].groupby("series")[
        ["baseline_final_points_mae","final_points_mae","late","known"]].mean().to_csv(
            OUT/"season_baseline.csv")


if __name__=="__main__":
    table=controls()
    check_outputs(table)
    diagnostics(table)
    print("Verification complete")
