"""Cross-checks on archived predictions. No fitting or hyperparameter selection."""
from itertools import combinations
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from factor_stats import analyze, OUT, BASE, SERIES, weights, N, METRICS, holm
from factor_design import CONDITIONS, schema, fd
from review_metrics import RACE_KEY,ENTRY_KEY
from importlib.metadata import version

KEY=['season','round','meeting']
rng=np.random.default_rng(80419)


def record(rows,s,m,c,v,b):
    lo,hi=np.quantile(b,[.025,.975])
    p=(1+(abs(b-v)>=abs(v)).sum())/(1+len(b))
    rows.append(dict(series=s,metric=m,contrast=c,value=v,low=lo,high=hi,p=p))


def save(rows,file):
    df=pd.DataFrame(rows)
    df['holm']=holm(df.p)
    df.to_csv(OUT/(file+'.csv'),index=False)


def diagnostic():
    t=pd.read_csv(OUT/'control'/'race_metrics.csv')
    out=[]
    for (s,g) in t.groupby('series'):
        for m in METRICS:
            a=g.pivot(index=KEY,columns='condition',values=m).sort_index()
            w=weights(a.index,rng,3)
            main=a.manufacturer-a.full
            cond=a.dt_without_make-a.driver_team
            for c,d in dict(make=main,conditional_make=cond,interaction=cond-main,
                            conditional_specs=a.dt_without_specs-a.driver_team,fleet=a.scale_bonus-a.full).items():
                record(out,s,m,c,d.mean(),w@d.values)
    save(out,'diagnostics')


def between(games):
    rows=[]
    for m in METRICS:
        stats={}
        for s in SERIES:
            a=games[games.series==s].pivot(index=KEY,columns='condition',values=m).sort_index()
            diff=a.driver_team-a.driver-a.team+a.full
            w=weights(a.index,rng,3)
            stats[s]=100*diff.mean()/a.full.mean(),100*(w@diff.values)/(w@a.full.values)
        for i,j in combinations(SERIES,2):
            record(rows,i+' - '+j,m,'driver_team',stats[i][0]-stats[j][0],stats[i][1]-stats[j][1])
    save(rows,'between')


def cases(games):
    rows=[]
    moves=pd.read_csv(OUT/'moves.csv',dtype={'driver':str})
    for s,g in moves.query("definition=='org' and window==3").groupby('series'):
        ids,drivers=pd.factorize(g.driver)
        n=len(drivers)
        w=rng.multinomial(n,np.full(n,1/n),size=N)[:,ids]
        for c in ('peer_change','change','mae_driver','mae_team','mae_driver_team'):
            d=g[c] if c.endswith('change') else g[c]-g.mae_full
            den=w@d.notna().values
            record(rows,s,'transfer',c,d.mean(),(w@d.fillna(0).values)[den>0]/den[den>0])
    save(rows,'transfer_intervals')
    rows=[]
    pairs=pd.read_csv(OUT/'supplier_pairs.csv').query("definition=='org'")
    for s,g in pairs.groupby('series'):
        x=g.groupby(RACE_KEY+['brand'])[['error_full','error_team','error_driver','error_vehicle']].mean().groupby(RACE_KEY).mean()
        ref=games[(games.series==s)&(games.condition=='full')]
        z=ref.merge(x,on=RACE_KEY,validate='one_to_one').set_index(KEY).sort_index()
        assert len(z)==len(ref)
        w=weights(z.index,rng,3)
        for c in ('team','driver','vehicle'):
            d=z['error_'+c]-z.error_full
            record(rows,s,'supplier',c,d.mean(),w@d.values)
    save(rows,'supplier_intervals')


def coverage(games):
    from research_run import load
    x=load('fields',OUT)
    known=x.groupby(RACE_KEY).route_known
    assert known.nunique().max()==1
    z=games.merge(known.first(),on=RACE_KEY,validate='many_to_one')
    rows=[]
    for s,g in z.groupby('series'):
        for m in METRICS:
            t=g.pivot(index=KEY+['route_known'],columns='condition',values=m).sort_index()
            w=weights(t.index,rng,3)
            k=t.index.get_level_values('route_known').to_numpy()
            for c in [0,1]:
                ix=k==c
                d=(t.joint-t.full).values
                denom=w[:,ix]@t.full.values[ix]
                value=100*d[ix].mean()/t.full.values[ix].mean()
                ok=denom>0
                b=100*(w[ok][:,ix]@d[ix])/denom[ok]
                record(rows,s,m,'mapped' if c else 'unmapped',value,b)
                rows[-1].update(races=int(ix.sum()),draws=len(b))
    save(rows,'coverage')


def trajectories():
    rows=[]
    for c in CONDITIONS:
        a=pd.read_csv(BASE/c/'trajectories.csv',dtype={'driver_id':str}).sort_values(ENTRY_KEY)
        assert len(a)==8547 and not a.duplicated(ENTRY_KEY).any()
        np.testing.assert_allclose(a.actual_rank_change-a.predicted_rank_change,
                                   a.predicted_earned_rank-a.earned_rank)
        groups=['series','season','driver_id']
        dr=a.groupby(groups).actual_rank_change.diff().fillna(a.actual_rank_change)
        dp=a.groupby(groups).predicted_rank_change.diff().fillna(a.predicted_rank_change)
        for actual,predicted in [('earned_total','earned_points'),('predicted_total','predicted_points')]:
            step=a.groupby(groups)[actual].diff()
            ok=step.notna()
            np.testing.assert_allclose(step[ok],a.loc[ok,predicted],atol=1.e-7)
        v=a.assign(step_mae=abs(dr-dp),still_mae=abs(dr),step_direction=np.sign(dr)==np.sign(dp),
                   still_direction=dr==0,change_mae=abs(a.actual_rank_change-a.predicted_rank_change),
                   initial_mae=abs(a.actual_rank_change))
        rows.append(v.groupby(['series','season'])[['step_mae','still_mae','step_direction','still_direction',
                                            'change_mae','initial_mae']].mean().reset_index().assign(condition=c))
    result=pd.concat(rows)
    result.to_csv(OUT/'rank_annual.csv',index=False)
    result.groupby(['series','condition']).mean().drop(columns='season').to_csv(OUT/'rank_moves.csv')


def check(games):
    ref=pd.read_csv(BASE/'full'/'predictions.csv',dtype={'driver_id':str})
    assert not ref.duplicated(ENTRY_KEY).any()
    assert len(ref)==11507 and ref.meeting.nunique()==413
    cols=list(ref.columns[:-2])
    assert len(games)==442*len(CONDITIONS)
    for c in CONDITIONS:
        a=pd.read_csv(BASE/c/'audit.csv')
        assert list(a.season)==list(range(2022,2027))
        assert (a[['rank_last','points_last','calibration_last']].max(axis=1)<a.cutoff).all()
        assert a.rank_cols.eq(len(schema(c)[0])).all() and a.point_cols.eq(len(schema(c)[1])).all()
        v=pd.read_csv(BASE/c/'predictions.csv',dtype={'driver_id':str})
        pd.testing.assert_frame_equal(ref[cols],v[cols])
        assert v.predicted_points.ge(0).all() and v.probability.between(0,1).all()
        np.testing.assert_allclose(v.groupby(RACE_KEY).probability.sum(),3,atol=1.e-8)
        if c=='driver_team_vehicle_venue_rules':
            assert v.groupby(RACE_KEY).predicted_points.nunique().max()==1
    seas=pd.read_csv(BASE/'full'/'seasons.csv')
    seas['win']=seas.final_points_mae<seas.baseline_final_points_mae
    seas.groupby('series').agg(full=('final_points_mae','mean'),baseline=('baseline_final_points_mae','mean'),
                             wins=('win','sum'),late=('late','sum')).to_csv(OUT/'season_check.csv')
    files=[*OUT.rglob('*.csv'),*OUT.rglob('*.gz'),OUT/'schema.json',OUT/'design.json',
           *Path('.').glob('factor*.py'),*map(Path,['research_run.py','research_data.py','research_stats.py',
           'common_model.py','common_v2.py','extension_data.py','field_data.py','race_model.py','tests/test_factorial.py'])]
    info=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','pandas','lightgbm','scipy']},
              prediction_rows=len(ref),conditions=len(CONDITIONS),meetings=ref.meeting.nunique(),
              sha256={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files) if f.exists()})
    (OUT/'audit.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        games=pd.read_csv(BASE/'race_metrics.csv')
        short=OUT/'pre2026'
        short.mkdir(exist_ok=True)
        analyze(games[games.season<2026],short)
        diagnostic()
        between(games)
        cases(games)
        coverage(games)
        trajectories()
        check(games)
        print('checks passed')
