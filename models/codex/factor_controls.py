"""Mechanism checks and an unblended linear comparator with all 32 feature subsets."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from review_metrics import RACE_KEY
from research_run import load,train
from research_stats import event_metrics
from factor_stats import analyze,BASE
import factor_design as fd

OUT=fd.OUT
NOMAKE=['make_pace','make_depth','make_recent']
CONTROLS={'manufacturer':(), 'dt_without_make':('driver','team'),
          'dt_without_specs':('driver','team'),'scale_bonus':()}


def schema(c):
    root='driver_team' if c.startswith('dt_') else 'full'
    r,p=fd.schema(root)
    if c=='scale_bonus':
        return r+['fleet_mean','fleet_trend'],p+['fleet_mean','fleet_trend','fleet_var']
    drop={v for v,d in fd.DEP.items() if 'vehicle' in d and v not in NOMAKE} if c=='dt_without_specs' else set(NOMAKE)
    return [v for v in r if v not in drop],[v for v in p if v not in drop]


def mask(x,c):
    y=fd.mask(x,'driver_team' if 'dt_' in c else 'full')
    return y.drop(columns=[col for col in y if col in list(fd.DEP)+['fleet_mean','fleet_trend','fleet_var'] and
                     col not in schema(c)[1] and col not in ['raw_team','raw_pts','raw_long']])


def fleet(target,h):
    # Observable team scale. All previously completed events including zero entries.
    v=np.zeros((len(target),3))
    for s,g in h.groupby('series'):
        counts=g.groupby(['event_date','round','team']).size().unstack(fill_value=0).sort_index()
        dates=counts.index.get_level_values('event_date').to_numpy()
        for (cutoff,team),rows in target[target.series==s].groupby(['cutoff_date','team']):
            if team=='__unreported__' or team not in counts:
                continue
            stop=np.searchsorted(dates,cutoff.to_datetime64())
            a=counts[team].to_numpy()[max(0,stop-12):stop]
            if len(a):
                v[rows.index]=a.mean(),a[-4:].mean()-a.mean(),a.std()
    return pd.DataFrame(v,columns=['fleet_mean','fleet_trend','fleet_var'])


def run(c):
    with threadpool_limits(limits=1):
        cfg=SimpleNamespace(OUT=OUT/'control',mask=mask,schema=schema,CONDITIONS=CONTROLS)
        return train(c,True,study=cfg)


def linear():
    folder=OUT/'linear'
    folder.mkdir(exist_ok=True)
    f=load('fields',OUT)
    features=list(fd.DEP)
    use=[c for c in fd.CONDITIONS if c!='joint']
    records=[]
    for y in range(2022,2027):
        valid=f[f.season==y]
        past=f[(f.season<y)&(f.event_date<valid.cutoff_date.min())]
        mu=past[features].mean()
        scale=past[features].std().clip(lower=.01)
        x=((past[features]-mu)/scale).values
        v=((valid[features]-mu)/scale).values
        ytrain=past[['points','podium']].to_numpy(float)
        mean=ytrain.mean(axis=0)
        gram=x.T@x+np.eye(len(features))*50
        rhs=x.T@(ytrain-mean)
        code,idx=pd.factorize(pd.MultiIndex.from_frame(valid[RACE_KEY]))
        n=np.bincount(code)
        base=valid[RACE_KEY+['meeting']].drop_duplicates().reset_index(drop=True)
        truth=valid[['points','podium']].to_numpy(float)
        for c in use:
            ids=np.flatnonzero([col in fd.schema(c)[1] for col in features])
            pred=mean+v[:,ids]@np.linalg.solve(gram[np.ix_(ids,ids)],rhs[ids])
            # Euclidean projection of predicted marginal probabilities onto the capped simplex.
            p=pred[:,1]
            lo,hi=np.full(len(n),-abs(p).max()-2),np.full(len(n),abs(p).max()+2)
            for _ in range(45):
                mid=(lo+hi)/2
                short=np.bincount(code,np.clip(p+mid[code],0,1))<3
                lo=np.where(short,mid,lo)
                hi=np.where(short,hi,mid)
            p=np.clip(p+mid[code],0,1)
            np.testing.assert_allclose(np.bincount(code,p),3.,atol=1e-8)
            records.append(base.assign(condition=c,points_mae=np.bincount(code,abs(pred[:,0].clip(0)-truth[:,0]))/n,
                           brier=np.bincount(code,(p-truth[:,1])**2)/n))
    games=pd.concat(records)
    games.to_csv(folder/'race_metrics.csv',index=False)
    analyze(games,folder,cols=use)


def compare():
    cases=['full','driver_team','driver_team_vehicle']
    records=[]
    for c in cases+list(CONTROLS):
        p=(BASE if c in cases else OUT/'control'/'no_sampling')/c/'predictions.csv'
        df=pd.read_csv(p,dtype={'driver_id':str})
        if c=='full':
            ref=df.drop(columns=['predicted_points','probability'])
        pd.testing.assert_frame_equal(ref,df[ref.columns])
        records.append(event_metrics(df).assign(condition=c))
    t=pd.concat(records)
    t.to_csv(OUT/'control'/'race_metrics.csv',index=False)
    t.groupby(['series','condition'])[['points_mae','brier']].mean().to_csv(OUT/'controls.csv')


if __name__=='__main__':
    path=OUT/'control'
    path.mkdir(exist_ok=True)
    data=fd.history()
    for name,target in [('fields',data),('plans',fd.rd.season_plan(data))]:
        x=load(name,OUT)
        assert target.driver_id.equals(x.driver_id)
        pd.concat([x,fleet(target,data)],axis=1).to_csv(path/(name+'.csv.gz'),index=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(run,c) for c in CONTROLS]
        with threadpool_limits(limits=1):
            linear()
        for j in jobs:
            print(j.result())
    compare()
