"""The design is defined by the information REMOVED, including downstream predictors."""
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

import research_data as rd
import extension_data as ed
import field_data as fd
from research_run import load
from review_metrics import RACE_KEY

OUT=Path('output/factorial')
GROUPS=('driver','team','vehicle','venue','rules')
CONDITIONS={('_'.join(g) or 'full'):g for n in range(6) for g in itertools.combinations(GROUPS,n)}
CONDITIONS['joint']=()
D,T,V,C,R=GROUPS
CROSS=['make_turns','make_straights','make_profile','make_profile_depth']
DEP={c:rd.dependencies(c) for c in rd.ALL}
DEP.update({c:g.intersection(GROUPS) for c,g in ed.DEPEND.items()})
DEP.update({'route_known':{C},'turn_density':{C},'long_line':{C},'bend_skill':{D,C},'line_skill':{D,C},
            'team_pace':{T},'team_depth':{T},'team_recent':{T},
            'make_pace':{V},'make_depth':{V},'make_recent':{V},
            'team_shift':{T,V},'shift_known':{T,V}})
assert set(DEP)==set(fd.schema('full')[1])-set(rd.META)


def name(drop):
    return '_'.join(g for g in GROUPS if g in drop) or 'full'


def schema(case):
    rank,points=fd.schema('full')
    if case=='joint':
        return rank+CROSS[:3],points+CROSS
    drop=set(CONDITIONS[case])
    return tuple([c for c in cols if c in rd.META or not (drop & DEP[c])] for cols in [rank,points])


def mask(rows,case):
    # The residual head and recent podium blend operate outside the main design matrix.
    cols=schema(case)[1]
    out=rows.drop(columns=[c for c in list(DEP)+CROSS if c in rows and c not in cols])
    for c in ('raw_team','raw_pts','raw_long'):
        if c not in out:
            out[c]=0.
    return out


def history():
    raw=rd.DATA/'races.csv'
    table=rd.OUT/'nascar_organizations.csv'
    manifest=json.loads((ed.OUT/'inputs.json').read_text())
    for path in (raw,table):
        assert ed.digest(path)==manifest[path.name]
    x=rd.read_results(raw)
    teams=pd.read_csv(table,dtype={'driver_id':str})
    x=x.merge(teams[['source','driver_id','organization']],on=['source','driver_id'],how='left',validate='many_to_one')
    assert x.organization.notna().equals(x.series.eq('nascar'))
    x['team']=x.organization.fillna(x.team).fillna('__unreported__')
    x['brand']=[fd.supplier(r.series,r.season,r.team,r.vehicle_make) for r in x.itertuples()]
    timing=pd.read_csv(fd.OUT/'times.csv',dtype={'driver_id':str})
    cols=RACE_KEY+['driver_id','finish']
    pd.testing.assert_frame_equal(timing[cols],x[cols])
    reject=pd.read_csv(fd.OUT/'rejected.csv')
    exclude=pd.MultiIndex.from_frame(x[RACE_KEY]).isin(pd.MultiIndex.from_frame(reject))
    gap=np.log1p(timing.gap_per_hour.mask(exclude))
    x['pace_gap']=(gap-gap.groupby([x[k] for k in RACE_KEY]).transform('median')).clip(-3,3)
    return x


def cross(x):
    # Center straight/density at fixed scales, multiply by the manufacturer's recent relative pace.
    # Also estimate deviation of this manufacturer's time on past, similarly shaped routes.
    g=x.route_known.to_numpy()
    a=np.log(np.maximum(.1,x.turn_density.to_numpy())/3)*g
    b=np.log(np.maximum(1,x.long_line.to_numpy())/700)*g
    x=x.assign(a=a,b=b)
    out=np.zeros((len(x),4))
    out[:,0]=a*x.make_pace
    out[:,1]=b*x.make_pace
    past=x[x.route_known.eq(1)].groupby(['series','brand','event_date','season','round'],as_index=False).agg(
        t=('pace_gap','median'),a=('a','first'),b=('b','first')).dropna()
    for (s,brand),group in x[x.route_known.eq(1)].groupby(['series','brand']):
        h=past[(past.series==s)&(past.brand==brand)].sort_values(['event_date','round'])
        if h.empty:
            continue
        days=h.event_date.to_numpy()
        ab=h[['a','b']].to_numpy()
        times=h.t.to_numpy()
        for _,race in group.groupby(RACE_KEY):
            idx=race.index
            j=idx[0]
            end=np.searchsorted(days,race.cutoff_date.iloc[0].normalize().to_datetime64(),side='left')
            if not end:
                continue
            sl=slice(max(0,end-24),end)
            w=np.exp(-np.linalg.norm(ab[sl]-np.array([a[j],b[j]]),axis=1)/.45)
            out[idx,2]=np.dot(w,times[sl]-times[sl].mean())/(3+w.sum())
            out[idx,3]=w.sum()/24
    return pd.DataFrame(out,columns=CROSS,index=x.index)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    data=history()
    meta=[]
    for n,roster in [('fields',data),('plans',rd.season_plan(data))]:
        x=load(n,fd.OUT)
        key=RACE_KEY+['driver_id','event_date','cutoff_date']
        pd.testing.assert_frame_equal(roster[key],x[key],check_dtype=False)
        if n=='fields':
            target=x[['series','season','round','event_date','cutoff_date','turn_density','long_line','route_known','make_pace']].copy()
            target['brand']=roster.brand
            target['pace_gap']=roster.pace_gap
            extra=cross(target)
        else:
            future=x[['series','season','round','event_date','cutoff_date','turn_density','long_line','route_known','make_pace']].copy()
            future['brand']=[fd.supplier(r.series,r.season,r.team,r.vehicle_make) for r in roster.itertuples()]
            # Compute each origin separately without adding plan rows to the historical observations.
            extra=pd.DataFrame(0.,index=x.index,columns=CROSS)
            for (s,y),group in future.groupby(['series','season']):
                origin=group.cutoff_date.iloc[0]
                past=target[(target.series==s)&(target.event_date<origin)]
                combined=pd.concat([past,group],ignore_index=True)
                extra.loc[group.index]=cross(combined).tail(len(group)).to_numpy()
        assert np.isfinite(extra.values).all()
        pd.concat([x,extra],axis=1).to_csv(OUT/(n+'.csv.gz'),index=False)
        meta.append((n,ed.digest(fd.OUT/(n+'.csv.gz'))))
    (OUT/'schema.json').write_text(json.dumps({c:dict(drop=v,ranking=schema(c)[0],points=schema(c)[1])
        for c,v in CONDITIONS.items()},indent=2))
    (OUT/'design.json').write_text(json.dumps(dict(original=dict(meta),groups=GROUPS,
        dependencies={c:sorted(v) for c,v in DEP.items()},cross=CROSS,
        tests=['5 single','10 pair excess','joint v full'],metrics=['points_mae','brier'],
        resampling='3 consecutive meeting circular blocks within season',seed=20261213,
        evaluation='2022-2026 retrospective',training='pooled expanding; all columns'),indent=2))
