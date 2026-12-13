"""Common route and timed performance study. No same-event measurements in predictors."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
import extension_data as base
from research_run import load
from race_model import read_results
from review_metrics import RACE_KEY
from field_fetch import ROOT as OUT

PRIMARY=('geometry','team_time','make_time','change','previous')
CONDITIONS={'full':(), 'geometry':('geometry',),'team_time':('team_time',),'make_time':('make_time',),
            'change':('change',),'previous':('geometry','team_time','make_time','change'),
            'clock':('team_time','make_time','change'),'bends':('bends',),'line':('line',)}
DEP={'route_known':{'geometry'},'turn_density':{'geometry','bends'},'long_line':{'geometry','line'},
     'bend_skill':{'geometry','bends'},'line_skill':{'geometry','line'},
     'team_pace':{'team_time'},'team_depth':{'team_time'},'team_recent':{'team_time'},
     'make_pace':{'make_time'},'make_depth':{'make_time'},'make_recent':{'make_time'},
     'team_shift':{'team_time','change'},'shift_known':{'team_time','change'}}
RANK=['bend_skill','line_skill','team_pace','team_recent','make_pace','make_recent','team_shift']


def schema(case):
    r,p=base.schema('full')
    use=[c for c,v in DEP.items() if not v.intersection(CONDITIONS[case])]
    return r+[c for c in RANK if c in use],p+use


def mask(rows,case):
    return rows.drop(columns=[c for c,v in DEP.items() if v.intersection(CONDITIONS[case])])


def supplier(s,y,team,brand):
    if s!='formula_e':
        return {'bwt-mercedes':'mercedes','rbpt':'honda-rbpt'}.get(brand,brand)
    if team=='__unreported__':
        return None
    if 'andretti' in team:
        return 'bmw' if y<2023 else 'porsche'
    if 'venturi' in team or 'hwa' in team:
        return 'venturi' if y==2019 else 'mercedes'
    if 'envision' in team:
        return 'audi' if y<2023 else 'jaguar'
    if team.startswith(('ds-','maserati','citroen')):
        return 'stellantis'
    if 'cupra-kiro' in team:
        return 'porsche'
    if 'abt-cupra' in team:
        return 'mahindra'
    if 'mclaren' in team:
        return 'nissan'
    if 'dragon' in team:
        return 'penske'
    if 'ert-' in team:
        return 'nio'
    for word in ('audi','mercedes','jaguar','mahindra','nissan','porsche','nio','lola'):
        if word in team:
            return word
    raise ValueError(team)


def history():
    raw=base.original.DATA/'races.csv'
    org=base.original.OUT/'nascar_organizations.csv'
    meta=json.loads((base.OUT/'inputs.json').read_text())
    for p in [raw,org]:
        assert base.digest(p)==meta[p.name]
    data=read_results(raw)
    names=pd.read_csv(org,dtype={'driver_id':str})
    data=data.merge(names[['source','driver_id','organization']],how='left',on=['source','driver_id'],validate='many_to_one')
    data['team']=data.organization.fillna(data.team).fillna('__unreported__')
    times=pd.read_csv(OUT/'times.csv',dtype={'driver_id':str})
    keys=RACE_KEY+['driver_id']
    pd.testing.assert_frame_equal(data[keys+['finish']],times[keys+['finish']])
    # Reject ambiguous classifications instead of inferring a time from finishing position.
    t=times.sort_values(RACE_KEY+['finish']).dropna(subset=['gap_per_hour'])
    bad=t[t.groupby(RACE_KEY).gap_per_hour.diff() < -1e-6][RACE_KEY].drop_duplicates()
    bad.to_csv(OUT/'rejected.csv',index=False)
    data['gap']=times.gap_per_hour
    data.loc[pd.MultiIndex.from_frame(data[RACE_KEY]).isin(pd.MultiIndex.from_frame(bad)),'gap']=np.nan
    # Relative log gap to the median timed finisher in the same event, robust to extremes.
    log=np.log1p(data.gap)
    data['pace_gap']=(log-log.groupby([data[k] for k in RACE_KEY]).transform('median')).clip(-3,3)
    data['brand']=[supplier(r.series,r.season,r.team,r.vehicle_make) for r in data.itertuples()]
    data[['series','season','team','vehicle_make','brand']].drop_duplicates().to_csv(OUT/'brands.csv',index=False)
    data.groupby(['series','season']).gap.agg(['count','size','median']).to_csv(OUT/'clock_coverage.csv')
    return data


def routes():
    source=pd.read_csv(base.OUT/'sources.csv',parse_dates=['date','cutoff','last_date'])
    maps=pd.read_csv(OUT/'maps.csv')
    # Use exactly the same previous edition as the existing length predictor.
    past=source.drop(columns='last_date').merge(maps,on=RACE_KEY,validate='one_to_one').rename(columns={'date':'last_date'})
    key=['series','circuit','last_date']
    cols=['density','straight','density3','straight3','relief','grade']
    lookup=past[key+cols].drop_duplicates(key,keep='last')
    ctx=source.merge(lookup,on=key,how='left',validate='many_to_one')
    assert ctx.last_date.dropna().lt(ctx.loc[ctx.last_date.notna(),'cutoff']).all()
    ctx.to_csv(OUT/'routes.csv',index=False)
    ctx[ctx.season>=2022].groupby('series').agg(events=('round','size'),shape=('density','count'),
        height=('relief','count'),grade=('grade','count')).to_csv(OUT/'coverage.csv')
    return ctx


def pace(history):
    values=[t[1] for t in history[-12:]]
    return (sum(values)/(3+len(values)),len(values)/12,sum(values[-4:])/(3+len(values[-4:])))


def shift(hist,gen,prev):
    if not prev:
        return 0.,0
    before=[v for g,v in hist if g==prev][-12:]
    after=[v for g,v in hist if g==gen][-12:]
    if min(len(before),len(after))<3:
        return 0.,0
    return sum(after)/(len(after)+3)-sum(before)/(len(before)+3),1


def features(target,data,ctx,alt=False):
    geo=ctx.set_index(RACE_KEY).to_dict('index')
    result=[]
    for s,group in target.groupby('series'):
        tech=[]
        drivers,teams,brands=defaultdict(list),defaultdict(list),defaultdict(list)
        events=data[data.series.eq(s)].sort_values(['event_date','round','driver_id'])
        stream=iter(events.groupby(RACE_KEY,sort=False))
        event=next(stream,None)
        for cutoff,entries in group.groupby('cutoff_date'):
            while event and event[1].event_date.iloc[0]<cutoff.normalize():
                k,past=event
                gen=past.vehicle_generation.iloc[0]
                if not tech or tech[-1]!=gen:
                    tech.append(gen)
                for idcol,store in [('team',teams),('brand',brands)]:
                    for key,value in past.groupby(idcol).pace_gap.median().dropna().items():
                        if key!='__unreported__':
                            store[key].append((gen,value))
                for r in past.itertuples():
                    score=1-(r.finish-1)/(len(past)-1) if np.isfinite(r.finish) else .25
                    drivers[r.driver_id].append((r.season,geo[k],score))
                event=next(stream,None)
            for k,field in entries.groupby(RACE_KEY):
                gr=geo[k]
                gen=field.vehicle_generation.iloc[0]
                prev=next((v for v in tech[::-1] if v!=gen),None)
                known=np.isfinite(gr['density'])
                a,b=('density3','straight3') if alt else ('density','straight')
                for r in field.itertuples():
                    make=supplier(s,r.season,r.team,r.vehicle_make)
                    hist=teams[r.team]
                    rec=[v for v in drivers[r.driver_id] if v[0]<r.season][-30:]
                    def skill(col):
                        if not known:
                            return 0.
                        sample=[v for v in rec if np.isfinite(v[1][col])]
                        mean=sum(v[2] for v in sample)/max(len(sample),1)
                        w=[np.exp(-abs(np.log((gr[col]+.01)/(v[1][col]+.01)))/.35) for v in sample]
                        return sum(x*(v[2]-mean) for x,v in zip(w,sample))/(sum(w)+3)
                    result.append([r.Index,int(known),gr[a] if known else 0,gr[b] if known else 0,
                                   skill(a),skill(b),*pace(hist),*pace(brands[make]),*shift(hist,gen,prev)])
    frame=pd.DataFrame(result,columns=['idx',*DEP]).set_index('idx').sort_index()
    assert frame.index.equals(target.index) and np.isfinite(frame.values).all()
    return frame


def prepare(alt=False):
    data=history()
    ctx=routes()
    folder=OUT/'threshold3' if alt else OUT
    folder.mkdir(exist_ok=True,parents=True)
    for name,target in [('fields',data),('plans',base.original.season_plan(data))]:
        df=load(name,base.OUT)
        keys=RACE_KEY+['driver_id','event_date','cutoff_date']
        pd.testing.assert_frame_equal(df[keys],target[keys],check_dtype=False)
        extra=features(target,data,ctx,alt)
        rows=pd.concat([df,extra],axis=1)
        pd.testing.assert_frame_equal(mask(rows,'previous'),df)
        rows.to_csv(folder/(name+'.csv.gz'),index=False)
        if name=='fields':
            q=rows[rows.season>=2022]
            q.groupby('series').agg(entries=('round','size'),team=('team_depth',lambda x:(x>0).sum()),
                make=('make_depth',lambda x:(x>0).sum()),change=('shift_known','sum')).to_csv(folder/'exposure.csv')
    (folder/'schema.json').write_text(json.dumps({c:schema(c) for c in CONDITIONS},indent=2))
    print('created',folder,flush=True)


if __name__=='__main__':
    prepare()
