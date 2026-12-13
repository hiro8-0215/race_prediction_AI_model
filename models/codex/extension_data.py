"""Incremental common-input ablations on the locked first-study population."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np
import pandas as pd

from extension_sources import TECH, RULE, catalog, lagged
import research_data as original
from research_run import load
from review_metrics import RACE_KEY
from race_model import read_results

OUT = Path('output/extension')
PRIMARY = ('length','spec','scale','previous')
CONDITIONS = {'full':(), 'length':('length',),'spec':('spec',),'scale':('scale',),
              'previous':('length','spec','scale'), 'exposure':('exposure',),
              **{k:v for k,v in original.CONDITIONS.items() if k!='full'}}
DEPEND = {**{c:{'vehicle','spec'} for c in TECH},**{c:{'rules','scale'} for c in RULE},
          **{c:{'venue','length'} for c in ['has_length','log_length_ratio']},
          'length_form':{'venue','length','driver'},'length_points':{'venue','length','driver'},
          'spec_form':{'vehicle','spec','driver'},'spec_points':{'vehicle','spec','driver'},
          'driver_premium':{'driver','rules','scale'},
          'team_premium':{'team','rules','scale','exposure'}}
RANK = ['length_form','length_points','spec_form','spec_points','driver_premium','team_premium']


def schema(case):
    rank,points = original.schema(case if case in original.CONDITIONS else 'full')
    added = [c for c,deps in DEPEND.items() if not deps.intersection(CONDITIONS[case])]
    return rank+[c for c in RANK if c in added],points+added


def mask(rows,case):
    rows = original.mask(rows,case if case in original.CONDITIONS else 'full')
    return rows.drop(columns=[c for c,d in DEPEND.items() if d.intersection(CONDITIONS[case])])


def extra(races,history,context):
    # Extend only pre-existing shared rows. Past records can carry actual lengths.
    lookup = context.set_index(RACE_KEY).to_dict('index')
    result = []
    for s,group in races.groupby('series'):
        prior = history[history.series==s].sort_values(['event_date','round','driver_id'])
        stream = iter(prior.groupby(RACE_KEY,sort=False))
        event = next(stream,None)
        drivers,teams = defaultdict(list),defaultdict(list)
        for cutoff,entries in group.groupby('cutoff_date'):
            while event and event[1].event_date.iloc[0]<cutoff.normalize():
                k,past = event
                ctx = lookup[k]
                top = max(1.,past.points.max())
                spec = tuple(ctx[c] for c in TECH)
                for row in past.itertuples():
                    form = 1-(row.finish-1)/(len(past)-1) if np.isfinite(row.finish) else .25
                    record = (spec,ctx['unit_km'],form,row.points/top,float(row.finish==1),row.season)
                    drivers[row.driver_id].append(record)
                    teams[row.team].append(record)
                event = next(stream,None)
            for k,field in entries.groupby(RACE_KEY):
                ctx = lookup[k]
                spec = tuple(ctx[c] for c in TECH)
                premium = ctx['main_gap']/ctx['main_first']
                fixed = {c:ctx[c] for c in TECH+RULE+['has_length','log_length_ratio']}
                for row in field.itertuples():
                    d,t = drivers[row.driver_id][-30:],teams[row.team][-48:]
                    km = ctx['last_km']
                    # No comparison at cold starts. For 2026 lengths of earlier rounds
                    # are not collected, so use prior seasons throughout for geometry.
                    item = dict(fixed,idx=row.Index)
                    item['driver_premium'] = premium*sum(v[4] for v in d)/(len(d)+3)
                    item['team_premium'] = premium*sum(v[4] for v in t)/(len(t)+3)
                    for tag in ['length','spec']:
                        if tag=='length':
                            records = ([v for v in drivers[row.driver_id] if v[5]<row.season][-30:]
                                       if np.isfinite(km) else [])
                            w = [np.exp(-abs(np.log(v[1]/km))/.20) for v in records]
                        else:
                            records = d
                            w = [float(v[0]==spec) for v in records]
                        for j,label in [(2,'form'),(3,'points')]:
                            base = sum(v[j] for v in records)/max(1,len(records))
                            item[tag+'_'+label] = sum(a*(v[j]-base) for a,v in zip(w,records))/(3+sum(w))
                    result.append(item)
    out = pd.DataFrame(result).set_index('idx').sort_index()
    assert out.index.equals(races.index) and np.isfinite(out[list(DEPEND)].values).all()
    return out


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    raw,org = original.DATA/'races.csv',original.OUT/'nascar_organizations.csv'
    manifest = json.loads((original.OUT/'inputs.json').read_text())
    assert manifest == {p.name:digest(p) for p in [raw,org]}
    data = read_results(raw)
    names = pd.read_csv(org,dtype={'driver_id':str})
    data = data.merge(names[['source','driver_id','organization']],how='left',
                      on=['source','driver_id'],validate='many_to_one')
    assert data.organization.notna().equals(data.series.eq('nascar'))
    data['team'] = data.organization.fillna(data.team).fillna('__unreported__')
    ctx = lagged(catalog(data))
    ctx.to_csv(OUT/'sources.csv',index=False)
    ctx[ctx.season>=2022].groupby('series').has_length.agg(['sum','size','mean']).to_csv(OUT/'coverage.csv')
    ctx.drop_duplicates(['series','season'])[['series','season']+TECH+RULE].to_csv(OUT/'policy.csv',index=False)
    for name,target in [('fields',data),('plans',original.season_plan(data))]:
        base = load(name)
        keys = RACE_KEY+['driver_id','cutoff_date','event_date']
        pd.testing.assert_frame_equal(target[keys],base[keys],check_dtype=False)
        features = extra(target,data,ctx)
        combined = pd.concat([base,features],axis=1)
        combined.to_csv(OUT/(name+'.csv.gz'),index=False)
        manifest[name] = digest(original.OUT/(name+'.csv.gz'))
        manifest[name+'_extended'] = digest(OUT/(name+'.csv.gz'))
    manifest['sources'] = digest(OUT/'sources.csv')
    (OUT/'inputs.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'schema.json').write_text(json.dumps({k:dict(omit=v,rank=schema(k)[0],points=schema(k)[1])
                                               for k,v in CONDITIONS.items()},indent=2))


if __name__=='__main__':
    prepare()
