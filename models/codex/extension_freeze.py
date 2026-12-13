"""Freeze a provisional 2027 Mexico City field without touching the shared roster."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

import extension_data as ex
from extension_sources import policy,lagged
from published_inputs import load_publications,publications_at,roster_at,utc_instant
from research_run import train
from race_model import read_results
from review_metrics import RACE_KEY

# 2026 lengths are strictly for the subsequent season. Mixed source precision.
FE26 = [2933,2608,2320,3001,3001,3934,2343,2343,3337,3337,2520,3051,3051,2575,2575,2077,2077]
CASES = ['full',*ex.PRIMARY]
KEY = ('formula_e',2027)


def field_at(when):
    docs = load_publications()
    cal = [d for d in publications_at(docs,*KEY,when,'calendar') if d['round']==1][-1]
    roster = roster_at(docs,*KEY,1,when)
    rules = [d for d in publications_at(docs,*KEY,when,'rules') if d['round']==1 and 'circuit' in d['fields']][-1]
    if when>=utc_instant(cal['information_cutoff']) or when>=utc_instant(cal['start']):
        raise ValueError('Cutoff passed')
    if rules['fields']['circuit']!='ciudad-de-mexico':
        raise ValueError('Recheck circuit')
    today = when.normalize().tz_localize(None)
    f = pd.DataFrame(roster['rows']).assign(series=KEY[0],season=2027,round=1,
        meeting=cal['meeting'],cutoff_date=today,event_date=utc_instant(cal['start']).tz_localize(None),
        **rules['fields'])
    if f.driver_id.duplicated().any() or not f.vehicle_generation.eq('gen4').all():
        raise ValueError('Recheck entry list')
    # 2027 qualifying points now accrue through Duels, see SOURCES.md.
    f['scoring_format'] = 'duel_points'
    return f, [cal,rules,roster]


def design(f):
    data = read_results(ex.original.DATA/'races.csv')
    data = data[data.series.eq('formula_e')].copy()
    data['team'] = data.team.fillna('__unreported__')
    ctx = pd.read_csv(ex.OUT/'sources.csv',parse_dates=['date','cutoff'])
    ctx = ctx[ctx.series.eq('formula_e')].copy()
    assert ctx.loc[ctx.season.eq(2026),'round'].tolist()==list(range(1,18))
    ctx.loc[ctx.season.eq(2026),'unit_km'] = np.array(FE26)/1000
    next_race = dict(series=KEY[0],season=2027,round=1,circuit='mexico-city',
                     date=f.event_date.iloc[0],cutoff=f.cutoff_date.iloc[0],
                     **policy(KEY[0],2026))
    next_race['qualifying_max'] = 5
    ctx = lagged(pd.concat([ctx,pd.DataFrame([next_race])],ignore_index=True))
    base = ex.original.design(f,data)
    return pd.concat([base,ex.extra(f,data,ctx)],axis=1),ctx


def forecast(case,future):
    with threadpool_limits(limits=1):
        return train(case,True,study=ex,future=future)


def main(package):
    now = pd.Timestamp.now(tz='UTC')
    roster,sources = field_at(now)
    manifest = json.loads((ex.OUT/'inputs.json').read_text())
    assert manifest['fields_extended']==ex.digest(ex.OUT/'fields.csv.gz')
    assert manifest['sources']==ex.digest(ex.OUT/'sources.csv')
    assert manifest['races.csv']==ex.digest(ex.original.DATA/'races.csv')
    if package.exists():
        raise FileExistsError('Snapshots cannot be overwritten')
    field,ctx = design(roster)
    with ProcessPoolExecutor(max_workers=2) as pool:
        pred = pd.concat(pool.map(partial(forecast,future=field),CASES))
    result = pred.merge(roster[['driver_id','driver','team']],on='driver_id',validate='many_to_one')
    assert len(result)==len(field)*len(CASES)
    np.testing.assert_allclose(result.groupby('condition').probability.sum(),3.,atol=1e-9,rtol=0)
    assert result.predicted_points.ge(0).all()
    end = pd.Timestamp.now(tz='UTC')
    assert end<utc_instant(sources[0]['information_cutoff'])
    package.mkdir(exist_ok=False,parents=True)
    (package/'publications.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf8')
    ctx.to_csv(package/'context.csv',index=False)
    field.to_csv(package/'features.csv',index=False)
    result.sort_values(['condition','probability'],ascending=[True,False]).to_csv(package/'predictions.csv',index=False)
    audit = dict(forecast_at=end.isoformat(),observed_at=now.isoformat(),
                 deadline=sources[0]['information_cutoff'],reported=len(field),
                 expected=sources[2]['expected_field_size'],roster_complete=sources[2]['complete'],
                 eligible_for_primary_analysis=False,conditions=CASES,training=manifest,
                 sha256={p.name:ex.digest(p) for p in package.iterdir()},
                 code={p.name:ex.digest(p) for p in Path('.').glob('*.py')})
    (package/'manifest.json').write_text(json.dumps(audit,indent=2))
    print(package,len(result),audit['reported'],audit['expected'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package',type=Path)
    main(parser.parse_args().package)
