"""Frozen technical and historical course data. See output/extension/SOURCES.md."""
import numpy as np
import pandas as pd
from review_metrics import RACE_KEY

# End-year, in the archive's order. Only *earlier seasons* supply length predictors.
FE_METRES = {
    2019:[2495,2971,2348,2093,1860,2236,2849,1930,1765,2355,2750,2373,2373],
    2020:[2495,2495,2348,2606,2971,2355,2355,2355,2355,2505,2505],
    2021:[2495,2495,3380,3380,3376,3376,3318,2982,2982,2320,2320,2252,2252,2355,2355],
    2022:[2495,2495,2606,3385,3385,3337,2355,2355,2370,2971,2320,2320,2141,2141,2618,2618],
    2023:[2606,2495,2495,2830,2927,2960,2355,2355,3337,2370,2370,3190,3385,3385,2080,2080],
    2024:[2630,2495,2495,2960,2585,3381,3381,3337,2343,2343,3051,3051,3190,3190,2080,2080],
    2025:[2933,2630,3001,3001,3551,3337,3337,2575,2575,3051,3051,2370,2343,2343,2077,2077]
}
STAGES = {
    2019:[16,19,21,14,18,16,20,19,23,19,17,22,17],
    2020:[16,11,21,17,12,16,16],
    2021:[14,10,20,20,20,18,24,20,15,19,17,16],
    2022:[17,17,20,21,21,19,24,22,20,16,17,19,19],
    2023:[18,18,23,20,19,19,19,21,22,15,16,18,22],
    2024:[17,18,19,20,22,16,19,20,20,15,16,18,21],
    2025:[18,18,21,18,24,16,17,20,20,19,16,18,20,17]
}

TECH = ['min_rim_in','max_rim_in','max_driven_wheels','hybrid_era','electric_only']
RULE = ['main_first','main_gap','intermediate_main','qualifying_max','fastest_lap',
        'power_stage','other_segment_max']


def policy(s,y):
    # Rim range across the season's common setups, not an individual car measurement.
    if s=='f1':
        r = 13 if y<2022 else 18
        tech = (r,r,2,1,0)
        points = (25,7,0,0,int(y<=2024),0,0)
    elif s=='wrc':
        tech = (15,18,4,int(2022<=y<=2024),0)
        points = ((18,3,1,0,0,5,7) if y==2024 else
                  (25,8,0,0,0,5,5) if y>=2025 else (25,7,0,0,0,5,0))
    elif s=='formula_e':
        tech = (18,18,4 if y>=2025 else 2,0,1)
        points = (25,7,0,3+int(y in (2020,2021)),1,0,0)
    elif s=='nascar':
        r = 15 if y<2022 else 18
        tech = (r,r,2,0,0)
        points = (55 if y>=2026 else 40,20 if y>=2026 else 5,0,0,0,0,10)
    else:
        raise KeyError(s)
    return dict(zip(TECH+RULE,tech+points,strict=True))


def catalog(data):
    out = []
    for (s,y),season in data.drop_duplicates(RACE_KEY).groupby(['series','season']):
        if y>2026 or y<2019:
            raise ValueError("Unreviewed season")
        if y<2026 and s in ('formula_e','wrc'):
            assert len(season)==len((FE_METRES if s=='formula_e' else STAGES)[y])
        for race in season.itertuples():
            idx = race.round-1
            key = str(race.circuit)
            count,km,source = None,None,None
            if s=='formula_e':
                if key=='ciudad-de-mexico':
                    key='mexico-city'
                if key=='miami' and y==2026:
                    key='miami-autodrome'
            if y<2026:
                km,source = race.course_length_km,race.source
                if s=='wrc':
                    count = STAGES[y][idx]
                    km,source = race.distance_km/count,race.roster_source
                if s=='formula_e':
                    km = FE_METRES[y][idx]/1000
                    source = ('https://www.racingyears.com/results/'+str(y)+'/Formula_E'
                              if y!=2021 else 'SOURCES.md#fe2021')
                assert np.isfinite(km) and .4<km<40
            out.append(dict(series=s,season=y,round=race.round,circuit=key,
                            date=race.event_date,cutoff=race.cutoff_date,stages=count,
                            unit_km=km,reference=source,**policy(s,y)))
    return pd.DataFrame(out)


def lagged(table):
    """Each season uses the last known edition, never its own length/results."""
    blocks = []
    for (s,y),group in table.groupby(['series','season']):
        past = table[(table.series==s)&(table.season<y)&(table.date<group.cutoff.min())]
        last = past.sort_values('date').drop_duplicates('circuit',keep='last').set_index('circuit')
        median = past.unit_km.median() if len(past) else 1.
        g = group.copy()
        g['last_date'] = group.circuit.map(last.date)
        g['last_km'] = group.circuit.map(last.unit_km)
        g['has_length'] = g.last_km.notna().astype(int)
        g['log_length_ratio'] = np.log(g.last_km.fillna(median)/median)
        assert (g.last_date.isna()|(g.last_date<g.cutoff)).all()
        blocks.append(g)
    return pd.concat(blocks).sort_index()
