"""Observed elapsed gaps. Invalid results, lapped cars and non-starters are not zero gaps."""
from zipfile import ZipFile
import json
import re
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from field_fetch import ROOT,CACHE,SHARED,SLUGS
from prepare_data import slug
from review_metrics import RACE_KEY

TITLES = dict(montecarlo='Monte_Carlo_Rally',corsica='Tour_de_Corse',germany='Rallye_Deutschland',
    turkey='Rally_Turkey',wales='Wales_Rally_GB',sardinia='Rally_Italia_Sardegna',spain='Rally_Catalunya',
    portugal='Rally_de_Portugal',arctic='Arctic_Rally_Finland',croatia='Croatia_Rally',safari='Safari_Rally',
    ypres='Ypres_Rally',acropolis='Acropolis_Rally',newzealand='Rally_New_Zealand',cer='Central_European_Rally',
    canarias='Rally_Islas_Canarias',paraguay='Rally_del_Paraguay',saudiarabia='Rally_Saudi_Arabia')


def sec(s):
    if not re.fullmatch(r'\+?\d+(?::\d+){0,2}(?:\.\d+)?',s):
        return np.nan
    return sum(float(x)*60**i for i,x in enumerate(s.split(':')[::-1]))


def rally(year,rnd):
    key = SLUGS[year].split()[rnd-1]
    path = CACHE/(str(year)+'_'+TITLES.get(key,'Rally_'+key.title())+'.html')
    if not path.exists():
        return {},path.name
    soup = BeautifulSoup(path.read_bytes(),'lxml')
    for node in soup.select('sup,del,strike,s'):
        node.decompose()
    for t in soup.select('table.wikitable'):
        head = t.get_text(' ',strip=True)[:150]
        if not all(x in head for x in ('Driver','Time','Car')):
            continue
        times = {}
        for tr in t.select('tr'):
            a=[td.get_text(' ',strip=True) for td in tr.select('th,td')]
            a=[re.sub(r'^(\d+:\d+)\.(\d+\.\d+)$',r'\1:\2',value) for value in a]
            j=next((i for i,x in enumerate(a) if re.fullmatch(r'\d+:\d+:\d+\.\d+',x)),None)
            if j and j>=6:
                driver=slug(a[j-4])
                times[driver]=sec(a[j])
        if times:
            return times,path.name
    return {},path.name


def formula_e(year,rnd):
    path = SHARED/f'fe-race-{year}-{rnd}.html'
    soup=BeautifulSoup(path.read_bytes(),'lxml')
    gaps={}
    winner=np.nan
    for tr in soup.select('[data-testid="results-row-result"]'):
        d=tr.select_one('[class*="nameLabel"]')
        t=tr.select_one('[class*="value--time"]')
        pos=tr.select_one('[class*="positionInner"]')
        if d and t and pos:
            name=slug(d.get_text(' ',strip=True))
            value=t.get_text(strip=True)
            if re.match(r'^1(?!\d)',pos.get_text(strip=True)):
                winner=sec(value)
                gaps[name]=0.
            elif value.startswith('+'):
                gaps[name]=sec(value)
    return winner,gaps,path.name


def nascar(race):
    path=SHARED/f"nascar-race-{race.season}-{race.source.split('/')[-2]}.json"
    rec=json.loads(path.read_bytes())['weekend_race'][0]
    win=sec(str(rec['total_race_time']))
    gaps = {}
    for row in rec['results']:
        if row['finishing_position']==1:
            gaps[str(row['driver_id'])]=0.
        elif (row['finishing_position'] or 0)>1 and row.get('diff_time') and row.get('diff_laps')==0 and row['laps_completed']==rec['actual_laps']:
            gaps[str(row['driver_id'])]=row['diff_time']/1000.
    return win,gaps,path.name


def f1():
    with ZipFile(SHARED/'f1db-2026.csv.zip') as z:
        frame=pd.read_csv(z.open('f1db-races-race-results.csv'),low_memory=False)
    return {(y,n):r for (y,n),r in frame[frame.year>=2019].groupby(['year','round'])}


def extract(data):
    f=f1()
    table=[]
    for (s,y,n),r in data.groupby(RACE_KEY):
        winner = r.loc[r.finish.eq(1),'driver_id'].item()
        if s=='f1':
            t=f[y,n]
            win=t.loc[t.positionNumber==1,'timeMillis'].iloc[0]/1000
            gaps=(t.set_index('driverId').gapMillis/1000).to_dict()
            assert t.loc[t.positionNumber==1,'driverId'].iloc[0]==winner
            gaps[winner]=0.
            source='f1db-2026.csv.zip'
        elif s=='formula_e':
            win,gaps,source=formula_e(y,n)
        elif s=='wrc':
            times,source=rally(y,n)
            if 'dani-sordo' in times:
                times['daniel-sordo']=times['dani-sordo']
            if 'daniel-sordo' in times:
                times['dani-sordo']=times['daniel-sordo']
            win=times.get(winner,np.nan)
            gaps={k:v-win for k,v in times.items()}
        else:
            win,gaps,source=nascar(r.iloc[0])
        for v in r.itertuples():
            g=gaps.get(v.driver_id,np.nan)
            valid=(np.isfinite(v.finish) and win>300 and gaps.get(winner)==0 and
                   (g==0 if v.finish==1 else 0<g<win))
            table.append((s,y,n,v.driver_id,v.finish,win,g,3600*g/win if valid else np.nan,source))
    tab=pd.DataFrame(table,columns=RACE_KEY+['driver_id','finish','winner_seconds','gap_seconds','gap_per_hour','file'])
    # A winner alone does not constitute a measured gap distribution.
    counts=tab.groupby(RACE_KEY).gap_per_hour.transform('count')
    tab.loc[counts<3,'gap_per_hour']=np.nan
    tab.to_csv(ROOT/'times.csv',index=False)
    print(tab.groupby(['series','season']).gap_per_hour.agg(['count','size','median','max']).round(2).to_string())


if __name__=='__main__':
    from race_model import read_results, DATA
    extract(read_results(DATA/'races.csv'))
