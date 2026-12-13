"""Retrospective mover and within-supplier comparisons. Never used for model selection."""
from itertools import combinations
import numpy as np
import pandas as pd
from factor_design import history,OUT
from review_metrics import RACE_KEY,ENTRY_KEY
from factor_stats import BASE

# Consolidate likely rebrands/successors for an additional conservative mover definition.
# These group definitions are only used here. Also produce the original-ID sensitivity result.
LINKS=[
    'toro-rosso alphatauri rb racing-bulls','alfa-romeo kick-sauber audi','renault alpine',
    'racing-point aston-martin','ds-techeetah-formula-e-team ds-techeetah','venturi-formula-e-team rokit-venturi-racing maserati-msg-racing citroen-racing',
    'bmw-i-andretti-motorsport avalanche-andretti-formula-e andretti-formula-e','panasonic-jaguar-racing jaguar-racing jaguar-tcs-racing',
    'envision-virgin-racing envision-racing','nissan-e-dams nissan-formula-e-team',
    'mercedes-benz-eq-formula-e-team mercedes-eq-formula-e-team neom-mclaren-formula-e-team',
    'geox-dragon dragon-penske-autosport ds-penske','nio-formula-e-team nio-333-fe-team nio-333-racing ert-formula-e-team cupra-kiro',
    'abt-cupra-formula-e-team lola-yamaha-abt-formula-e-team',
    'toyota-gazoo-racing-wrt toyota-gazoo-racing-wrt-ng toyota-gazoo-racing-wrt2']
ALIAS={v:row.split()[0] for row in LINKS for v in row.split()}
for a,others in [('rfk racing',['roush fenway racing','roush fenway keselowski racing']),
                 ('legacy motor club',['petty gms','petty gms motorsports','richard petty motorsports']),
                 ('hyak motorsports',['jtg daugherty racing']),('haas factory team',['stewart-haas racing']),
                 ('live fast motorsports',['power source']),('xci racing',['23xi racing'])]:
    ALIAS.update({v:a for v in others})


def data():
    x=history()
    for c in ['full','team','driver','vehicle','driver_team']:
        df=pd.read_csv(BASE/c/'predictions.csv',dtype={'driver_id':str})
        x=x.merge(df[ENTRY_KEY+['predicted_points']].rename(columns={'predicted_points':c+'_pred'}),
                  on=ENTRY_KEY,how='left',validate='one_to_one')
    x['score']=1-(x.finish-1)/(x.groupby(RACE_KEY).driver_id.transform('size')-1)
    x['score']=x.score.fillna(0)
    x['org']=x.team.replace(ALIAS)
    x.loc[x.team=='__unreported__','org']=None
    return x.sort_values(['series','event_date','round','driver_id'])


def moves(x,org='org',window=3):
    records=[]
    for (s,d),g in x.groupby(['series','driver_id']):
        g=g.reset_index(drop=True)
        ids=g[org].to_numpy()
        for i in np.flatnonzero(ids[1:]!=ids[:-1])+1:
            if i<window or i+window>len(g) or g.season[i]<2022:
                continue
            before,after=g.iloc[i-window:i],g.iloc[i:i+window]
            if (before[org].nunique(dropna=False)!=1 or after[org].nunique(dropna=False)!=1 or
                before.org.isna().any() or after.org.isna().any() or
                (after.event_date.iloc[0]-before.event_date.iloc[-1]).days>365 or
                (after.event_date.iloc[-1]-before.event_date.iloc[0]).days>540):
                continue
            item=dict(series=s,driver=d,season=g.season[i],first_round=g['round'][i],
                      old=g.team[i-1],new=g.team[i],old_group=ids[i-1],new_group=ids[i],
                      change=after.score.mean()-before.score.mean(),window=window,definition=org,
                      manufacturer_switch=g.brand[i-1]!=g.brand[i])
            # Compare a mover to the rest of the entry at each actual event.
            a,b=before.peer_delta,after.peer_delta
            item['peer_change']=b.mean()-a.mean() if min(a.count(),b.count())>=2 else np.nan
            for c in ('full','team','driver','vehicle','driver_team'):
                item['mae_'+c]=abs(after.points-after[c+'_pred']).mean()
            records.append(item)
    return pd.DataFrame(records)


def peers(x,org):
    t=x[x.org.notna()].copy()
    teammates=t.groupby(RACE_KEY+[org]).score
    others=(teammates.transform('sum')-t.score)/(teammates.transform('size')-1).replace(0,np.nan)
    return x.assign(peer_delta=(t.score-others))


def paired(x,org):
    t=x[(x.season>=2022)&x.org.notna()&x.brand.notna()].copy()
    names=RACE_KEY+['brand']
    y=t.groupby(names+[org])[['points','score','full_pred','driver_pred','team_pred','vehicle_pred']].mean().reset_index()
    out=[]
    for k,g in y.groupby(names):
        if len(g)<2:
            continue
        for a,b in combinations(g.to_dict('records'),2):
            diff=a['points']-b['points']
            row=dict(zip(names,k),left=a[org],right=b[org],diff=diff,score_gap=abs(a['score']-b['score']),
                     definition=org)
            for c in ('full','driver','team','vehicle'):
                gap=a[c+'_pred']-b[c+'_pred']
                row['error_'+c]=abs(diff-gap)
            out.append(row)
    return pd.DataFrame(out)


def summary():
    x=data()
    pd.DataFrame(sorted(ALIAS.items()),columns=['raw','linked']).to_csv(OUT/'aliases.csv',index=False)
    movers,within=[],[]
    for org in ['org','team']:
        t=peers(x,org)
        for n in [3,5]:
            m=moves(t,org,n)
            movers.append(m)
        within.append(paired(x,org))
    transfers=pd.concat(movers,ignore_index=True)
    transfers.to_csv(OUT/'moves.csv',index=False)
    pairs=pd.concat(within,ignore_index=True)
    pairs.to_csv(OUT/'supplier_pairs.csv',index=False)
    # Equal weights per comparison within supplier, per supplier within race, per race in series.
    out=[]
    for (s,org),g in pairs.groupby(['series','definition']):
        cols=['score_gap','error_full','error_team','error_vehicle','error_driver']
        games=g.groupby(RACE_KEY+['brand'])[cols].mean().groupby(RACE_KEY).mean()
        out.append(dict(series=s,definition=org,n=len(g),events=len(games),brands=g.brand.nunique(),**games.mean().to_dict()))
    brands=pd.DataFrame(out)
    brands.to_csv(OUT/'suppliers.csv',index=False)
    print(brands.round(3).to_string(index=False))
    out=[]
    for key,g in transfers.groupby(['series','definition','window']):
        cols=['change','peer_change','mae_full','mae_team','mae_driver','mae_vehicle','mae_driver_team']
        out.append(dict(zip(['series','definition','window'],key),n=len(g),drivers=g.driver.nunique(),peer_n=g.peer_change.count(),
                        **g[cols].mean().to_dict()))
    m=pd.DataFrame(out)
    m.to_csv(OUT/'movers.csv',index=False)
    print(m[m.window.eq(3)].round(3).to_string(index=False))


if __name__=='__main__':
    summary()
