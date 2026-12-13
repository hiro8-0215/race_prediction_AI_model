"""Inference for the full factorial, resampling paired races in weekend blocks."""
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from factor_design import OUT,GROUPS,CONDITIONS,name
from research_stats import holm
from race_model import SERIES

BASE=OUT/'no_sampling'
N=9999
METRICS=('points_mae','brier')
PAIRS=list(combinations(GROUPS,2))
NAMES=list(CONDITIONS)


def contrasts():
    def unit(g):
        return np.eye(len(NAMES))[NAMES.index(name(g))]
    ref=unit(())
    terms={}
    for a in GROUPS:
        terms['single',a]=unit([a])-ref
    for a,b in PAIRS:
        terms['excess',name([a,b])]=unit([a,b])-unit([a])-unit([b])+ref
    terms['added','joint']=np.eye(len(NAMES))[-1]-ref
    for a,b in PAIRS:
        terms['both',name([a,b])]=unit([a,b])-ref
    for a in GROUPS:
        # Average loss increase over every possible order of removal (Shapley).
        rest=[g for g in GROUPS if g!=a]
        terms['shapley',a]=sum((unit((*s,a))-unit(s))/(5*comb(4,n))
            for n in range(5) for s in combinations(rest,n))
    mat=np.array(list(terms.values()))
    np.testing.assert_allclose(mat[-5:].sum(axis=0),unit(GROUPS)-ref,atol=1e-12)
    return list(terms),mat


def weights(index,rng,width,n=N):
    # Within year, resample blocks of consecutive meetings, not individual driver records.
    keys=index.to_frame(index=False)
    w=np.zeros((n,len(keys)),dtype=np.float64)
    for y,g in keys.groupby('season',sort=True):
        mid,meet=pd.factorize(g.meeting,sort=False)
        m=len(meet)
        starts=rng.integers(0,m,(n,(m+width-1)//width))
        which=((starts[:,:,None]+np.arange(width))%m).reshape(n,-1)[:,:m]
        freq=np.zeros((n,m))
        np.add.at(freq,(np.arange(n)[:,None],which),1)
        w[:,g.index]=freq[:,mid]
    return w/w.sum(axis=1)[:,None]


def analyze(games,folder,cols=NAMES,seed=20261213,n=N):
    labels,mat=contrasts()
    if 'joint' not in cols:
        take=[i for i,row in enumerate(labels) if row[0]!='added']
        labels,mat=[labels[i] for i in take],mat[take,:-1]
    rng=np.random.default_rng(seed)
    results,tests,annual,sim,detail=[],[],[],{},[]
    for s in SERIES:
        tab=games.loc[games.series==s].pivot(index=['season','round','meeting'],columns='condition',values=list(METRICS)).sort_index()
        assert tab.notna().all().all()
        w=weights(tab.index,rng,3,n)
        w1=weights(tab.index,rng,1,n)
        years=tab.index.get_level_values('season').to_numpy()
        for m in METRICS:
            a=tab[m][cols].to_numpy()
            assert (a[:,0]>0).all()
            est=a.mean(0)
            raw=mat@est
            pct=100*raw/est[0]
            def draw(frac):
                b=frac@a
                return (b@mat.T)*100/b[:,[0]]
            boot=draw(w)
            sim[s,m]=[pct,boot]
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            altlo,althi=np.quantile(draw(w1),[.025,.975],axis=0)
            year_effects=[]
            for y in sorted(set(years)):
                for period,keep in [('only',years==y),('exclude',years!=y)]:
                    avg=a[keep].mean(0)
                    relative=100*(mat@avg)/avg[0]
                    if period=='exclude':
                        year_effects.append(relative)
                    for i,(kind,c) in enumerate(labels):
                        annual.append((s,m,kind,c,period,y,relative[i]))
            for j,c in enumerate(cols):
                detail.append((s,m,c,est[j],100*(est[j]/est[0]-1)))
            for i,(kind,c) in enumerate(labels):
                gap=abs(pct[i])
                p=(1+np.count_nonzero(abs(boot[:,i]-pct[i])>=gap))/(n+1)
                v=np.array(year_effects)[:,i]
                results.append(dict(series=s,metric=m,kind=kind,term=c,full=est[0],delta=raw[i],pct=pct[i],
                    low=lo[i],high=hi[i],p=p,week_lo=altlo[i],week_hi=althi[i],
                    leave_min=v.min(),leave_max=v.max()))
    for m in METRICS:
        est=np.stack([sim[s,m][0] for s in SERIES])
        sample=np.stack([sim[s,m][1] for s in SERIES])
        centered=sample-est[:,None,:]
        for i,(kind,c) in enumerate(labels):
            gap=np.ptp(est[:,i])
            p=(1+np.count_nonzero(np.ptp(centered[:,:,i],axis=0)>=gap))/(n+1)
            tests.append(dict(metric=m,kind=kind,term=c,spread=gap,p=p))
    for what,records in [('effects',results),('tests',tests)]:
        t=pd.DataFrame(records)
        t['family']=np.where(t.kind.isin(['single','excess','added']),'main','descriptive')
        t['holm']=t.groupby('family').p.transform(holm)
        t.to_csv(folder/(what+'.csv'),index=False)
    pd.DataFrame(annual,columns=['series','metric','kind','term','period','year','pct']).to_csv(folder/'year_checks.csv',index=False)
    pd.DataFrame(detail,columns=['series','metric','condition','loss','pct']).to_csv(folder/'losses.csv',index=False)
    print(t[t.holm<.05].round(5).to_string(index=False))


def reference_scores():
    from research_run import load
    from review_metrics import RACE_KEY,ENTRY_KEY
    pred=pd.read_csv(BASE/'full'/'predictions.csv',dtype={'driver_id':str})
    x=load('fields',OUT).query('season>=2022')
    pred=pred.merge(x[ENTRY_KEY+['raw_pts','size']],on=ENTRY_KEY,validate='one_to_one')
    frame=pd.DataFrame(dict(mae_full=abs(pred.points-pred.predicted_points),mae_recent=abs(pred.points-pred.raw_pts),
       mae_zero=pred.points.abs(),brier_full=(pred.podium-pred.probability)**2,
       brier_equal=(pred.podium-3/pred['size'])**2,mean_points=pred.points))
    table=pd.concat([pred[RACE_KEY],frame],axis=1).groupby(RACE_KEY).mean()
    table.groupby(level=0).mean().to_csv(OUT/'baselines.csv')
    pred['decile']=pd.cut(pred.probability,[0,.025,.05,.1,.2,.4,.6,.8,1],include_lowest=True)
    pred.groupby(['series','decile'],observed=True).agg(n=('points','size'),mean_p=('probability','mean'),
        observed=('podium','mean')).to_csv(OUT/'calibration.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        analyze(pd.read_csv(BASE/'race_metrics.csv'),OUT)
        reference_scores()
