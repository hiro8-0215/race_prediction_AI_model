"""Audits and paired comparisons. Keep descriptive team changes separate from inputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from field_data import history,OUT,base,CONDITIONS,DEP
from field_run import ALT
from review_metrics import RACE_KEY
from research_run import load
from research_stats import bootstrap,holm,N
from threadpoolctl import threadpool_limits


def transitions(df):
    rows=[]
    for s,group in df.groupby('series'):
        eras=group.groupby('season').vehicle_generation.first()
        for y,gen in eras.iloc[1:].items():
            if eras[y-1]==gen:
                continue
            before=group[group.season.eq(y-1)].groupby(['team','round']).pace_gap.median().dropna()
            after=group[group.season.eq(y)].groupby(['team','round']).pace_gap.median().dropna()
            for team in sorted(set(before.index.get_level_values(0))&set(after.index.get_level_values(0))):
                if team=='__unreported__':
                    continue
                a,b=before.loc[team].tail(6),after.loc[team].head(6)
                if min(len(a),len(b))>=3:
                    rows.append(dict(series=s,season=y,team=team,before=eras[y-1],after=gen,
                        n_before=len(a),n_after=len(b),prior=a.mean(),post=b.mean(),difference=b.mean()-a.mean()))
    pd.DataFrame(rows).to_csv(OUT/'team_changes.csv',index=False)


def verify():
    data=history()
    transitions(data)
    maps=pd.read_csv(OUT/'maps.csv')
    src=pd.read_csv(OUT/'routes.csv',parse_dates=['date','cutoff','last_date'])
    f1=data[data.series.eq('f1')].drop_duplicates(RACE_KEY).merge(maps,on=RACE_KEY)
    f1['listed']=np.rint(f1.turns_per_km*f1.course_length_km)
    f1['error']=f1.bends-f1.listed
    f1[RACE_KEY+['circuit','listed','bends','error','turns_per_km','density']].to_csv(OUT/'f1_reference.csv',index=False)
    check={'timed_rows':int(data.gap.count()),'timed_events':len(data[data.gap.notna()].drop_duplicates(RACE_KEY)),
           'geometry_events':int(src[src.season>=2022].density.count()),
           'f1_count_mae':float(f1.error.abs().mean()),'f1_count_bias':float(f1.error.mean()),
           'f1_density_correlation':float(f1.turns_per_km.corr(f1.density))}
    print(check)
    assert (src.last_date.isna()|(src.last_date<src.cutoff)).all()
    comp,stable=[],[]
    for alt,cases in [(False,CONDITIONS),(True,ALT)]:
        folder=OUT/'threshold3' if alt else OUT
        for name in ('fields','plans'):
            x=load(name,folder)
            pre=load(name,base.OUT)
            pd.testing.assert_frame_equal(x[pre.columns],pre,check_exact=True)
            assert np.isfinite(x[list(DEP)].values).all()
            if alt:
                main=load(name,OUT)
                common=[c for c in main if c not in ['turn_density','long_line','bend_skill','line_skill']]
                pd.testing.assert_frame_equal(x[common],main[common],check_exact=True)
        root=folder/'no_sampling'
        games=pd.read_csv(root/'race_metrics.csv').merge(src[RACE_KEY+['density']],on=RACE_KEY,validate='many_to_one')
        for case in cases:
            assert games[games.condition.eq(case)].n.sum()==11507
            assert len(pd.read_csv(root/case/'trajectories.csv'))==8547
        for s,g in games.groupby('series'):
            for m in ('points_mae','brier'):
                for c in ('geometry','bends','line'):
                    for sub,v in [('all',g),('available',g[g.density.notna()])]:
                        avg=v.groupby('condition')[m].mean()
                        yr=v.groupby(['condition','season'])[m].mean().unstack(0)
                        stable.append(dict(series=s,metric=m,condition=c,angle=3 if alt else 4,
                            sample=sub,races=int(v.condition.eq('full').sum()),change=100*(avg[c]/avg.full-1),
                            years_worse=int((yr[c]>yr.full).sum())))
            if not alt:
                mean,boot=bootstrap(g,np.random.default_rng(721+len(comp)))
                for m in ('points_mae','brier'):
                    v=100*(mean[m,'full']/mean[m,'previous']-1)
                    t=100*(boot[m,'full']/boot[m,'previous']-1)
                    lo,hi=np.quantile(t,[.025,.975])
                    p=(1+np.count_nonzero(abs(t-v)>=abs(v)))/(N+1)
                    comp.append(dict(series=s,metric=m,previous=mean[m,'previous'],new=mean[m,'full'],
                                     change=v,low=lo,high=hi,p=p))
    comparison=pd.DataFrame(comp)
    comparison['holm']=holm(comparison.p)
    comparison.to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(stable).to_csv(OUT/'stability.csv',index=False)
    check['sha256']={str(p):base.digest(p) for p in sorted([*OUT.glob('*.csv'),*OUT.glob('*.gz'),
        *Path('.').glob('field_*.py'),*OUT.glob('**/predictions.csv')])}
    (OUT/'checks.json').write_text(json.dumps(check,indent=2))
    print(comparison.round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify()
