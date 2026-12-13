"""Verify the ablation design and summarize stability across settings and years."""
import json
import pandas as pd
import numpy as np
import extension_data as ex
from research_run import load
from review_metrics import RACE_KEY
from race_model import SERIES
from research_stats import bootstrap, holm, N
from threadpoolctl import threadpool_limits


def run():
    root = ex.OUT
    src = pd.read_csv(root/'sources.csv',parse_dates=['last_date','cutoff'])
    assert (src.last_date.isna()|(src.last_date<src.cutoff)).all()
    checks = {}
    for name in ['fields','plans']:
        newer = load(name,root)
        old = load(name)
        pd.testing.assert_frame_equal(old,newer[old.columns],check_exact=True)
        pd.testing.assert_frame_equal(ex.mask(newer,'previous'),old,check_exact=True)
        for case in ex.CONDITIONS:
            masked = ex.mask(newer,case)
            used = set(ex.schema(case)[1])-set(ex.original.META)
            assert used<=set(masked.columns) and np.isfinite(masked[list(used)].values).all()
        checks[name] = len(newer)
    rows,robust = [],[]
    for setting,folder in [('all_columns',root/'no_sampling'),('sample_70',root)]:
        g = pd.read_csv(folder/'race_metrics.csv').merge(src[RACE_KEY+['has_length']],on=RACE_KEY,
                                                        validate='many_to_one')
        for c in ex.CONDITIONS:
            assert len(g[g.condition.eq(c)])==442
            assert g[g.condition.eq(c)].n.sum()==11507
            assert len(pd.read_csv(folder/c/'trajectories.csv'))==8547
        for file in ['predictions.csv','seasons.csv','trajectories.csv']:
            old = ex.original.OUT/('no_sampling' if setting=='all_columns' else '.')/'full'/file
            pd.testing.assert_frame_equal(pd.read_csv(old),pd.read_csv(folder/'previous'/file),
                                          atol=1e-9,rtol=0)
        effects = pd.read_csv(folder/'effects.csv').query("period=='all'")
        rng = np.random.default_rng(20261213)
        for s in SERIES:
            sub = g[g.series==s]
            estimate,dist = bootstrap(sub,rng)
            for metric in ['points_mae','brier']:
                for c in ex.PRIMARY+('venue','exposure','people'):
                    annual = sub.groupby(['season','condition'])[metric].mean().unstack()
                    rel = (annual[c]/annual.full-1)*100
                    leave = []
                    for y in annual.index:
                        t = sub[sub.season!=y].groupby('condition')[metric].mean()
                        leave.append(100*(t[c]/t.full-1))
                    t = sub[sub.has_length==1].groupby('condition')[metric].mean()
                    row = effects[(effects.condition==c)&(effects.series==s)&(effects.metric==metric)].iloc[0]
                    robust.append(dict(setting=setting,series=s,metric=metric,condition=c,
                        change=row.change,low=row.low,high=row.high,years_positive=(rel>0).sum(),
                        leave_min=min(leave),leave_max=max(leave),matched=100*(t[c]/t.full-1)))
                # Direct effect of adding all new inputs, with OLD in denominator.
                a,b = estimate[metric,'full'],estimate[metric,'previous']
                change = 100*(a/b-1)
                sample = 100*(dist[metric,'full']/dist[metric,'previous']-1)
                lo,hi = np.quantile(sample,[.025,.975])
                p = (1+np.count_nonzero(abs(sample-change)>=abs(change)))/(N+1)
                rows.append(dict(setting=setting,series=s,metric=metric,previous=b,extended=a,
                                 delta=a-b,change=change,low=lo,high=hi,p=p))
    comp = pd.DataFrame(rows)
    comp['holm'] = comp.groupby('setting').p.transform(holm)
    comp.to_csv(root/'comparison.csv',index=False)
    pd.DataFrame(robust).to_csv(root/'stability.csv',index=False)
    checks.update(conditions=len(ex.CONDITIONS),settings=2,prior_reproduced=True,n_boot=N,
                  fingerprints={p.name:ex.digest(p) for p in root.glob('*.csv')})
    (root/'checks.json').write_text(json.dumps(checks,indent=2))
    print(comp.round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
