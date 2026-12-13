"""Pooled refits. Primary run avoids changing sampled columns under ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
import pandas as pd
import field_data as study
from research_run import train
import research_stats as stats

ALT = ('full','geometry','bends','line')


def train_one(item):
    case,alt=item
    with threadpool_limits(limits=1):
        cfg=SimpleNamespace(OUT=study.OUT/'threshold3' if alt else study.OUT,mask=study.mask,
                            schema=study.schema,CONDITIONS=study.CONDITIONS)
        return train(case,True,study=cfg)


def analyze(alt):
    folder=(study.OUT/'threshold3' if alt else study.OUT)/'no_sampling'
    conditions=ALT if alt else study.CONDITIONS
    if not alt:
        for name in ['predictions.csv','trajectories.csv','seasons.csv']:
            old=pd.read_csv(study.base.OUT/'no_sampling'/'full'/name)
            new=pd.read_csv(folder/'previous'/name)
            pd.testing.assert_frame_equal(old,new,atol=1e-9,rtol=0)
    games,end=stats.load_tables(folder,conditions)
    stats.means(games,stats.METRICS,['series','season']).to_csv(folder/'annual.csv',index=False)
    stats.means(end,stats.SEASON,['series']).to_csv(folder/'season_effects.csv',index=False)
    stats.inference(games,folder,conditions,study.PRIMARY if not alt else ALT)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--cached',action='store_true')
    p.add_argument('--stats-only',action='store_true')
    args=p.parse_args()
    for alt in [False,True]:
        if not args.stats_only:
            if not args.cached or alt:
                study.prepare(alt)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                print(list(pool.map(train_one,[(c,alt) for c in (ALT if alt else study.CONDITIONS)])))
        with threadpool_limits(limits=1):
            analyze(alt)
