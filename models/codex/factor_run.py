"""Full factorial with the locked common estimator. Run from models/codex."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from threadpoolctl import threadpool_limits
import factor_design as fd
import research_run
import research_stats as stats


def worker(case):
    with threadpool_limits(limits=1):
        return research_run.train(case,True,study=fd)


def verify():
    root=fd.OUT/'no_sampling'
    for item in ['predictions','trajectories','seasons']:
        old=pd.read_csv(fd.fd.OUT/'no_sampling'/'full'/(item+'.csv'))
        same=pd.read_csv(root/'full'/(item+'.csv'))
        pd.testing.assert_frame_equal(old,same,rtol=0,atol=1e-9)
    games,end=stats.load_tables(root,fd.CONDITIONS)
    stats.means(games,stats.METRICS,['series','season']).to_csv(fd.OUT/'annual.csv',index=False)
    stats.means(end,stats.SEASON,['series']).to_csv(fd.OUT/'season.csv',index=False)
    print('verified',games.shape,end.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not args.resume:
        fd.prepare()
    jobs=[case for case in fd.CONDITIONS if not args.resume or
          not (fd.OUT/'no_sampling'/case/'audit.csv').is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case in pool.map(worker,jobs):
            print(case,'complete',flush=True)
    verify()
