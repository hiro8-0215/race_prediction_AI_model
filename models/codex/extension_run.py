"""Second study. Previous-only is independently refitted as a replication check."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import pandas as pd
from threadpoolctl import threadpool_limits

import extension_data as ex
import research_run
import research_stats as st


def work(job):
    case,deterministic = job
    with threadpool_limits(limits=1):
        return research_run.train(case,deterministic,study=ex)


def stats(deterministic):
    rel = 'no_sampling' if deterministic else '.'
    root = ex.OUT/rel
    for file in ['predictions.csv','seasons.csv','trajectories.csv']:
        old = pd.read_csv(ex.original.OUT/rel/'full'/file)
        replica = pd.read_csv(root/'previous'/file)
        pd.testing.assert_frame_equal(old,replica,atol=1e-9,rtol=0)
    games,end = st.load_tables(root,ex.CONDITIONS)
    st.means(games,st.METRICS,['series','season']).to_csv(root/'annual.csv',index=False)
    st.means(end,st.SEASON,['series']).to_csv(root/'season_effects.csv',index=False)
    st.inference(games,root,ex.CONDITIONS,ex.PRIMARY)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--stats-only',action='store_true')
    parser.add_argument('--cached',action='store_true')
    args = parser.parse_args()
    if not args.stats_only:
        if not args.cached:
            ex.prepare()
        jobs = [(case,mode) for mode in (True,False) for case in ex.CONDITIONS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for case in pool.map(work,jobs):
                print(case,'complete',flush=True)
    with threadpool_limits(limits=1):
        for mode in (True,False):
            stats(mode)
