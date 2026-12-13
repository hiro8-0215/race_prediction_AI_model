import unittest
from itertools import permutations
import pandas as pd
import numpy as np
import factor_design as f
import factor_stats as st
import factor_controls as ctl
import factor_people as ppl


class FactorChecks(unittest.TestCase):
    def test_dependencies(self):
        self.assertEqual(len(set(f.CONDITIONS.values())),32)
        for c,removed in f.CONDITIONS.items():
            r,p=f.schema(c)
            self.assertLessEqual(set(r),set(p))
            for k,d in f.DEP.items():
                self.assertEqual(k in p,not set(removed)&d)
        self.assertFalse(f.schema(f.name(f.GROUPS))[0])
        self.assertNotIn('edge',f.schema('driver')[1])
        self.assertNotIn('team_shift',f.schema('vehicle')[1])
        self.assertNotIn('bend_skill',f.schema('venue')[1])
        self.assertNotIn('team_premium',f.schema('rules')[1])

    def test_anchor(self):
        x=pd.DataFrame([{k:1. for k in list(f.DEP)+f.CROSS}])
        a=f.mask(x,'driver_team')
        self.assertEqual(a[['raw_long','raw_team','raw_pts']].sum().sum(),0)
        self.assertNotIn('recent_podium',a)
        self.assertEqual(f.mask(x,'team').raw_pts.iloc[0],1.)
        self.assertFalse(set(a)&set(f.CROSS))
        self.assertFalse(set(ctl.NOMAKE)&set(ctl.mask(x,'dt_without_make')))
        self.assertTrue(set(ctl.NOMAKE)<=set(ctl.mask(x,'dt_without_specs')))

    def test_shapley(self):
        keys,m=st.contrasts()
        x=np.random.default_rng(22).normal(size=m.shape[1])
        vals=dict(zip(st.NAMES,x))
        for g in f.GROUPS:
            v=[]
            for p in permutations(f.GROUPS):
                k=p.index(g)
                v.append(vals[f.name(p[:k+1])]-vals[f.name(p[:k])])
            self.assertAlmostEqual(np.mean(v),m[keys.index(('shapley',g))]@x)
        self.assertAlmostEqual(m[keys.index(('excess','driver_team'))]@x,
                    vals['driver_team']-vals['team']-vals['driver']+vals['full'])

    def test_double_header(self):
        ix=pd.MultiIndex.from_arrays([[2022]*4+[2023]*2,range(6),list('aabcde')],
                                     names=['season','round','meeting'])
        w=st.weights(ix,np.random.default_rng(42),1,100)
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        self.assertTrue((w[:,4:].sum(1)>0).all())

    def test_cutoff(self):
        dates=pd.date_range('2025-01-01',periods=4)
        x=pd.DataFrame(dict(series='f1',season=2025,round=range(1,5),brand='A',team='X',
           event_date=dates,cutoff_date=dates-pd.Timedelta(days=1),route_known=1,
           long_line=[500,700,1200,600],turn_density=[1,2,3,4],make_pace=.2,pace_gap=[1.,2.,1.,1.]))
        z=x.copy()
        z.loc[2:,['team','pace_gap']]=['B',.1]
        pd.testing.assert_frame_equal(f.cross(x),f.cross(z))
        pd.testing.assert_frame_equal(ctl.fleet(x,x),ctl.fleet(x,z))
        self.assertEqual(f.cross(x).iloc[1].make_profile_depth,0)
        self.assertGreater(f.cross(x).iloc[3].make_profile_depth,0)

    def test_rebrand(self):
        x=pd.DataFrame(dict(series='f1',season=2025,driver_id='A',round=range(6),team=['renault']*3+['alpine']*3,
           event_date=pd.date_range('2025-01-01',periods=6),brand='X',peer_delta=.1,score=.3,points=0))
        x['org']=x.team.replace(ppl.ALIAS)
        for c in ('full','team','driver','vehicle','driver_team'):
            x[c+'_pred']=0
        self.assertTrue(ppl.moves(x).empty)
        self.assertEqual(len(ppl.moves(x,'team')),1)
        x.loc[3:,'org']='other'
        self.assertEqual(len(ppl.moves(x)),1)
        x.loc[4,'org']='temp'
        self.assertTrue(ppl.moves(x).empty)
