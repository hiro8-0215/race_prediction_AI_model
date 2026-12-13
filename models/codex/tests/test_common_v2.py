import unittest

import numpy as np
import pandas as pd

from common_form import State
from common_v2 import adjusted, mix_podium, predict_v2, rank_field
from train_common_v2 import RANKS, choose


class CommonV2Test(unittest.TestCase):
    def test_half_life_and_prior(self):
        state = State()
        row = pd.Series(dict(driver_id="a", course_type="road", surface="tarmac",
                             cutoff_date=pd.Timestamp("2025-06-30")))
        state.drivers["a"].append((row.cutoff_date-pd.Timedelta(days=180), 2025,
                                   "X","road","tarmac",.8,.8,1.))
        result = state.surface_variants(row,(180,365))
        self.assertAlmostEqual(result[0],(3*.58+.5)/3.5)
        self.assertGreater(result[1],result[0])
        data = pd.DataFrame({"surface_pts":[1.],"rel_surface_pts":[0.],
                             "surface_pts_180":[.2],"rel_surface_pts_180":[.4]})
        self.assertEqual(rank_field(data,180).surface_pts.iloc[0],.2)
        self.assertEqual(rank_field(data,0).surface_pts.iloc[0],1.)

    def test_probability_mass_and_correction_limits(self):
        p = mix_podium(np.array([1.,1.,.7,.3]),np.full(4,.75),.2)
        self.assertAlmostEqual(p.sum(),3.)
        self.assertTrue(((p>=0)&(p<=1)).all())
        np.testing.assert_allclose(adjusted([0.,1.,13.],[-9.,2.,8.],.25),[0.,1.5,14.])
        np.testing.assert_allclose(adjusted([1.,10.],[3.,-10.],0.),[1.,10.])
        with self.assertRaises(ValueError):
            mix_podium(p,p,2.)

    def test_selection_ignores_results_on_or_after_cutoff(self):
        frame = pd.DataFrame(dict(series="f1",season=2025,round=[1]*4+[2]*4,
            driver_id=list("abcd")*2, base_points=1.,points=[2.]*4+[10.]*4,
            event_date=pd.to_datetime(["2025-12-01"]*4+["2025-12-05"]*4),
            podium=[True,True,True,False]*2))
        for key in RANKS:
            frame[key] = .75
        for key, value in [("c0.0",1.),("c0.25",1.5),("c0.5",3.)]:
            frame[key] = value
        policy, _, _ = choose(frame,pd.Timestamp("2025-12-05"))
        self.assertEqual(policy["selection_races"],1)
        self.assertEqual(policy["correction_weight"],.25)

    def test_enforce_model_and_time_boundaries(self):
        data = pd.DataFrame(dict(season=[2026],cutoff_date=pd.to_datetime(["2025-12-05"])))
        with self.assertRaisesRegex(ValueError,"common_v2"):
            predict_v2({},data,None)
        bundle = dict(version="common_v2",trained_before=2026,last_result=pd.Timestamp("2025-12-05"))
        with self.assertRaisesRegex(ValueError,"cutoff"):
            predict_v2(bundle,data,None)
