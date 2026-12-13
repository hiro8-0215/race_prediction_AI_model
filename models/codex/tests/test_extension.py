import unittest
import numpy as np
import pandas as pd
import extension_data as ex
from extension_sources import policy, lagged, TECH, RULE


class ExtensionTest(unittest.TestCase):
    def test_drop_boundaries(self):
        self.assertEqual(ex.schema('previous'),ex.original.schema('full'))
        self.assertEqual(ex.schema('people')[0],[])
        for case,omit in ex.CONDITIONS.items():
            r,p = ex.schema(case)
            self.assertTrue(set(r)<=set(p))
            self.assertEqual(len(p),len(set(p)))
            for col,deps in ex.DEPEND.items():
                self.assertEqual(col in p,not deps.intersection(omit))
        self.assertNotIn('team_premium',ex.schema('team')[1])
        self.assertNotIn('driver_premium',ex.schema('driver')[1])
        self.assertNotIn('team_premium',ex.schema('scale')[1])

    def test_prior_seasons_only(self):
        t = pd.DataFrame(dict(series=['f1']*4,season=[2020,2020,2021,2021],
                              circuit=['a','b','a','a'],unit_km=[2.,4.,10.,40.],
                              date=pd.to_datetime(['2020-01-03','2020-01-05','2021-01-03','2021-01-09'])))
        t['cutoff'] = t.date-pd.Timedelta(days=1)
        ctx = lagged(t)
        self.assertEqual(ctx.has_length.tolist(),[0,0,1,1])
        np.testing.assert_allclose(ctx.log_length_ratio,[0.,0.,np.log(2/3),np.log(2/3)])
        t.loc[2,'unit_km'] = 1.
        np.testing.assert_array_equal(ctx.log_length_ratio,lagged(t).log_length_ratio)

    def test_policy(self):
        for s in ('f1','wrc','nascar','formula_e'):
            for y in range(2019,2027):
                self.assertEqual(list(policy(s,y)),TECH+RULE)
        self.assertEqual(policy('wrc',2024)['intermediate_main'],1)
        self.assertEqual(policy('f1',2025)['fastest_lap'],0)
        self.assertEqual(policy('nascar',2026)['main_gap'],20)
        self.assertEqual(policy('formula_e',2025)['max_driven_wheels'],4)
        self.assertEqual(policy('formula_e',2021)['qualifying_max'],4)

    def test_embargo(self):
        fields = pd.DataFrame(dict(series='f1',season=2023,round=[1,2,3],
            driver_id='x',team='team',finish=[1.,1.,1.],points=[4.,9.,100.],
            event_date=pd.to_datetime(['2023-03-04','2023-03-06','2023-03-07'])))
        fields['cutoff_date'] = fields.event_date-pd.Timedelta(days=1)
        context=fields[['series','season','round']].assign(unit_km=2.,last_km=3.,has_length=1,
            log_length_ratio=.1,**policy('f1',2023))
        fields = pd.concat([fields,fields.assign(driver_id='y',finish=2.,team='z')],ignore_index=True)
        target=fields.iloc[[2]].reset_index(drop=True)
        a = ex.extra(target,fields,context)
        fields.loc[fields['round']>=2,['finish','points']] = [2.,0.]
        pd.testing.assert_frame_equal(a,ex.extra(target,fields,context))
        self.assertAlmostEqual(a.driver_premium.iloc[0],7/25/4)
