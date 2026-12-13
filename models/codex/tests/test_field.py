import unittest
import numpy as np
import pandas as pd

import field_data as f
from field_geometry import measure,heights
from field_times import sec


class FieldTests(unittest.TestCase):
    def test_shapes(self):
        box=np.array([[0,0],[600,0],[600,300],[0,300]])
        length,turns,line = measure(box,True)
        self.assertEqual(turns,4)
        self.assertAlmostEqual(length,1800)
        self.assertTrue(500<line<=600)
        self.assertEqual(measure(box[::-1],True)[1],4)
        self.assertEqual(measure(box[:2],False)[1],0)

    def test_grade(self):
        a=np.array([[0,0],[500,0]])
        self.assertTrue(np.isnan(heights(a,np.zeros(2))[0]))
        self.assertAlmostEqual(heights(a,np.array([1.,26.]))[1],5.)

    def test_time(self):
        self.assertAlmostEqual(sec('1:02:03.4'),3723.4)
        self.assertAlmostEqual(sec('+30.5'),30.5)
        self.assertTrue(np.isnan(sec('+1 Lap')))

    def test_schema(self):
        self.assertEqual(f.schema('previous'),f.base.schema('full'))
        for case in f.CONDITIONS:
            r,p=f.schema(case)
            self.assertTrue(set(r)<=set(p))
            for col,deps in f.DEP.items():
                self.assertEqual(col in p,not deps.intersection(f.CONDITIONS[case]))
        self.assertNotIn('team_shift',f.schema('team_time')[1])

    def test_temporal_boundary(self):
        h=pd.DataFrame(dict(series='f1',season=2023,round=[1,2,3],driver_id='d',
             vehicle_generation='A',team='team',brand='ford',vehicle_make='ford',finish=1.,
             event_date=pd.to_datetime(['2023-03-01','2023-03-03','2023-03-04']),pace_gap=[.5,.4,.2]))
        ctx=h[['series','season','round']].assign(density=3.,straight=800.)
        target=h.iloc[[2]].reset_index(drop=True).assign(cutoff_date=pd.Timestamp('2023-03-03'))
        h=pd.concat([h,h.assign(driver_id='second',team='other',finish=2.),
                     h.assign(driver_id='third',team='third',finish=3.)],ignore_index=True)
        a=f.features(target,h,ctx)
        self.assertAlmostEqual(a.team_pace.item(),.125)
        h.loc[h['round']>=2,'pace_gap']=100
        pd.testing.assert_frame_equal(f.features(target,h,ctx),a)

    def test_shift_support(self):
        self.assertEqual(f.shift([('a',1.)]*2+[('b',0.)]*4,'b','a'),(0.,0))
        self.assertEqual(f.shift([('a',1.)]*3+[('b',0.)]*3,'b','a'),(-.5,1))
