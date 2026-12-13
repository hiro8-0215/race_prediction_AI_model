import unittest

import numpy as np
import pandas as pd

from research_data import (ALL, CONDITIONS, FIELDS, design, mask, schema, season_plan)
from research_stats import event_metrics, holm


class StudyTest(unittest.TestCase):
    def setUp(self):
        frames=[]
        for i in range(1,7):
            date=pd.Timestamp("2023-01-01")+pd.Timedelta(days=7*i)
            frames.append(pd.DataFrame(dict(series="f1",season=2023,round=i,meeting=str(i),
                event_date=date,cutoff_date=date-pd.Timedelta(days=1),driver_id=list("abcd"),driver=list("ABCD"),
                team=["red","blue","blue","red"],circuit="x"+str(i%2),surface="tarmac",course_type="street",
                vehicle_generation="current",scoring_format="base",has_sprint=0.,vehicle_model="c",
                vehicle_make="a",finish=[1.,2.,3.,4.],points=[25.,18.,15.,2.],podium=[True]*3+[False])))
        self.frame=pd.concat(frames,ignore_index=True)

    def test_omit_ancestor_information(self):
        data=self.frame
        target=data[data["round"]==6]
        standard=design(target,data)
        for case in ("venue","team","vehicle","rules","driver","people"):
            modified=data.copy()
            for group in CONDITIONS[case]:
                for c in FIELDS[group]:
                    if c=="driver_id":
                        modified.loc[modified["round"]<6,c]=list("badc")*5
                    else:
                        modified.loc[modified["round"]<6,c]="swapped"
            changed=design(target,modified)
            cols=[k for k in schema(case)[1] if k in ALL]+["raw_pts","raw_team","raw_long"]
            pd.testing.assert_frame_equal(mask(standard,case)[cols],mask(changed,case)[cols])

    def test_cutoff_excludes_future_and_same_day(self):
        data=self.frame
        d=data[data["round"]==5]
        altered=data.copy()
        altered.loc[altered["round"]>=5,"points"]=99.
        altered.loc[altered["round"]==5,"event_date"]=d.cutoff_date
        pd.testing.assert_frame_equal(design(d,data)[ALL],design(d,altered)[ALL])
        plan=season_plan(data)
        future=data.copy()
        future.loc[future["round"]>3,"driver_id"]="new"
        future.loc[future["round"]>3,"points"]=700
        pd.testing.assert_frame_equal(plan,season_plan(future))

    def test_tie_and_holm(self):
        d=self.frame.assign(probability=.75,predicted_points=11.)
        self.assertTrue(event_metrics(d).hit.eq(.75).all())
        np.testing.assert_allclose(holm([.02,.001,.04]),[.04,.003,.04])
        self.assertEqual(schema("people")[0],[])
