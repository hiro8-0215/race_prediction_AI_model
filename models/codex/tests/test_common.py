import itertools
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from common_form import FEATURES, build_features
from common_model import marginals, objective, predict_common, risk_sets
from train_common import earlier


class CommonTest(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(dict(
            series="f1", season=2025, round=1, event_date=pd.Timestamp("2025-12-07"),
            cutoff_date=pd.Timestamp("2025-12-05"), driver_id=list("abcd"), team=["1", "1", "2", "2"],
            circuit="105", course_type="street", surface="tarmac", has_sprint=0,
            points=[25., 18., 15., 0.], finish=[1., 2., 3., np.nan], podium=[True]*3 + [False]))

    def test_marginals_by_enumeration(self):
        s = np.array([-1.8, .4, 1., -.5, 0.])
        w = np.exp(s)
        expected = np.zeros_like(s)
        for a, b, c in itertools.permutations(range(len(s)), 3):
            p = w[a]/w.sum() * w[b]/(w.sum()-w[a]) * w[c]/(w.sum()-w[a]-w[b])
            expected[[a, b, c]] += p
        np.testing.assert_allclose(marginals(s), expected, atol=1e-12)
        np.testing.assert_allclose(marginals(np.zeros(3)), 1.)
        np.testing.assert_allclose(marginals(np.zeros(40)), .075)

    def test_censored_gradient(self):
        sample = pd.concat([self.history, self.history.iloc[:3].assign(round=2)])
        _, sets = risk_sets(sample, 8)
        self.assertEqual(sets[2][0, -1], 1.)
        self.assertEqual(sets[3][0, -1], 0.)
        x = np.random.default_rng(42).normal(size=(7, 5))
        diff = check_grad(lambda b: objective(b, x, sets, 2.)[0],
                          lambda b: objective(b, x, sets, 2.)[1], np.ones(5))
        self.assertLess(diff, 1e-5)

    def test_cutoff_day_and_season_overlap(self):
        self.assertTrue(earlier(self.history, 2026, pd.Timestamp("2025-12-05")).empty)
        future = self.history.assign(season=2026, cutoff_date=pd.Timestamp("2025-12-07 17:00"))
        a = build_features(future, self.history)
        b = build_features(future.assign(points=-123., finish=1.), self.history.assign(points=555.))
        pd.testing.assert_frame_equal(a[list(FEATURES)], b[list(FEATURES)])
        self.assertEqual(a.experience.sum(), 0.)
        next_day = future.assign(cutoff_date=pd.Timestamp("2025-12-08"))
        c = build_features(next_day, self.history)
        self.assertGreater(c.experience.min(), 0.)
        d = build_features(next_day.assign(team=next_day.team.astype(int), circuit=105), self.history)
        pd.testing.assert_frame_equal(c[list(FEATURES)], d[list(FEATURES)])

    def test_reject_in_sample_bundle(self):
        bundle = dict(trained_before=2026, last_result=pd.Timestamp("2025-12-06"))
        for rows in (self.history, self.history.assign(season=2026)):
            with self.assertRaisesRegex(ValueError, "cutoff"):
                predict_common(bundle, rows, self.history)
