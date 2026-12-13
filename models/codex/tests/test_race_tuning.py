import unittest

import numpy as np
import pandas as pd

from grid_review import pick_grid_probability
from model_training import add_wrc_form
from race_calibration import apply_calibration, fit_shrinkage, low_points


class RaceTuningTest(unittest.TestCase):
    def test_low_points_preserve_order_and_join_at_limit(self):
        values = np.array([0, 1, 2, 3, 4, 5, 17], dtype=float)
        np.testing.assert_allclose(low_points(values, 4), [0, 0.25, 1, 2.25, 4, 5, 17])

    def test_shrinkage_retains_each_field_order_and_three_slots(self):
        frame = pd.DataFrame(dict(series="f1", season=2025, round=[1] * 4 + [2] * 5,
                                  driver_id=list("abcdabcde"), podium_model="recent_form", points_model="test",
                                  probability=[1, 1, 0.9, 0.1, 0.8, 0.75, 0.7, 0.5, 0.25]))
        frame["base"] = frame.probability
        frame["uniform"] = 3 / frame.groupby("round").driver_id.transform("size")
        frame["podium"] = [True, True, False, True, False, True, True, False, True]
        weight = fit_shrinkage(frame)
        self.assertTrue(0 < weight < 1)
        policy = dict(uniform_weight=weight, podium_reference="recent_form", points_reference="test",
                      low_points_limit=None)
        apply_calibration(frame, policy)
        np.testing.assert_allclose(frame.groupby("round").probability.sum(), 3)
        for _, field in frame.groupby("round"):
            np.testing.assert_array_equal(field.probability.rank(), field.base.rank())
        with self.assertRaisesRegex(ValueError, "does not match"):
            apply_calibration(frame, policy)

    def test_grid_candidate_must_improve_brier_against_both_references_and_keep_hits(self):
        rows = []
        for method, order_hit, order_brier_high, brier in (
            ("grid_logit", -0.01, -0.002, 0.060),
            ("grid_rank", -0.02, -0.002, 0.050),
            ("grid_blend", 0.00, 0.002, 0.055),
        ):
            rows.extend([
                ("grid_order", "top3_hit_rate", method, 0.60, order_hit, -0.03, 0.01),
                ("grid_order", "brier", method, brier, -0.02, -0.03, order_brier_high),
                ("prerace_selected", "top3_hit_rate", method, 0.60, 0.02, -0.01, 0.04),
                ("prerace_selected", "brier", method, brier, -0.02, -0.03, -0.001),
            ])
        rows.extend([
            ("prerace_selected", "top3_hit_rate", "grid_order", 0.61, 0.03, 0.01, 0.05),
            ("prerace_selected", "brier", "grid_order", 0.08, -0.01, -0.02, -0.005),
        ])
        columns = ["reference", "metric", "method", "after", "difference", "ci95_low", "ci95_high"]
        table = pd.DataFrame(rows, columns=columns)
        self.assertEqual(pick_grid_probability(table), "grid_logit")
        self.assertEqual(pick_grid_probability(table[table.method.ne("grid_logit")]), "grid_order")

    def test_wrc_form_uses_elapsed_days_and_start_order_with_missing_history(self):
        cutoff = pd.Timestamp("2026-02-01")
        previous = pd.DataFrame({"driver_id": ["a", "a"],
                                 "event_date": [cutoff - pd.Timedelta(days=241), cutoff - pd.Timedelta(days=1)],
                                 "points": [0, 16], "podium": [False, True], "quality": [0.2, 1.0]})
        entries = pd.DataFrame({"season": 2026, "round": 1, "driver_id": ["a", "b"], "recent_points": [8, 2],
                                "recent_quality": [0.6, 0.4], "opponent_quality": 0.5, "team_points": [6, 4]})
        add_wrc_form(entries, previous, cutoff)
        first_weight = 2 ** (-1.25)
        self.assertAlmostEqual(entries.exp_points.iloc[0], 16 / (1 + first_weight))
        self.assertTrue(pd.isna(entries.exp_points.iloc[1]))
        self.assertEqual(entries.field_points_edge.tolist(), [3, -3])
        self.assertEqual(entries.team_points_edge.tolist(), [2, -2])
