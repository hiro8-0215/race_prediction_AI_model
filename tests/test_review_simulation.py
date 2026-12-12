import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal

from nascar_race import cup_points, sample_cup_race
from published_inputs import event_revisions, load_publications, roster_at
from train_models import fold_settings, residual_scales


class SimulationTest(unittest.TestCase):
    def test_cup_finish_points_stage_points_fastest_lap_and_eligibility(self):
        finish = np.array([1, 2, 3, 36, 0])
        stages = np.array([[2, 1, 3, 11, 0], [1, 2, 3, 10, 0]])
        eligible = np.array([True, True, False, True, False])
        fastest = np.array([False, True, False, False, False])
        result_2024 = cup_points(2024, finish, stages, eligible=eligible, fastest=fastest)
        assert_array_equal(result_2024.points, [59, 54, 0, 2, 0])
        assert_array_equal(result_2024.playoff_bonus, [6, 1, 0, 0, 0])
        result_2025_final = cup_points(2025, finish, stages, eligible=eligible, fastest=fastest,
                                       finalists=np.array([True, False, False, False, False]))
        assert_array_equal(result_2025_final.points, [40, 55, 0, 2, 0])
        result_2026 = cup_points(2026, finish, stages, eligible=eligible, fastest=fastest)
        assert_array_equal(result_2026.points, [74, 55, 0, 2, 0])
        assert_array_equal(result_2026.playoff_bonus, np.zeros(5))

    def test_sampled_cup_races_score_each_finishing_order(self):
        present = np.ones((100, 20), dtype=bool)
        samples = sample_cup_race(2026, 10, "A Cup race", np.linspace(-1, 1, 20), np.linspace(-1, 1, 20),
                                  present, present[0], np.random.default_rng(9))
        assert_array_equal(np.sort(samples.finishes, axis=1), np.broadcast_to(np.arange(1, 21), present.shape))
        # Two ten-to-one paying stages plus one fastest-lap point.
        result_points = sum(37 - np.arange(1, 21)) + 19 + 2 * 55 + 1
        assert_array_equal(samples.points.sum(axis=1), np.full(100, result_points))

    def test_as_of_rule_and_roster_are_hidden_before_publication(self):
        ledger = load_publications()
        field = pd.DataFrame({"series": ["formula_e", "formula_e"], "season": [2026, 2026], "round": [6, 6],
                              "cutoff_date": pd.to_datetime(["2026-03-05", "2026-03-06"]),
                              "pit_boost": [np.nan, np.nan]})
        available = event_revisions(field, ledger)
        self.assertTrue(pd.isna(available.pit_boost.iloc[0]))
        self.assertEqual(available.pit_boost.iloc[1], 1)
        self.assertIsNone(roster_at(ledger, "formula_e", 2025, 13, "2025-07-02"))
        roster = roster_at(ledger, "formula_e", 2025, 13, "2025-07-04")
        self.assertEqual(roster["rows"][0]["driver_id"], "felipe-drugovich")

    def test_warmup_uses_no_fitted_residuals(self):
        weights, anchor = fold_settings([])
        self.assertEqual(weights, (0.5, 0.5))
        self.assertEqual(len(anchor), 2)
        with self.assertRaisesRegex(ValueError, "out-of-fold"):
            residual_scales([])
        sample = pd.DataFrame({"points": [2.0, 6.0], "recent_form_pts": [0.0, 6.0]})
        self.assertAlmostEqual(residual_scales([sample])["recent_form"], np.sqrt(2.0))
