import unittest

import numpy as np
from numpy.testing import assert_array_equal

from published_inputs import load_publications
from race_model import read_results
from season_projection import championship, championship_publications, matrix, simulation

from project_paths import DATA


class NascarPublishedStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = read_results(DATA / "races.csv")
        cls.data = data[data.series.eq("nascar") & data.season.eq(2026)]
        cls.drivers = sorted(cls.data.driver_id.unique())
        cls.publications = load_publications()

    def test_round_26_official_reset_is_simulation_opening_state(self):
        rounds = list(range(1, 27))
        cutoff = "2026-08-29T23:31:00-04:00"
        state = championship_publications("nascar", 2026, rounds, self.drivers, cutoff, self.publications)
        seed_order = ["1361", "4023", "4065", "4368", "4228", "4153", "4030", "4062",
                      "3859", "3989", "4113", "4326", "4184", "4025", "4180", "4070"]
        seed_positions = [self.drivers.index(key) for key in seed_order]
        self.assertEqual(state["official_seeds"], seed_positions)
        known = self.data[self.data["round"].le(26)]
        field = known[known["round"].eq(26)][["driver_id", "round"]].assign(
            round=27, predicted_points=10.0, probability=0.075, participation=1.0)
        sampled = simulation("nascar", 2026, known, field, [27], self.drivers, 8,
                             origin=cutoff, publications=self.publications, trials=3)
        assert_array_equal(sampled["initial_championship_points"][0, seed_positions],
                           [2100, 2075, 2065, 2060, 2055, 2050, 2045, 2040,
                            2035, 2030, 2025, 2020, 2015, 2010, 2005, 2000])
        assert_array_equal(sampled["initial_championship_rank"][0, seed_positions], np.arange(1, 17))

    def test_penalty_transitions_once_across_publication_and_updated_snapshot(self):
        rounds = list(range(1, 36))
        earned = matrix(self.data, rounds, self.drivers, "points")
        finish = matrix(self.data, rounds, self.drivers, "finish").astype(int)
        bonus = matrix(self.data, rounds, self.drivers, "playoff_bonus")

        def opening(cutoff, publications):
            inputs = championship_publications("nascar", 2026, rounds, self.drivers, cutoff, publications)
            totals, _ = championship("nascar", 2026, earned, finish, bonus, **inputs)
            return totals[-1, [self.drivers.index("4326"), self.drivers.index("4123")]]

        before = opening("2026-11-03T16:30:00-05:00", self.publications)
        after = opening("2026-11-03T16:51:00-05:00", self.publications)
        assert_array_equal(before, [2259, 652])
        assert_array_equal(after, [2234, 627])
        provisional = next(row for row in self.publications if row["id"] == "nascar-2026-r35-points-report")
        represented = ["nascar-2026-r35-hocevar", "nascar-2026-r35-berry"]
        corrected = {**provisional, "id": "test-updated-standings", "published": "2026-11-04T12:00:00-05:00",
                     "represented_penalties": represented,
                     "rows": [[driver, rank, points - (25 if driver in ("4326", "4123") else 0)]
                              for driver, rank, points in provisional["rows"]]}
        assert_array_equal(opening("2026-11-05", [*self.publications, corrected]), after)
