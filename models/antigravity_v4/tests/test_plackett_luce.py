import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from plackett_luce import (
    _prepare_races,
    fit_plackett_luce,
    fit_pooled_series_pl,
    fit_shared_pl,
    pl_nll_and_grad,
    pl_predict,
)


class PlackettLuceTest(unittest.TestCase):
    def test_exact_analytical_gradient_with_dnf_censoring(self):
        rng = np.random.default_rng(123)
        rows = []
        for r in range(1, 5):
            for i in range(6):
                # Include DNF (NaN) for the last entrant in odd races
                fin = np.nan if (r % 2 == 1 and i == 5) else float(i + 1)
                rows.append({"series": "f1", "season": 2024, "round": r, "driver_id": f"d{i}", "finish": fin, "points": max(0, 10 - i * 2)})
        frame = pd.DataFrame(rows)
        X = rng.standard_normal((len(frame), 4))
        races = _prepare_races(frame)
        w0 = rng.standard_normal(4) * 0.3

        err = check_grad(
            lambda w: pl_nll_and_grad(w, X, races, l2=12.5)[0],
            lambda w: pl_nll_and_grad(w, X, races, l2=12.5)[1],
            w0,
        )
        self.assertLess(err, 1e-6)

        prior_mean = np.array([1.0, 0.0, 0.0, 0.0])
        prior_l2 = np.array([5.0, 40.0, 40.0, 40.0])
        err_prior = check_grad(
            lambda w: pl_nll_and_grad(w, X, races, prior_mean=prior_mean, prior_l2=prior_l2)[0],
            lambda w: pl_nll_and_grad(w, X, races, prior_mean=prior_mean, prior_l2=prior_l2)[1],
            w0,
        )
        grad_norm = np.linalg.norm(pl_nll_and_grad(w0, X, races, prior_mean=prior_mean, prior_l2=prior_l2)[1])
        self.assertLess(err_prior / max(grad_norm, 1.0), 1e-6)

    def test_unified_probabilities_sum_to_three_and_pooled_fit_runs(self):
        rng = np.random.default_rng(7)
        records = []
        for series in ("f1", "wrc"):
            for r in range(1, 15):
                skills = rng.standard_normal(8)
                order = np.argsort(-(skills + rng.gumbel(size=8)))
                ranks = np.empty(8, dtype=int)
                ranks[order] = np.arange(1, 9)
                for i in range(8):
                    records.append({
                        "series": series, "season": 2024, "round": r, "driver_id": f"{series}_{i}",
                        "finish": float(ranks[i]), "points": float(max(0, 25 - (ranks[i] - 1) * 4)),
                        "rel_a": skills[i], "rel_b": skills[i] * 0.5 + rng.normal(0, 0.2),
                    })
        df = pd.DataFrame(records)
        shared = fit_shared_pl(df, ["rel_a", "rel_b"], l2=10.0)
        f1_df = df[df.series.eq("f1")].copy()
        single = fit_plackett_luce(f1_df, ["rel_a", "rel_b"], l2=10.0)
        pooled = fit_pooled_series_pl(f1_df, shared, l2_scale=5.0, l2_delta=20.0)
        for model in (single, pooled):
            p, pts = pl_predict(model, f1_df, n_samples=1000)
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertTrue((pts >= 0).all())
            sums = pd.Series(p).groupby(f1_df["round"].to_numpy()).sum()
            np.testing.assert_allclose(sums, 3.0, atol=1e-12)
            # Stronger skill should have higher predicted podium probability on average
            self.assertGreater(np.corrcoef(f1_df["rel_a"], p)[0, 1], 0.7)

    def test_p1_ranking_metrics_and_p5_preprocessor(self):
        from model_training import LOW_CARD_CATEGORIES, make_preprocessor
        from review_metrics import event_scores, paired_events

        frame = pd.DataFrame({
            "series": ["f1"] * 6,
            "season": [2024] * 6,
            "round": [1] * 6,
            "driver_id": [f"d{i}" for i in range(6)],
            "finish": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
            "podium": [True, True, True, False, False, False],
            "points": [25.0, 18.0, 15.0, 12.0, 10.0, 0.0],
            "probability": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1],
            "predicted_points": [24.0, 17.0, 14.0, 11.0, 9.0, 1.0],
            "team": [f"t{i}" for i in range(6)],
            "circuit": ["monza"] * 6,
            "course_type": ["permanent", "street"] * 3,
            "recent_quality": [0.9, 0.8, 0.7, 0.5, 0.4, 0.2],
        })
        scores = event_scores(frame)
        self.assertAlmostEqual(float(scores["spearman"].iloc[0]), 1.0, places=6)
        self.assertAlmostEqual(float(scores["ndcg3"].iloc[0]), 1.0, places=6)
        self.assertTrue(np.isfinite(scores["log_loss"].iloc[0]))

        # Verify paired_events syncs missing finish column cleanly
        no_finish = frame.drop(columns=["finish"]).assign(probability=[0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        cmp = paired_events(no_finish, frame, repetitions=200).set_index("metric")
        self.assertGreater(cmp.loc["spearman", "difference"], 1.5)
        self.assertGreater(cmp.loc["ndcg3", "difference"], 0.9)

        # Verify P5 excludes high-cardinality IDs from OneHotEncoder
        prep = make_preprocessor(frame, "lightgbm")
        cat_cols = prep.transformers[0][2]
        self.assertTrue(set(cat_cols).issubset(set(LOW_CARD_CATEGORIES)))
        self.assertNotIn("driver_id", cat_cols)
        self.assertNotIn("team", cat_cols)
        self.assertNotIn("circuit", cat_cols)


if __name__ == "__main__":
    unittest.main()
