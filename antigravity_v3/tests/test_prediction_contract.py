import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from podium import reconcile_podium
from predict import read_future, verify_published_field
from published_inputs import load_publications
from race_model import ENTRY_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
F1_FIELD = ROOT / "output/improved/examples/f1_grid.csv"


class PredictionContractTest(unittest.TestCase):
    def test_reconcile_preserves_order_and_returns_one_for_three_entrants(self):
        frame = pd.DataFrame({"series": "f1", "season": 2026, "round": [1] * 4 + [2] * 3})
        original = np.array([0.1, 0.4, 0.2, 0.7, 0.2, 0.0, 0.6])
        actual = reconcile_podium(frame, original)
        np.testing.assert_allclose(pd.Series(actual).groupby(frame["round"]).sum(), [3, 3], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(np.argsort(actual[:4]), np.argsort(original[:4]))
        np.testing.assert_array_equal(actual[4:], np.ones(3))
        self.assertTrue(((0 <= actual) & (actual <= 1)).all())

    def test_both_cli_modes_reject_the_mixed_f1_field_and_conflicting_metadata(self):
        valid = pd.read_csv(F1_FIELD)
        self.assertEqual(len(valid), 22)
        cutoffs = valid.copy()
        cutoffs.loc[cutoffs.index % 2 == 0, "cutoff_date"] = "2026-03-07"
        fields = valid.copy()
        fields.loc[0, "circuit"] = "different_circuit"
        with tempfile.TemporaryDirectory() as folder:
            for expected, fixture in (("cutoff_date", cutoffs), ("circuit", fields)):
                path = Path(folder) / f"{expected}.csv"
                output = Path(folder) / "prediction.csv"
                fixture.to_csv(path, index=False)
                for mode in ("race", "race-grid"):
                    with self.subTest(mode=mode, field=expected):
                        result = subprocess.run(
                            [sys.executable, "predict.py", mode, str(path), "--output", str(output)],
                            cwd=ROOT, capture_output=True, text=True,
                        )
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertIn(f"Inconsistent race context for f1 2026 round 1: {expected}", result.stderr)
                        self.assertFalse(output.exists())

    def test_both_cli_modes_serve_the_valid_f1_field(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("race", "race-grid"):
                with self.subTest(mode=mode):
                    output = Path(folder) / f"{mode}.csv"
                    result = subprocess.run(
                        [sys.executable, "predict.py", mode, str(F1_FIELD), "--output", str(output),
                         "--grid-models", "output/improved/grid/validation_models"],
                        cwd=ROOT, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    frame = pd.read_csv(output)
                    self.assertEqual(len(frame), 22)
                    self.assertEqual(frame.predicted_top3.sum(), 3)
                    self.assertTrue(frame.probability.between(0, 1).all())
                    self.assertAlmostEqual(frame.probability.sum(), 3, places=12)

    def test_official_grid_is_visible_only_at_its_publication(self):
        frame = read_future(F1_FIELD, ENTRY_COLUMNS[:2])
        publications = load_publications()
        frame["cutoff_date"] = pd.Timestamp("2026-03-08T02:59:59")
        with self.assertRaisesRegex(ValueError, "No published grid"):
            verify_published_field(frame, publications, grid=True)
        frame["cutoff_date"] = pd.Timestamp("2026-03-08T03:00:00")
        certified = verify_published_field(frame, publications, grid=True)
        self.assertEqual(set(certified.grid_publication_id), {"f1-2026-r1-final-grid"})
        wrong = frame.copy()
        wrong.loc[0, "grid_position"] = 1
        with self.assertRaisesRegex(ValueError, "Input grid differs"):
            verify_published_field(wrong, publications, grid=True)
