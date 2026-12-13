import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import pandas as pd

from prospective import digest, score

from project_paths import DATA


class ProspectiveScoringTest(unittest.TestCase):
    def test_scores_a_completed_event_and_rejects_a_modified_forecast(self):
        history = DATA / "races.csv"
        rows = pd.read_csv(history, dtype={"driver_id": str}, low_memory=False)
        race = rows[rows.series.eq("f1") & rows.season.eq(2026) & rows["round"].eq(1)]
        actual = race.finish.between(1, 3)
        validated = race[["driver_id"]].assign(candidate="synthetic_perfect_forecast",
                                                probability=actual.astype(float), predicted_top3=actual,
                                                predicted_points=race.points)
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            path = package / "predictions.csv"
            validated.to_csv(path, index=False)
            manifest = dict(series="f1", season=2026, round=1, event="Synthetic scoring test",
                            forecast_at="2026-03-07T15:00:00+11:00", race_start="2026-03-08T15:00:00+11:00",
                            sha256={path.name: digest(path)})
            (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            args = Namespace(package=package, results=history)
            score(args)
            evaluation = json.loads((package / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(evaluation["status"], "scored_complete_field")
            selected, = evaluation["evaluated_rows"]
            self.assertEqual(selected["top3_hit_rate"], 1.0)
            self.assertEqual(selected["brier_actual_field"], 0.0)
            self.assertEqual(selected["points_mae_common"], 0.0)
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "has been changed"):
                score(args)
