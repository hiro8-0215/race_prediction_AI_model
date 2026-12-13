"""Compare the production CLI against every saved replay entrant with label-free inputs."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from common_model import ROOT as V1_ROOT, METHOD as V1
from common_v2 import ROOT as V2_ROOT, METHOD as V2
from project_paths import DATA
from race_model import ENTRY_COLUMNS, SCHEDULE_COLUMNS, SERIES, read_results
from review_metrics import ENTRY_KEY, RACE_KEY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=[V1, V2], default=V1)
    method = parser.parse_args().method
    root = V2_ROOT if method == V2 else V1_ROOT
    data = read_results(DATA / "races.csv")
    replay = pd.read_csv(root / "replay.csv", dtype={"driver_id": str}).set_index(ENTRY_KEY)
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "field.csv"
        output = Path(folder) / "predictions.csv"
        for s in SERIES:
            events = data[data.series.eq(s) & data.season.eq(2026)]
            events[[*SCHEDULE_COLUMNS, *ENTRY_COLUMNS]].to_csv(path, index=False)
            subprocess.run([sys.executable, "-B", "predict.py", "race", str(path), "--method", method,
                            "--output", str(output)], check=True)
            result = pd.read_csv(output, dtype={"driver_id": str})
            assert result.podium_model.eq(method).all() and result.points_model.eq(method).all()
            assert result.groupby(RACE_KEY).predicted_top3.sum().eq(3).all()
            mass = (result.groupby(RACE_KEY).probability.sum() - 3).abs().max()
            assert mass < 1e-9
            expected = replay.loc[[s]].sort_index()
            actual = result.set_index(ENTRY_KEY).sort_index()
            assert actual.index.equals(expected.index)
            stats = dict(entries=len(result), races=result["round"].nunique(), mass_error=float(mass))
            for col in ("probability", "predicted_points"):
                stats[col + "_error"] = float(abs(actual[col] - expected[col]).max())
                np.testing.assert_allclose(actual[col], expected[col], rtol=0, atol=1e-9)
            report[s] = stats
    text = json.dumps(report, indent=2)
    (root / "verification.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
