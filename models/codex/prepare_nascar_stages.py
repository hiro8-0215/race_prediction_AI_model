"""Extract NASCAR stage targets from the same weekend feeds as race results."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from project_paths import CACHE, DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--races", type=Path, default=DATA / "races.csv")
    parser.add_argument("--archive", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=DATA / "nascar_stages.csv")
    args = parser.parse_args()
    races = pd.read_csv(args.races, dtype={"driver_id": str}, low_memory=False)
    rows = []
    for (year, round_no), field in races[races.series.eq("nascar")].groupby(["season", "round"]):
        source = field.source.iloc[0]
        race_id = source.split("/")[-2]
        path = args.archive / f"nascar-race-{year}-{race_id}.json"
        feed = json.loads(path.read_bytes())["weekend_race"][0]
        scores = Counter()
        stages = feed.get("stage_results") or []
        for stage in stages:
            for entry in stage["results"]:
                scores[str(entry["driver_id"])] += entry.get("stage_points") or 0
        if not stages:
            continue
        for driver in field.driver_id:
            rows.append((year, round_no, driver, scores[driver], source))
    table = pd.DataFrame(rows, columns=["season", "round", "driver_id", "stage_points", "stage_source"])
    table.to_csv(args.output, index=False)
    print(f"{len(table)} targets across {table.groupby(['season', 'round']).ngroups} races")


if __name__ == "__main__":
    main()
