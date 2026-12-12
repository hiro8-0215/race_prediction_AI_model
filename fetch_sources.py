import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


CACHE = Path(".data-cache")
PILOT_YEARS = (2023, 2024, 2025)
FE_BASE = "https://www.fiaformulae.com/en/results-and-standings"
FIA_FE = "https://www.fia.com/events/abb-fia-formula-e-world-championship"
FIA_FE_EARLY = "https://www.fia.com/events/formula-e-championship"
FIA_WRC = "https://www.fia.com/events/world-rally-championship"
NASCAR = "https://cf.nascar.com/cacher"
F1 = "https://github.com/f1db/f1db/releases/download/v2026.1.0/f1db-csv.zip"
F1_2026 = "https://github.com/f1db/f1db/releases/download/v2026.23.0/f1db-csv.zip"
WRC_DB = "https://raw.githubusercontent.com/RallyDataJunkie/wrc-db-utils/main"
WRC_ENTRIES = "https://api.wikimedia.org/core/v1/wikipedia/en/page"


def get(name, url):
    path = CACHE / name
    if not path.exists():
        response = requests.get(url, timeout=30, headers={"User-Agent": "RaceResearchLocal/0.1"})
        response.raise_for_status()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return path


def fetch_all(tasks):
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(lambda task: get(*task), tasks))


def nascar_schedule(year):
    name = "nascar2025.json" if year == 2025 else f"nascarseason{year}.json"
    schedule = get(name, f"{NASCAR}/{year}/1/race_list_basic.json")
    return [race for race in json.loads(schedule.read_bytes()) if race["race_type_id"] == 1]


def fetch_formula_e(years):
    tasks = []
    for year in years:
        season = year - 2014
        page = get(f"fe-links-{year}.html", f"{FE_BASE}?season={season}")
        soup = BeautifulSoup(page.read_bytes(), "html.parser")
        links = {link["href"] for link in soup.select('a[href*="round="]')
                 if f"season={season}&round=" in link["href"] and "session=" not in link["href"]}
        if not links:
            raise ValueError(f"Formula E season {year} has no race links.")
        for href in links:
            round_number = int(href.split("round=", 1)[1].split("-", 1)[0])
            tasks.append((f"fe-race-{year}-{round_number}.html", urljoin(FE_BASE, href) + "&session=race"))
    fetch_all(tasks)
    print(f"Formula E races: {len(tasks)}")


def fetch_nascar(years):
    tasks = [(f"nascar-race-{year}-{event['race_id']}.json",
              f"{NASCAR}/{year}/1/{event['race_id']}/weekend-feed.json")
             for year in years for event in nascar_schedule(year)]
    fetch_all(tasks)
    duels = []
    for year in years:
        name = "nascar2025.json" if year == 2025 else f"nascarseason{year}.json"
        for event in json.loads((CACHE / name).read_bytes()):
            title = event["race_name"].lower()
            if "duel" in title and "daytona" in title:
                race_id = event["race_id"]
                duels.append((f"nascar-duel-{year}-{race_id}.json", f"{NASCAR}/{year}/1/{race_id}/weekend-feed.json"))
    fetch_all(duels)
    if 2026 in years:
        get("nascar-standings-2026.json", f"{NASCAR}/2026/1/racinginsights-points-feed.json")
    print(f"NASCAR races: {len(tasks)}")


def main():
    parser = argparse.ArgumentParser(description="Cache public race archives")
    parser.add_argument("part", choices=("all", "base", "nascar", "formula_e"), default="all", nargs="?")
    parser.add_argument("--years", nargs="+", type=int, choices=range(2019, 2027), default=PILOT_YEARS,
                        metavar="YEAR", help="Season years (2019-2026, default: 2023 2024 2025)")
    args = parser.parse_args()
    years = sorted(set(args.years))
    CACHE.mkdir(exist_ok=True)
    if args.part in ("all", "base"):
        fetch_all([
            ("f1db-2026.csv.zip", F1_2026) if 2026 in years else ("f1db.csv.zip", F1),
            *[(f"wrc{year}.db", f"{WRC_DB}/wrc_{year}_archive_results.db") for year in years
              if year in (2023, 2024)],
            *[(f"wrcstandings{year}.html", f"{FIA_WRC}/season-{year}/standings") for year in years],
            *[(f"wrc-entries-{year}.html", f"{WRC_ENTRIES}/{year}_World_Rally_Championship/html")
              for year in years],
            *[(f"festa{year}.html", f"{FIA_FE_EARLY if year <= 2020 else FIA_FE}/season-{year - 1}-{year}/standings")
              for year in years],
        ])
    if args.part in ("all", "nascar"):
        fetch_nascar(years)
    if args.part in ("all", "formula_e"):
        fetch_formula_e(years)


if __name__ == "__main__":
    main()
