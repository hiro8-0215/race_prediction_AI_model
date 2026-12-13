import argparse
import csv
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from fetch_sources import CACHE, FE_BASE, FIA_WRC, NASCAR, nascar_schedule

from project_paths import DATA


def slug(value):
    ascii_name = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode().lower()
    return "-".join(re.findall(r"[a-z0-9]+", ascii_name))


def integer(value):
    match = re.match(r"\s*(\d+)\b", str(value))
    return int(match[1]) if match else None


def event(series, year, round_no, name, date, cutoff, **columns):
    key = f"{series}-{year}-{round_no}"
    return dict(series=series, season=year, round=round_no, event=name, meeting=key,
                event_date=str(pd.Timestamp(date).date()), cutoff_date=str(pd.Timestamp(cutoff).date()), **columns)


def f1_rows(years):
    version = "f1db-2026.csv.zip" if (CACHE / "f1db-2026.csv.zip").exists() else "f1db.csv.zip"
    with zipfile.ZipFile(CACHE / version) as archive:
        def read(name):
            with io.TextIOWrapper(archive.open(f"f1db-{name}.csv"), encoding="utf-8-sig") as stream:
                return list(csv.DictReader(stream))

        races = {r["id"]: r for r in read("races") if int(r["year"]) in years}
        drivers = {r["id"]: r["name"] for r in read("drivers")}
        chassis = {(r["year"], r["constructorId"]): r["chassisId"] for r in read("seasons-entrants-chassis")}
        sprint_points = {(r["raceId"], r["driverId"]): float(r["points"] or 0)
                         for r in read("races-sprint-race-results") if r["raceId"] in races}
        standings = {(r["raceId"], r["driverId"]): r for r in read("races-driver-standings") if r["raceId"] in races}
        final_standings = {(int(r["year"]), r["driverId"]): r for r in read("seasons-driver-standings") if int(r["year"]) in years}
        for row in read("races-race-results"):
            if row["raceId"] not in races:
                continue
            r = races[row["raceId"]]
            year = int(r["year"])
            stand = standings.get((r["id"], row["driverId"]), {})
            final = final_standings.get((year, row["driverId"]), {})
            length = float(r["courseLength"] or 0)
            cutoff = r["freePractice1Date"] or (pd.Timestamp(r["date"]) - pd.Timedelta(days=2))
            yield {**event("f1", year, int(r["round"]), r["officialName"], r["date"], cutoff,
                           circuit=r["circuitId"], course_type=r["circuitType"].lower(), surface="tarmac",
                           distance_km=float(r["scheduledDistance"] or r["distance"] or 0) or None,
                           course_length_km=length or None,
                           turns_per_km=float(r["turns"]) / length if length and r["turns"] else None,
                           scoring_format="fastest_lap_bonus" if year <= 2024 else "standard",
                           has_sprint=int(bool(r["sprintRaceDate"]))),
                   "driver_id": row["driverId"], "driver": drivers[row["driverId"]],
                   "team": row["constructorId"], "vehicle_model": chassis.get((r["year"], row["constructorId"])),
                   "vehicle_make": row["engineManufacturerId"],
                   "vehicle_generation": "active_aero" if year >= 2026 else "ground_effect" if year >= 2022 else "pre_2022",
                   "finish": integer(row["positionNumber"]),
                   "grid_position": integer(row.get("gridPositionNumber")),
                   "points": float(row["points"] or 0) + sprint_points.get((r["id"], row["driverId"]), 0),
                   "official_rank": integer(stand.get("positionNumber")),
                   "official_total": float(stand["points"]) if stand.get("points") else None,
                   "season_final_official_points": float(final["points"]) if final.get("points") else None,
                   "season_final_official_rank": integer(final.get("positionNumber")),
                   "source": f"https://github.com/f1db/f1db/releases/tag/{'v2026.23.0' if version.startswith('f1db-') else 'v2026.1.0'}"}


def championship_cells(path):
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    table = next(t for t in soup.select("table") if t.select_one("td.driver .name"))
    drivers = {}
    for tr in table.select("tr"):
        name = tr.select_one("td.driver .name")
        if not name:
            continue
        cells = []
        for td in tr.select("td.pts"):
            base, position = td.select_one(".pt_base"), td.select_one(".blue")
            if position is None:
                position = next((node for node in td.select("div") if node != base), None)
            raw = base.get_text(strip=True) if base else ""
            parts = re.findall(r"\d+(?:\.\d+)?", raw)
            rank_text = position.get_text(strip=True) if position else ""
            cells.append((integer(rank_text), sum(map(float, parts)), rank_text))
        total = tr.select_one("td.points")
        rank = tr.select_one("td.position")
        drivers[slug(name.get_text(" ", strip=True))] = (
            cells, integer(total.get_text(strip=True).replace("pts", "")) if total else None,
            integer(rank.get_text(strip=True)) if rank else None,
        )
    return drivers


def html_table(table):
    frame = pd.read_html(io.StringIO(str(table)), keep_default_na=False)[0]
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(-1)
    return frame


def round_set(text, rounds):
    if text == "All":
        return set(rounds)
    selected = set()
    for item in text.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\s*[-–—]\s*(\d+))?\s*", item)
        if match:
            selected.update(range(int(match[1]), int(match[2] or match[1]) + 1))
    return selected.intersection(rounds)


def wrc_rows(years):
    modern_wrc = {"citroen-c3-wrc", "ford-fiesta-wrc", "hyundai-i20-coupe-wrc", "toyota-yaris-wrc"}
    aliases = {"dani-sordo": "daniel-sordo", "daniel-sordo": "dani-sordo"}
    for year in years:
        soup = BeautifulSoup((CACHE / f"wrc-entries-{year}.html").read_bytes(), "lxml")
        for node in soup.select("sup, s, del, strike"):
            node.decompose()
        tables = [t for t in soup.select("table.wikitable") if t.find("tr")]
        calendar = next(html_table(t) for t in tables
                        if "Rally headquarters" in t.find("tr").get_text(" ", strip=True)
                        and "Round" in t.find("tr").get_text(" ", strip=True))
        dates = {}
        for row in calendar.to_dict("records"):
            number = integer(row["Round"])
            distance = re.match(r"([\d.]+)\s*km", str(row.get("Distance", "")))
            if number is not None and distance:
                dates[number] = (row, float(distance[1]))
        drivers = championship_cells(CACHE / f"wrcstandings{year}.html")
        source = f"{FIA_WRC}/season-{year}/standings"
        source_roster = f"https://en.wikipedia.org/wiki/{year}_World_Rally_Championship"
        rosters = [html_table(t) for t in tables if re.search(
            r"Manufacturer Entrant Car.*(?:Rounds|Crew details)", t.find("tr").get_text(" ", strip=True))]
        field = {}
        for row in pd.concat(rosters).to_dict("records"):
            model = str(row.get("Car", ""))
            if "rally1" not in model.lower() and slug(model) not in modern_wrc:
                continue
            name, driver_id = row["Driver name"], slug(row["Driver name"])
            for number in round_set(str(row["Rounds"]), dates):
                field[number, driver_id] = (name, row, model)
        for (number, driver_id), (name, roster, model) in field.items():
            row, distance = dates[number]
            cells, total, final_rank = drivers.get(driver_id, drivers.get(aliases.get(driver_id), ([], None, None)))
            position, points, _ = cells[number - 1] if number <= len(cells) else (None, 0, "")
            start = f"{row.get('Start date', row.get('Start'))} {year}"
            finish = f"{row.get('Finish date', row.get('Finish'))} {year}"
            yield {**event("wrc", year, number, row["Rally"], finish, start, circuit=slug(row["Rally"]),
                           course_type="special_stages", surface=str(row["Surface"]).lower(), distance_km=distance,
                           scoring_format="sat_sun_power" if year == 2024 else "overall_sun_power" if year >= 2025 else "overall_power"),
                   "driver_id": driver_id, "driver": name, "team": slug(roster["Entrant"]),
                   "vehicle_make": slug(roster["Manufacturer"]), "vehicle_model": slug(model),
                   "vehicle_generation": "rally1_non_hybrid" if year >= 2025 else "rally1_hybrid" if year >= 2022 else "world_rally_car",
                   "finish": position, "points": points, "source": source, "roster_source": source_roster,
                   "official_total": total if number == max(dates) else None,
                   "official_rank": final_rank if number == max(dates) else None,
                   "season_final_official_points": total, "season_final_official_rank": final_rank}


def formula_e_rows(years):
    permanent = {"mexico-city", "portland", "shanghai", "valencia", "sanya", "miami", "marrakesh"}
    for year in years:
        season = year - 2014
        pages = sorted(CACHE.glob(f"fe-race-{year}-*.html"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if not pages:
            raise ValueError(f"Formula E season {year} archive is missing.")
        standings = championship_cells(CACHE / f"festa{year}.html")
        prior_circuit, prior_date = None, None
        for page in pages:
            number = int(page.stem.rsplit("-", 1)[1])
            soup = BeautifulSoup(page.read_bytes(), "lxml")
            link = soup.select_one(f'a[href*="season={season}&round={number}-"]')
            if not link:
                raise ValueError(f"Formula E round link is missing from {page.name}.")
            circuit = link["href"].split("&round=", 1)[-1].split("-", 1)[1].split("&")[0]
            date_match = re.search(r"\d{1,2} [A-Za-z]{3} \d{4}", link.get_text(" ", strip=True))
            if not date_match:
                raise ValueError(f"Formula E race date is missing from {page.name}.")
            date = pd.Timestamp(date_match[0])
            if circuit != prior_circuit or prior_date is None or (date - prior_date).days > 1:
                meeting, first_cutoff = f"formula_e-{year}-{number}", date - pd.Timedelta(days=1)
            prior_circuit, prior_date = circuit, date
            race_source = urljoin(FE_BASE, link["href"].split("&session=")[0]) + "&session=race"
            base = event("formula_e", year, number, circuit.replace("-", " ").title() + " E-Prix", date,
                         first_cutoff, circuit=circuit, course_type="permanent" if circuit in permanent else "street",
                         surface="tarmac", scoring_format="standard")
            base["meeting"] = meeting
            for tr in soup.select('[data-testid="results-row-result"]'):
                driver_link = tr.select_one('[class*="nameLabel"]')
                team_el = tr.select_one('[class*="teamLine"]')
                pos_el = tr.select_one('[class*="positionInner"]')
                point_el = tr.select_one('[class*="value--points"]')
                grid_el = tr.select_one('[class*="value--grid"]')
                if not driver_link or not team_el or not point_el:
                    continue
                name = driver_link.get_text(" ", strip=True)
                team = team_el.get_text(" ", strip=True)
                cells, declared_total, declared_rank = standings.get(slug(name), ([], None, None))
                shown_points = float(integer(point_el.get_text(" ", strip=True)) or 0)
                # The FIA standings include pole/fastest-lap bonuses if a race page omits them.
                matrix_matches_total = declared_total is None or abs(sum(cell[1] for cell in cells) - declared_total) < 0.01
                from_matrix = matrix_matches_total and number <= len(cells)
                points = cells[number - 1][1] if from_matrix else shown_points
                yield {**base, "driver_id": slug(name), "driver": name, "team": slug(team),
                       "vehicle_generation": "gen3_evo" if year >= 2025 else "gen3" if year >= 2023 else "gen2",
                       "finish": integer(pos_el.get_text(" ", strip=True)) if pos_el else None, "points": points,
                       "grid_position": integer(grid_el.get_text(" ", strip=True)) if grid_el else None,
                       "official_total": declared_total if number == len(pages) else None,
                       "official_rank": declared_rank if number == len(pages) else None, "source": race_source,
                       "season_final_official_points": declared_total, "season_final_official_rank": declared_rank,
                       "points_source": "fia_standings" if from_matrix else "race_classification"}


def nascar_rows(years):
    road_courses = {"circuit of the americas", "watkins glen international", "sonoma raceway", "road america",
                    "indianapolis motor speedway road course", "daytona international speedway road course",
                    "charlotte motor speedway road course", "autódromo hermanos rodríguez", "autodromo hermanos rodriguez",
                    "chicago street race", "chicago street course", "naval base coronado"}
    for year in years:
        prior_duel = Counter()
        published = CACHE / f"nascar-standings-{year}.json"
        final_standings = ({str(x["driver_id"]): x for x in json.loads(published.read_bytes())}
                          if year == 2026 and published.exists() else {})
        raw = CACHE / ("nascar2025.json" if year == 2025 else f"nascarseason{year}.json")
        for r in json.loads(raw.read_bytes()):
            if "duel" not in r["race_name"].lower() or "daytona" not in r["race_name"].lower():
                continue
            path = CACHE / f"nascar-duel-{year}-{r['race_id']}.json"
            if path.exists():
                duel = json.loads(path.read_bytes())["weekend_race"][0]
                for row in duel["results"]:
                    prior_duel[str(row["driver_id"])] += row["points_earned"] or 0
        for number, summary in enumerate(nascar_schedule(year), 1):
            race_id = summary["race_id"]
            r = json.loads((CACHE / f"nascar-race-{year}-{race_id}.json").read_bytes())["weekend_race"][0]
            date = r["race_date"][:10]
            scheduled = [s["start_time_utc"][:10] for s in r.get("schedule", [])
                         if s.get("run_type") in (1, 2) and s.get("start_time_utc")]
            cutoff = min([date, *scheduled])
            track, name = r["track_name"], r["race_name"]
            road = track.lower() in road_courses or "roval" in name.lower()
            dirt = "dirt" in name.lower() or "dirt" in track.lower()
            phase = ("regular" if number <= 26 else "chase" if year >= 2026 else
                     "round16" if number <= 29 else "round12" if number <= 32 else
                     "round8" if number <= 35 else "final")
            distance = float(r.get("scheduled_distance") or 0) * 1.609344
            base = event("nascar", year, number, name, date, cutoff, circuit=str(r["track_id"]),
                         course_type="road" if road else "superspeedway" if r.get("restrictor_plate") else "oval",
                         surface="dirt" if dirt else "tarmac",
                         distance_km=distance or None, course_length_km=distance / r["scheduled_laps"]
                         if distance and r.get("scheduled_laps") else None,
                         scoring_format="chase_55" if year >= 2026 else "elimination_40", playoff_phase=phase)
            for row in r["results"]:
                driver_id = str(row["driver_id"])
                position = row.get("finishing_position") or None
                driver_final = final_standings.get(driver_id, {})
                official = driver_final if number == 36 else {}
                yield {**base, "driver_id": driver_id, "driver": row["driver_fullname"],
                       "team": str(row.get("team_id") or slug(row.get("team_name") or "")),
                       "vehicle_make": row.get("car_make"), "vehicle_model": row.get("car_model"),
                       "vehicle_generation": "next_gen" if year >= 2022 else "gen6",
                       "finish": position, "grid_position": integer(row.get("starting_position")),
                       "points": float(row.get("points_earned") or 0) +
                       (prior_duel[driver_id] if number == 1 else 0),
                       "official_rank": official.get("position") or row.get("points_position") or None,
                       "official_total": official.get("points"),
                       "season_final_official_points": driver_final.get("points"),
                       "season_final_official_rank": driver_final.get("position"),
                       "playoff_bonus": row.get("playoff_points_earned") or 0,
                       "source": f"{NASCAR}/{year}/1/{race_id}/weekend-feed.json"}


PARSERS = {"f1": f1_rows, "wrc": wrc_rows, "formula_e": formula_e_rows, "nascar": nascar_rows}


def main():
    parser = argparse.ArgumentParser(description="Normalize public race results for training")
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2027)))
    parser.add_argument("--series", nargs="+", choices=PARSERS, default=list(PARSERS))
    parser.add_argument("--output", type=Path, default=DATA / "races.csv")
    args = parser.parse_args()
    data = pd.DataFrame(row for series in args.series for row in PARSERS[series](sorted(set(args.years))))
    data = data.drop_duplicates().sort_values(["series", "season", "round", "driver_id"])
    rally = data.series.eq("wrc")
    data.loc[rally, "overall_finish"] = data.loc[rally, "finish"]
    data.loc[rally, "finish"] = data.loc[rally].groupby(["season", "round"]).finish.rank(method="min")
    counts = data.assign(podium=data.finish.between(1, 3)).groupby(["series", "season", "round"]).podium.sum()
    bad = counts[counts != 3]
    missing = {(s, y) for s in args.series for y in args.years} - set(counts.index.droplevel("round"))
    if len(bad) or missing:
        raise ValueError(f"Incomplete race coverage: podium counts {bad.to_dict()}, missing seasons {missing}")
    if data.duplicated(["series", "season", "round", "driver_id"]).any():
        raise ValueError("Duplicate driver results in normalized data.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    data.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(args.output)
    print(data.groupby(["series", "season"]).agg(races=("round", "nunique"), entries=("driver_id", "size")))


if __name__ == "__main__":
    main()
