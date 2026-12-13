"""Dated source records available at a forecast's declared information cutoff."""

import json
from pathlib import Path

import pandas as pd


DEFAULT_INPUTS = Path(__file__).resolve().parent / "data" / "published_inputs.json"


def utc_instant(value):
    """Legacy date-only cutoffs are interpreted as midnight UTC."""
    instant = pd.Timestamp(value)
    return instant.tz_convert("UTC") if instant.tzinfo is not None else instant.tz_localize("UTC")


def available_at(record):
    published = record["published"]
    if len(published) == 10:
        # Without a publication time, use the source's whole local calendar day.
        published += f"T23:59:59.999999{record['utc_offset']}"
    elif pd.Timestamp(published).tzinfo is None:
        raise ValueError("Publication timestamps require a UTC offset.")
    return utc_instant(published)


def load_publications(path=DEFAULT_INPUTS):
    records = json.loads(path.read_text(encoding="utf-8"))
    if any(not row.get("source") or not row.get("id") for row in records):
        raise ValueError("Each publication needs a stable ID and a source.")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Duplicate publication ID.")
    return sorted(records, key=lambda row: (available_at(row), row["id"]))


def publications_at(records, series, season, cutoff, kind):
    origin = utc_instant(cutoff)
    return [row for row in records
            if row["series"] == series and row["season"] == season and row["kind"] == kind
            and available_at(row) <= origin]


def event_revisions(frame, records):
    """Fill event rule revisions available at each row's cutoff."""
    result = frame.copy()
    for (series, season, round_no, cutoff), group in frame.groupby(
            ["series", "season", "round", "cutoff_date"], sort=False):
        for row in publications_at(records, series, season, cutoff, "rules"):
            if row.get("round", round_no) != round_no or round_no not in row.get("rounds", [round_no]):
                continue
            for field, value in row["fields"].items():
                result.loc[group.index, field] = value
                result.loc[group.index, f"{field}_publication_id"] = row["id"]
    return result


def roster_at(records, series, season, round_no, cutoff):
    candidates = publications_at(records, series, season, cutoff, "roster")
    candidates = [row for row in candidates if row.get("round", round_no) == round_no
                  and round_no in row.get("rounds", [round_no])]
    scoped = [row for row in candidates if "round" in row or "rounds" in row]
    return next(iter(reversed(scoped or candidates)), None)


def grid_at(records, series, season, round_no, cutoff):
    grids = publications_at(records, series, season, cutoff, "grid")
    return next((row for row in reversed(grids) if row["round"] == round_no), None)
