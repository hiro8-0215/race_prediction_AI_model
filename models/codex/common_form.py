"""Common pre-race form, computed from results strictly before each cutoff day."""

from collections import defaultdict
from math import exp, log1p

import numpy as np
import pandas as pd

from review_metrics import RACE_KEY


# IDs are only lookup keys. No driver/team/series one-hot predictors.
FORM = ("pace", "form", "long", "team_form", "team_long", "edge", "teammate", "venue",
        "terrain", "elo", "fast_elo", "recent_pts", "long_pts", "team_pts",
        "podiums", "wins", "reliability", "experience", "absence", "current", "team_current",
        "ewm_pts", "ewm_pace", "ewm_team", "surface_pts", "scored", "long_scored",
        "season_scored", "loyalty", "raw_pts", "raw_team", "raw_long", "recent_podium")
CONTEXT = ("size", "typical_points", "point_pool", "sprint", "round_index", "spread", "progress")
SCORING = ("starts_now", "score_now", "starts_365", "score_365", "career_best",
           "course_score", "circuit_score", "median_score", "top_half", "scoring_streak")
RELATIVE = tuple("rel_" + k for k in FORM)
FEATURES = (*FORM, *SCORING, *CONTEXT, *RELATIVE)
RANK = (*RELATIVE, "pace", "form", "long", "team_form", "team_long", "recent_pts",
        "long_pts", "team_pts", "podiums", "wins", "elo", "fast_elo", "experience",
        "ewm_pts", "ewm_pace", "ewm_team", "surface_pts", "recent_podium")


class State:
    def __init__(self):
        self.drivers = defaultdict(list)
        self.teams = defaultdict(list)
        self.ratings = defaultdict(lambda: np.zeros(2))
        self.pools = []

    def update(self, race):
        n = len(race)
        pts = race.points.to_numpy(float)
        scale = max(pts.max(), 1.)
        self.pools.append((scale, pts.sum() / n))
        ratings = np.array([self.ratings[k] for k in race.driver_id])
        for i, row in enumerate(race.itertuples()):
            finished = np.isfinite(row.finish)
            quality = 1 - (row.finish - 1) / (n - 1) if finished else 0.
            # Censored finish scores contribute a modest penalty to form, not a pace sample.
            form = quality if finished else .25
            expected = (1 / (1 + np.exp(ratings - ratings[i]))).mean(axis=0)
            self.ratings[row.driver_id] += np.array([.23, .72]) * (form - expected)
            record = (row.event_date, row.season, str(row.circuit), row.course_type, row.surface,
                      form, quality if finished else np.nan, row.points / scale,
                      float(row.podium), float(row.finish == 1), float(finished), row.points,
                      float(row.points > 0), row.driver_id, row.team)
            self.drivers[row.driver_id].append(record)
            if pd.notna(row.team):
                self.teams[str(row.team)].append(record)

    def features(self, row):
        hist = self.drivers[row.driver_id]
        team = getattr(row, "team", None)
        if pd.isna(team) and hist:
            team = hist[-1][-1]
        group = self.teams.get(str(team), []) if pd.notna(team) else []
        recent, long = hist[-6:], hist[-30:]
        squad = group[-12:]
        same = [v for v in hist if v[2] == str(row.circuit)][-5:]
        terrain = [v for v in hist if v[3:5] == (row.course_type, row.surface)][-14:]
        current = [v for v in hist if v[1] == row.season]
        team_now = [v for v in group if v[1] == row.season]
        pace = [v for v in hist[-12:] if np.isfinite(v[6])]
        slow, fast = self.ratings[row.driver_id]

        def avg(rows, col=5, prior=.45, weight=1):
            return (sum(v[col] for v in rows) + prior * weight) / (len(rows) + weight)

        base = avg(long)
        squad_mean = avg(squad)
        recent_mean = avg(recent, prior=base)

        def decay(rows, col, prior):
            total, mass = prior, 1.
            for v in rows:
                w = exp(-.006 * (row.cutoff_date - v[0]).days)
                total += w * v[col]
                mass += w
            return total / mass

        default = self.pools[-1][1] if self.pools else 6.
        annual = [v for v in hist if (row.cutoff_date - v[0]).days <= 365]
        pts = sorted(v[11] for v in long)
        average = avg(long, 11, default)
        return (avg(pace, 6, base), recent_mean, base, squad_mean, avg(group[-48:]),
                recent_mean - squad_mean, avg([v for v in squad if v[-2] != row.driver_id], prior=base),
                avg(same, prior=base, weight=3), avg(terrain, prior=base, weight=2),
                slow, fast, avg(recent, 7, .16), avg(long, 7, .16), avg(squad, 7, .16),
                avg(hist[-10:], 8, .10), avg(hist[-14:], 9, .04), avg(long, 10, .85, 4),
                log1p(len(hist)), log1p((row.cutoff_date - hist[-1][0]).days if hist else 365),
                avg(current[-12:], prior=base, weight=3), avg(team_now[-20:], prior=squad_mean, weight=4),
                decay(long, 7, avg(long, 7, .16)), decay(pace, 6, base), decay(group[-40:], 7, .16),
                avg(terrain, 7, avg(long, 7, .16), 3), avg(recent, 12, .35), avg(long, 12, .35),
                avg(current, 12, .35), sum(str(v[-1]) == str(team) and pd.notna(team) for v in recent) / 6,
                avg(recent, 11, default, .1), avg(squad, 11, default, .1),
                avg(long, 11, default, .1), avg(recent, 8, .1),
                len(current), avg(current, 11, average, 3), len(annual), avg(annual, 11, average),
                max((v[11] for v in hist), default=0.), avg(terrain, 11, average, 3),
                avg(same, 11, average, 3), np.median(pts) if pts else default,
                sum(pts[len(pts)//2:]) / max(1, (len(pts)+1)//2),
                next((i for i, v in enumerate(reversed(long)) if v[12]), len(long)))

    def surface_variants(self, row, half_lives):
        """Apply time decay to matched starts, retaining the three-start prior."""
        hist = self.drivers[row.driver_id]
        terrain = [v for v in hist if v[3:5] == (row.course_type, row.surface)][-14:]
        past = hist[-30:]
        prior = (.16 + sum(v[7] for v in past)) / (1 + len(past))
        ages = [((row.cutoff_date - v[0]).days, v[7]) for v in terrain]
        values = []
        for half in half_lives:
            total, mass = 3 * prior, 3.
            for days, value in ages:
                w = 2. ** (-days / half)
                total += value * w
                mass += w
            values.append(total / mass)
        return values

    def field(self, race, half_lives=()):
        values = np.array([self.features(row) for row in race.itertuples()])
        form = values[:, :len(FORM)]
        relative = (form - form.mean(axis=0)) / np.maximum(form.std(axis=0), .04)
        top, pool = np.mean(self.pools[-24:], axis=0) if self.pools else (25., 6.)
        row = race.iloc[0]
        context = np.tile([len(race), top, pool, float(row.has_sprint == 1),
                           row["round"], values[:, 1].std(), min(1., row["round"] / 12)], (len(race), 1))
        block = pd.DataFrame(np.column_stack([values, context, relative.clip(-3, 3)]),
                             index=race.index, columns=FEATURES)
        if half_lives:
            variants = np.array([self.surface_variants(r, half_lives) for r in race.itertuples()])
            for half, col in zip(half_lives, variants.T, strict=True):
                block[f"surface_pts_{half}"] = col
                block[f"rel_surface_pts_{half}"] = ((col-col.mean()) / max(.04, col.std())).clip(-3, 3)
        return block


def build_features(target, history, *, half_lives=()):
    target = target.reset_index(drop=True)
    if set(FEATURES).intersection(target.columns):
        raise ValueError("Use raw entries without precomputed common features.")
    blocks = []
    for series, races in target.groupby("series"):
        state = State()
        past = history.loc[history.series.eq(series)].sort_values(["event_date", "round", "driver_id"])
        events = iter(past.groupby(RACE_KEY, sort=False))
        event = next(events, None)
        for cutoff, entries in races.groupby("cutoff_date", sort=True):
            while event is not None and event[1].event_date.iloc[0] < cutoff.normalize():
                state.update(event[1])
                event = next(events, None)
            for _, race in entries.groupby(RACE_KEY):
                blocks.append(state.field(race, half_lives))
    return pd.concat([target, pd.concat(blocks).sort_index()], axis=1)
