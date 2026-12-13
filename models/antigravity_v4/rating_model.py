from collections import defaultdict, deque

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model_training import SCALES
from plackett_luce import _estimate_points_table, fit_pl_from_matrix
from podium import podium_marginals as as_marginals


OUTCOMES = ("rating_form", "rating_logit", "rating_rank", "rating_blend")
FEATURES = ("elo_fast", "elo_slow", "elo_terrain", "form_short", "form_long", "form_same_event",
            "podium_recent", "points_recent", "points_long", "grid_short", "grid_long", "grid_context",
            "team_form", "experience", "absence", "form_edge", "grid_edge", "elo_edge", "points_edge")


def normalized_finish(values):
    present = np.isfinite(values) & (values > 0)
    return np.where(present, (len(values) - values + 0.5) / max(len(values), 1), 0.0).clip(0, 1)


class Ratings:
    def __init__(self):
        self.races = defaultdict(lambda: deque(maxlen=36))
        self.teams = defaultdict(lambda: deque(maxlen=45))
        self.elo = ({}, {}, {})

    @staticmethod
    def read(table, key, date, half_life):
        value, then = table.get(key, (0, date))
        return value * np.exp2(-(date - then).days / half_life)

    def update(self, race):
        # The complete preceding race is processed atomically. No driver's
        # result is used to construct another driver's features for this race.
        date = race.event_date.iloc[0]
        codes = race.driver_id.to_numpy()
        finish = race.finish.to_numpy(dtype=float)
        grid = race["grid_position"].to_numpy(dtype=float) if "grid_position" in race else np.full(len(race), np.nan)
        track = str(race.circuit.iloc[0])
        terrain = str(race.terrain.iloc[0])
        place = np.where(np.isfinite(finish) & (finish > 0), finish, len(race) + 1)
        observed = (place[:, None] < place[None, :]) + 0.5 * (place[:, None] == place[None, :])
        for table, keys, rate, life in zip(self.elo, (codes, codes, [(x, terrain) for x in codes]),
                                            (1.05, 0.44, 0.85), (155, 430, 380), strict=True):
            prior = np.array([self.read(table, key, date, life) for key in keys])
            difference = observed - expit(prior[:, None] - prior[None, :])
            current = prior + rate * difference.sum(axis=1) / max(len(race) - 1, 1)
            for key, value in zip(keys, current, strict=True):
                table[key] = (value, date)
        qualities = normalized_finish(finish)
        grid_quality = np.where(grid > 0, normalized_finish(grid), np.nan)
        for idx, entrant in enumerate(race.itertuples(index=False)):
            self.races[entrant.driver_id].append((date, track, terrain, qualities[idx], float(entrant.podium),
                                                entrant.points, grid_quality[idx]))
            if pd.notna(entrant.team):
                self.teams[str(entrant.team)].append(qualities[idx])

    def entry(self, row, date, scale):
        history = list(reversed(self.races.get(row.driver_id, ())))
        quality = np.array([race[3] for race in history])
        podium = np.array([race[4] for race in history])
        points = np.array([race[5] / scale for race in history])
        grid = np.array([race[6] for race in history])
        elapsed = np.array([(date - race[0]).days for race in history])
        ranks = np.arange(len(history))
        short = np.exp2(-ranks / 3.5 - elapsed / 200)
        long = np.exp2(-ranks / 10 - elapsed / 420)
        same_track = np.array([race[1] == str(row.circuit) for race in history], dtype=bool)
        matching = np.array([race[2] == str(row.terrain) for race in history], dtype=bool)
        team = self.teams.get(str(row.team), ())
        team_form = float(np.mean(list(team)[-16:])) if team else 0.5

        def average(values, weights, prior, mass):
            good = np.isfinite(values)
            return (weights[good] @ values[good] + mass * prior) / (weights[good].sum() + mass)

        form_short = average(quality, short, team_form, 0.9)
        form_long = average(quality, long, team_form, 1.5)
        grid_short = average(grid, short, form_short, 1.1)
        grid_long = average(grid, long, form_long, 1.6)
        return {
            "elo_fast": self.read(self.elo[0], row.driver_id, date, 155),
            "elo_slow": self.read(self.elo[1], row.driver_id, date, 430),
            "elo_terrain": self.read(self.elo[2], (row.driver_id, str(row.terrain)), date, 380),
            "form_short": form_short, "form_long": form_long,
            "form_same_event": average(quality, (same_track + 0.55 * matching) * long, form_long, 2.0),
            "podium_recent": average(podium, short, 0.12, 0.8),
            "points_recent": average(points, short, 0.16, 0.9),
            "points_long": average(points, long, 0.16, 1.5),
            "grid_short": grid_short, "grid_long": grid_long,
            "grid_context": average(grid, (same_track + 0.55 * matching) * long, grid_long, 2.0),
            "team_form": team_form, "experience": np.log1p(len(history)),
            "absence": min(365, int(elapsed[0]) if len(elapsed) else 365) / 365,
        }


def terrain(frame):
    value = frame["surface"] if frame.series.iloc[0] == "wrc" else frame["course_type"]
    return value.fillna("unknown")


def rating_features(entries, history):
    entries = entries.copy()
    entries["terrain"] = terrain(entries)
    source = history.sort_values(["event_date", "season", "round", "driver_id"]).copy()
    if not source.empty:
        source["terrain"] = terrain(source)
    races = iter(source.groupby(["event_date", "season", "round"], sort=False))
    current = next(races, None)
    engine = Ratings()
    constructed = []
    scale = SCALES[entries.series.iloc[0]]
    for date, eligible in entries.groupby("cutoff_date", sort=True):
        while current is not None and current[0][0] < date:
            engine.update(current[1])
            current = next(races, None)
        derived = pd.DataFrame([engine.entry(row, date, scale) for row in eligible.itertuples(index=False)], index=eligible.index)
        constructed.append(derived)
    values = pd.concat(constructed).reindex(entries.index)
    field = [entries.season, entries["round"]]
    for new, base in (("form_edge", "form_short"), ("grid_edge", "grid_short"), ("elo_edge", "elo_fast"),
                      ("points_edge", "points_recent")):
        values[new] = values[base] - values[base].groupby(field).transform("mean")
    return values


def fit_ratings(rows, features, columns=FEATURES):
    rows = rows.sort_values(["season", "round", "driver_id"])
    x = features.loc[rows.index, list(columns)].to_numpy(dtype=float)
    groups = rows.groupby(["season", "round"], sort=False).size()
    labels = np.select([rows.finish.eq(1), rows.finish.eq(2), rows.finish.eq(3), rows.finish.between(4, 6),
                        rows.finish.between(7, 10)], [5, 4, 3, 2, 1], default=0)
    logistic = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.15, max_iter=400))
    ridge = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=48))
    pl_prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    ranker = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=5, n_estimators=115, learning_rate=0.035,
                       num_leaves=9, min_child_samples=22, reg_lambda=3.5, verbosity=-1, random_state=21, n_jobs=2)
    scale = SCALES[rows.series.iloc[0]]
    with threadpool_limits(limits=2):
        logistic.fit(x, rows.podium)
        ridge.fit(x, rows.points / scale - features.loc[rows.index, "points_recent"])
        ranker.fit(x, labels, group=groups)
        x_pl = np.clip(pl_prep.fit_transform(x), -4.0, 4.0)
        pl_weights = fit_pl_from_matrix(x_pl, rows, l2=25.0)
    points_table = _estimate_points_table(rows)
    return dict(logistic=logistic, ranker=ranker, ridge=ridge, pl_prep=pl_prep, pl_weights=pl_weights,
                points_table=points_table, scale=scale, columns=columns)


def rate_candidates(bundle, rows, features):
    x = features[list(bundle.get("columns", FEATURES))].to_numpy(dtype=float)
    scale = bundle["scale"]
    recent = features.points_recent.to_numpy()
    with threadpool_limits(limits=2):
        logistic = bundle["logistic"].decision_function(x)
        rank = bundle["ranker"].booster_.predict(x, num_threads=2)
        adjusted_points = (recent + 0.6 * bundle["ridge"].predict(x)).clip(0, 1) * scale
    prior = (1.15 * logit(features.podium_recent.clip(0.02, 0.92)) + 0.8 * features.elo_fast +
             0.6 * features.elo_terrain + 1.6 * features.grid_edge + 1.45 * features.form_edge).to_numpy()
    return {
        "rating_form": (as_marginals(rows, prior), recent * scale),
        "rating_logit": (as_marginals(rows, logistic), adjusted_points),
        "rating_rank": (as_marginals(rows, rank), adjusted_points),
        "rating_blend": (as_marginals(rows, 0.40 * prior + 0.35 * logistic + 0.25 * rank),
                         0.55 * adjusted_points + 0.45 * recent * scale),
    }
