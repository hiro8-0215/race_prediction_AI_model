"""Joint Cup Series race and stage simulation for single-race and season forecasts."""

from dataclasses import dataclass

import numpy as np


JOINT = "nascar_joint"


@dataclass
class CupSamples:
    finishes: np.ndarray
    points: np.ndarray
    playoff_bonus: np.ndarray
    stage_and_fast_lap: np.ndarray


def order_from_strength(strength, present):
    positions = np.argsort(-np.where(present, strength, -np.inf), axis=-1, kind="stable")
    return np.where(present, np.argsort(positions, axis=-1) + 1, 0)


def cup_points(year, finishes, stage_finishes, *, eligible, fastest, duel_finishes=None, finalists=None):
    """Apply the Cup scoring table; each stage uses its own positions."""
    position_points = np.where(finishes > 0, np.maximum(37 - finishes, 1), 0)
    position_points = np.where(finishes == 1, 55 if year >= 2026 else 40, position_points)
    stage_points = np.where(stage_finishes > 0, np.maximum(11 - stage_finishes, 0), 0).sum(axis=0)
    extras = stage_points + (fastest if year >= 2025 else 0)
    playoff_bonus = ((finishes == 1) * 5 + (stage_finishes == 1).sum(axis=0)) if year < 2026 else np.zeros_like(finishes)
    if finalists is not None:
        extras = np.where(finalists, 0, extras)
        playoff_bonus = np.where(finalists, 0, playoff_bonus)
    duel_points = 0 if duel_finishes is None else np.where(duel_finishes > 0, np.maximum(11 - duel_finishes, 0), 0)
    earned = np.where(eligible, position_points + extras + duel_points, 0)
    return CupSamples(finishes, earned, np.where(eligible, playoff_bonus, 0), np.where(eligible, extras, 0))


def sample_cup_race(year, round_no, event, finish_strength, stage_strength, present, eligible, rng,
                    *, finalists=None, season_shock=0):
    # Each outcome shares the same form and race shock, with stage-specific variation.
    shared = rng.standard_normal(present.shape) + season_shock
    finishes = order_from_strength(finish_strength + 0.82 * shared + 0.57 * rng.standard_normal(present.shape), present)
    count = 3 if "coca-cola 600" in event.casefold() or "coca cola 600" in event.casefold() else 2
    stages = np.array([order_from_strength(stage_strength + 0.6 * shared + 0.8 * rng.standard_normal(present.shape), present)
                       for _ in range(count)])
    fastest = order_from_strength(stage_strength + 0.7 * shared + rng.standard_normal(present.shape), present) == 1
    duel = None
    if round_no == 1 and "daytona 500" in event.casefold():
        # Points in the archive include each driver's qualifying duel in round 1.
        split = rng.random(present.shape) < 0.5
        speed = stage_strength + rng.standard_normal(present.shape)
        duel = order_from_strength(speed, present & split) + order_from_strength(speed, present & ~split)
    return cup_points(year, finishes, stages, eligible=eligible, fastest=fastest, duel_finishes=duel, finalists=finalists)
