"""Four-series pre-race model with recency blending and out-of-year point calibration."""
from pathlib import Path

import numpy as np
import pandas as pd

from common_form import build_features
from common_model import INPUTS, point_forecasts, ranking, with_rank
from podium import reconcile_podium
from race_calibration import low_points
from race_model import EVENT_COLUMNS

ROOT = Path("output/common_v2")
METHOD = "common_v2"
CAL_INPUTS = ["base_points", "p_zero", "spread_pts"]
HALVES = (0, 180, 365)


def rank_field(rows, half):
    if not half:
        return rows
    return rows.assign(surface_pts=rows[f"surface_pts_{half}"],
                       rel_surface_pts=rows[f"rel_surface_pts_{half}"])


def mix_podium(base, recent, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Invalid recent weight")
    return (1 - weight)*base + weight*recent


def fit_zero(past, *, inputs=INPUTS):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=100, num_leaves=7, learning_rate=.045, reg_lambda=4.,
                          min_child_samples=60, random_state=17, n_jobs=1, verbosity=-1).fit(
                              past[inputs], past.points.le(0))


def point_inputs(models, zero, field, *, inputs=INPUTS):
    estimates = point_forecasts(models, field, inputs=inputs)
    raw = .50*estimates["direct"] + .25*estimates["residual"] + .25*estimates["smooth"]
    return pd.DataFrame(dict(base_points=low_points(raw, 6),
                             p_zero=zero.predict_proba(field[inputs])[:, 1],
                             spread_pts=np.std(np.column_stack(list(estimates.values())), axis=1)),
                        index=field.index)


def fit_correction(past):
    """All base estimates in past must have been made outside their target season."""
    from lightgbm import LGBMRegressor
    if past.empty:
        raise ValueError("Out-of-year calibration data required")
    return LGBMRegressor(objective="regression_l1", n_estimators=65, learning_rate=.045,
                         num_leaves=5, min_child_samples=100, reg_lambda=5.,
                         random_state=17, n_jobs=1, verbosity=-1).fit(
                             past[CAL_INPUTS], past.points - past.base_points)


def adjusted(base, correction, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Invalid correction weight")
    return np.maximum(0., np.asarray(base) + weight*np.clip(correction, -4., 4.))


def predict_v2(bundle, future, history):
    if bundle.get("version") != METHOD:
        raise ValueError("Choose a common_v2 model bundle.")
    if (future.season.min() < bundle["trained_before"] or
            future.cutoff_date.min().normalize() <= bundle["last_result"]):
        raise ValueError("The model was trained beyond this forecast's cutoff.")
    policy = bundle["policy"]
    half = policy["half_life"]
    rows = build_features(future, history, half_lives=(half,) if half else ())
    field = with_rank(rows, ranking(rows, bundle["front"]))
    base = ranking(rank_field(rows, half), bundle["podium"], policy["temperature"])[:, 1]
    recent = reconcile_podium(rows, rows.recent_podium.to_numpy())
    x = point_inputs(bundle["points"], bundle["zero"], field)
    columns = [*EVENT_COLUMNS, "driver_id", "driver", *[c for c in rows if c.endswith("_publication_id")]]
    out = rows[columns].copy()
    out["probability"] = mix_podium(base, recent, policy["recent_weight"])
    out["predicted_points"] = adjusted(x.base_points, bundle["correction"].predict(x[CAL_INPUTS]),
                                       policy["correction_weight"])
    out["podium_model"] = out["points_model"] = METHOD
    out = out.sort_values(["round","probability","predicted_points","driver_id"],
                          ascending=[True,False,False,True])
    out["predicted_top3"] = out.groupby(["series","season","round"]).cumcount().lt(3)
    return out
