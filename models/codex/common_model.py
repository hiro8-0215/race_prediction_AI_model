"""One pooled pre-race ranking and points model for all four series."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from common_form import FEATURES, RANK, build_features
from race_calibration import low_points
from race_model import EVENT_COLUMNS
from review_metrics import RACE_KEY

ROOT = Path("output/common_v1")
METHOD = "common_v1"
RANKERS = {"full": 0., "front": 2., "podium": 8.}


def risk_sets(rows, emphasis):
    # Zero-weight padding, with unclassified entrants remaining in every risk set.
    order = rows.sort_values([*RACE_KEY, "finish", "driver_id"]).reset_index(drop=True)
    races = order.groupby(RACE_KEY, sort=False)
    index = races.ngroup().to_numpy()
    pos = races.cumcount().to_numpy()
    mask = np.zeros((index.max() + 1, pos.max() + 1))
    weights = mask.copy()
    mask[index, pos] = 1
    weights[index, pos] = order.finish.notna() * (1 + emphasis * (pos < 3))
    weights *= (mask.sum(axis=1, keepdims=True) - 1 > np.arange(mask.shape[1]))
    weights /= np.maximum(1, weights.sum(axis=1, keepdims=True))
    return order, (index, pos, mask, weights)


def objective(beta, x, sets, ridge):
    i, j, mask, weight = sets
    scores = mask.copy()
    scores[i, j] = x @ beta
    scores -= scores.max(axis=1, keepdims=True)
    strengths = np.exp(scores) * mask
    denom = np.cumsum(strengths[:, ::-1], axis=1)[:, ::-1].clip(min=1e-100)
    loss = (weight * (np.log(denom) - scores)).sum()
    grad = strengths * np.cumsum(weight / denom, axis=1) - weight
    return loss + .5 * ridge * (beta @ beta), x.T @ grad[i, j] + ridge * beta


def fit_rank(rows, emphasis, *, columns=RANK):
    order, sets = risk_sets(rows, emphasis)
    x = order[list(columns)].to_numpy(float)
    scale = x.std(axis=0).clip(min=.05)
    x /= scale
    result = minimize(objective, np.zeros(x.shape[1]), args=(x, sets, 8.),
                      method="L-BFGS-B", jac=True, options={"maxiter": 250, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def marginals(scores):
    """Exact top-three inclusion under Plackett-Luce, summing over ordered first pairs."""
    if len(scores) <= 3:
        return np.ones(len(scores))
    p = np.exp(np.clip(scores - max(scores), -20, 0))
    p /= p.sum()
    pair = np.outer(p / (1 - p), p)
    np.fill_diagonal(pair, 0.)
    denom = 1 - p[:, None] - p
    np.fill_diagonal(denom, 1.)
    factor = pair / denom
    third = p * (factor.sum() - factor.sum(axis=0) - factor.sum(axis=1))
    return p + pair.sum(axis=0) + third


def ranking(rows, beta, temperature=1., *, columns=RANK):
    scores = rows[list(columns)].to_numpy(float) @ beta
    out = np.empty((len(rows), 3))
    for idx in rows.groupby(RACE_KEY, sort=False).indices.values():
        s = scores[idx]
        out[idx, 0] = s - s.mean()
        out[idx, 1] = marginals(s / temperature)
        out[idx, 2] = 1 + (s[:, None] < s).sum(axis=1) + .5 * ((s[:, None] == s).sum(axis=1) - 1)
    return out


META = ["strength", "chance", "pl_rank"]
INPUTS = [*FEATURES, *META]
POINT_HEADS = ("direct", "residual", "smooth")


def with_rank(rows, rank):
    return rows.assign(**dict(zip(META, rank.T)))


def anchor(rows):
    return .55 * rows.raw_pts + .25 * rows.raw_long + .20 * rows.raw_team


def fit_points(rows, *, inputs=INPUTS, column_fraction=.7):
    from lightgbm import LGBMRegressor

    result = {}
    for name, n, leaves, count in (("direct", 155, 9, 30), ("residual", 110, 7, 45),
                                   ("smooth", 145, 7, 50)):
        y = rows.points - (anchor(rows) if name == "residual" else 0.)
        result[name] = []
        # With every column and every row, these seeds produce identical trees.
        for seed in ((17,) if column_fraction == 1 else (17, 83, 123)):
            model = LGBMRegressor(objective="fair" if name == "smooth" else "regression_l1",
                                  n_estimators=n, learning_rate=.045, num_leaves=leaves,
                                  min_child_samples=count, reg_lambda=2., colsample_bytree=column_fraction,
                                  verbosity=-1, n_jobs=1, random_state=seed)
            model.fit(rows[inputs], y)
            result[name].append(model)
    return result


def point_forecasts(models, rows, *, inputs=INPUTS):
    return {name: np.maximum(0., np.mean([m.predict(rows[inputs]) for m in group], axis=0) +
                             (anchor(rows).to_numpy() if name == "residual" else 0.))
            for name, group in models.items()}


def predict_common(bundle, future, history):
    if (future.season.min() < bundle["trained_before"] or
            future.cutoff_date.min().normalize() <= bundle["last_result"]):
        raise ValueError("The shared model was trained beyond this forecast's cutoff.")
    rows = build_features(future, history)
    policy = bundle["policy"]
    rank = ranking(rows, bundle["rankers"][policy["ranking"]], policy["temperature"])
    meta = ranking(rows, bundle["rankers"]["front"])
    estimates = point_forecasts(bundle["points"], with_rank(rows, meta))
    points = sum(weight * estimates[k] for k, weight in policy["points"].items())
    provenance = [col for col in rows if col.endswith("_publication_id")]
    out = rows[[*EVENT_COLUMNS, "driver_id", "driver", *provenance]].copy()
    out["probability"] = rank[:, 1]
    out["predicted_points"] = low_points(points, policy["limit"])
    out["podium_model"] = out["points_model"] = METHOD
    out = out.sort_values(["round", "probability", "predicted_points", "driver_id"],
                          ascending=[True, False, False, True])
    out["predicted_top3"] = out.groupby(RACE_KEY).cumcount().lt(3)
    return out
