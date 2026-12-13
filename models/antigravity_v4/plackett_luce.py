"""P2 & P3: Plackett-Luce full-order ranking model and 4-series hierarchical pooled model.

Key properties:
- Uses the ENTIRE finishing order (not just binary top-3 vs rest), treating DNF/unclassified
  entrants as right-censored below all classified finishers.
- Strictly convex L2-regularized negative log-likelihood solved via L-BFGS-B with O(n) exact
  analytical gradient (deterministic global optimum, zero seed variance).
- Generates podium probabilities (guaranteed sum = 3.0 per race) and expected/median race points
  from the SAME simulated finishing-order distribution (Gumbel-Max sampling), eliminating
  inconsistency between podium and points forecasts.
- Hierarchical pooled model (P3): learns shared relative weights w_shared across all 4 series
  with equal series weighting, then fits regularized per-series scale alpha_s and residual delta_s
  with prior centered at (alpha_s=1, delta_s=0).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _prepare_races(frame, series_equal_weight=False):
    """Build per-race index arrays sorted by actual finishing order (DNFs censored at tail)."""
    races = []
    if series_equal_weight and "series" in frame.columns:
        counts = frame.groupby("series")[["season", "round"]].apply(
            lambda g: g.drop_duplicates().shape[0], include_groups=False
        ).to_dict()
        # Normalize so each series contributes total weight ~100 races
        series_w = {s: 100.0 / max(c, 1) for s, c in counts.items()}
    else:
        series_w = None

    pos_lookup = pd.Series(np.arange(len(frame), dtype=int), index=frame.index)
    group_cols = ["series", "season", "round"] if "series" in frame.columns else ["season", "round"]
    for key, grp in frame.groupby(group_cols, sort=False):
        n = len(grp)
        if n < 2:
            continue
        finish = pd.to_numeric(grp["finish"], errors="coerce").to_numpy(dtype=float)
        classified = np.isfinite(finish) & (finish > 0)
        n_class = int(classified.sum())
        if n_class == 0:
            continue
        # Sort classified finishers by ascending finish, then DNFs after them.
        sort_key = np.where(classified, finish, 1e9)
        local_order = np.argsort(sort_key, kind="stable")
        global_idx = pos_lookup.loc[grp.index].to_numpy()[local_order]
        # Top K steps (last entrant has trivial log(1)=0 term)
        k_steps = min(n_class, n - 1)
        w = series_w[key[0]] if series_w is not None else 1.0
        races.append((global_idx, k_steps, float(w)))
    return races


def pl_nll_and_grad(w, X, races, l2=15.0, prior_mean=None, prior_l2=None):
    """Exact O(n) Plackett-Luce negative log-likelihood and analytical gradient."""
    scores = X @ w
    nll = 0.0
    grad_scores = np.zeros(len(scores), dtype=float)
    for idx, k_steps, weight in races:
        u = scores[idx]
        u_max = float(np.max(u))
        exp_u = np.exp(u - u_max)
        tail_sum = np.cumsum(exp_u[::-1])[::-1]
        active_tail = tail_sum[:k_steps]
        nll += weight * float(np.sum(np.log(active_tail) - (u[:k_steps] - u_max)))

        # Analytical gradient wrt ordered scores u:
        # dL/du_j = exp_u_j * sum_{k=0}^{min(j, k_steps-1)} (1 / tail_sum_k) - 1[j < k_steps]
        inv_tail = np.zeros(len(u), dtype=float)
        inv_tail[:k_steps] = 1.0 / active_tail
        prefix_inv = np.cumsum(inv_tail)
        g_u = exp_u * prefix_inv
        g_u[:k_steps] -= 1.0
        grad_scores[idx] += weight * g_u

    grad_w = X.T @ grad_scores
    if prior_mean is None:
        nll += 0.5 * l2 * float(np.dot(w, w))
        grad_w += l2 * w
    else:
        diff = w - prior_mean
        reg = prior_l2 if prior_l2 is not None else np.full_like(w, l2)
        nll += 0.5 * float(np.dot(reg * diff, diff))
        grad_w += reg * diff
    return nll, grad_w


def _estimate_points_table(frame, max_field=50):
    """Estimate empirical mean points by finishing rank from training races."""
    df = frame.copy()
    if "scoring_format" in df.columns and df["scoring_format"].notna().any():
        latest_fmt = df.sort_values(["season", "round"])["scoring_format"].iloc[-1]
        sub = df[df["scoring_format"].eq(latest_fmt)]
        if len(sub) >= 120:
            df = sub
    finish = pd.to_numeric(df["finish"], errors="coerce")
    points = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)
    valid = finish.notna() & finish.gt(0)
    by_rank = points[valid].groupby(finish[valid].astype(int)).mean()
    table = np.zeros(max_field, dtype=float)
    for r, val in by_rank.items():
        if 1 <= r <= max_field:
            table[r - 1] = float(val)
    # Fill missing tail ranks monotonically from previous observed rank
    last = table[0]
    for i in range(max_field):
        if (i + 1) not in by_rank.index:
            table[i] = min(last, table[i - 1]) if i > 0 else 0.0
        else:
            last = table[i]
    # Enforce monotone non-increasing expected points with finishing position
    table = np.minimum.accumulate(table)
    return table


def _make_numeric_pipe():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        FunctionTransformer(np.clip, kw_args={"a_min": -4.0, "a_max": 4.0}),
    )


def fit_pl_from_matrix(X, frame, *, l2=25.0, series_equal_weight=False, prior_mean=None, prior_l2=None):
    races = _prepare_races(frame, series_equal_weight=series_equal_weight)
    w0 = np.zeros(X.shape[1], dtype=float) if prior_mean is None else prior_mean.copy()
    result = minimize(
        pl_nll_and_grad,
        w0,
        args=(X, races, l2, prior_mean, prior_l2),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-10},
    )
    return result.x


def fit_plackett_luce(frame, feature_cols, *, l2=30.0):
    cols = [c for c in feature_cols if c in frame.columns and frame[c].notna().any()]
    pipe = _make_numeric_pipe()
    X = pipe.fit_transform(frame[cols])
    weights = fit_pl_from_matrix(X, frame, l2=l2)
    pts_table = _estimate_points_table(frame)
    return {
        "kind": "plackett_luce",
        "columns": cols,
        "pipe": pipe,
        "weights": weights,
        "points_table": pts_table,
    }


def fit_shared_pl(all_series_frame, shared_cols, *, l2=40.0):
    """P3 Step 1: Fit shared 4-series Plackett-Luce weights on scale-invariant relative features."""
    cols = [c for c in shared_cols if c in all_series_frame.columns and all_series_frame[c].notna().any()]
    pipe = _make_numeric_pipe()
    X = pipe.fit_transform(all_series_frame[cols])
    weights = fit_pl_from_matrix(X, all_series_frame, l2=l2, series_equal_weight=True)
    return {"kind": "shared_pl", "columns": cols, "pipe": pipe, "weights": weights}


def fit_pooled_series_pl(series_frame, shared_model, extra_cols=(), *, l2_scale=6.0, l2_delta=60.0):
    """P3 Step 2: Fit hierarchical series-specific scale + residual around shared 4-series PL model."""
    shared_cols = shared_model["columns"]
    X_shared = shared_model["pipe"].transform(series_frame[shared_cols])
    shared_score = X_shared @ shared_model["weights"]

    resid_cols = [c for c in (*shared_cols, *extra_cols) if c in series_frame.columns and series_frame[c].notna().any()]
    # Deduplicate preserving order
    resid_cols = list(dict.fromkeys(resid_cols))
    pipe = _make_numeric_pipe()
    X_resid = pipe.fit_transform(series_frame[resid_cols])
    X_full = np.column_stack([shared_score, X_resid])

    prior_mean = np.zeros(X_full.shape[1], dtype=float)
    prior_mean[0] = 1.0  # Prior: trust the 4-series shared model (alpha_s = 1, delta_s = 0)
    prior_l2 = np.full(X_full.shape[1], l2_delta, dtype=float)
    prior_l2[0] = l2_scale

    weights = fit_pl_from_matrix(X_full, series_frame, prior_mean=prior_mean, prior_l2=prior_l2)
    pts_table = _estimate_points_table(series_frame)
    return {
        "kind": "pooled_pl",
        "shared_model": shared_model,
        "resid_columns": resid_cols,
        "resid_pipe": pipe,
        "weights": weights,
        "points_table": pts_table,
    }


def pl_strength(bundle, frame):
    if bundle["kind"] == "plackett_luce":
        X = bundle["pipe"].transform(frame[bundle["columns"]])
        return X @ bundle["weights"]
    if bundle["kind"] == "pooled_pl":
        shared = bundle["shared_model"]
        X_shared = shared["pipe"].transform(frame[shared["columns"]])
        shared_score = X_shared @ shared["weights"]
        X_resid = bundle["resid_pipe"].transform(frame[bundle["resid_columns"]])
        X_full = np.column_stack([shared_score, X_resid])
        return X_full @ bundle["weights"]
    raise ValueError(f"Unsupported PL bundle kind: {bundle.get('kind')}")


def sample_pl_race_outcomes(frame, scores, points_table, *, for_season=False, n_samples=2500):
    """Exact Gumbel-Max sampling from Plackett-Luce to produce coherent podium probs and points."""
    podium_p = np.zeros(len(frame), dtype=float)
    pred_pts = np.zeros(len(frame), dtype=float)
    group_cols = ["series", "season", "round"] if "series" in frame.columns else ["season", "round"]
    for key, indices in frame.groupby(group_cols, sort=False).indices.items():
        n = len(indices)
        local_scores = np.asarray(scores[indices], dtype=float)
        if n <= 3:
            podium_p[indices] = 1.0
        season_val = int(key[-2])
        round_val = int(key[-1])
        rng = np.random.default_rng(season_val * 10007 + round_val * 97 + 17)
        # Gumbel(0, 1) draws; arg-sorting descending produces exact Plackett-Luce permutations
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=(n_samples, n))
        gumbel = -np.log(-np.log(u))
        order = np.argsort(-(local_scores[None, :] + gumbel), axis=1)
        ranks = np.empty_like(order)
        row_idx = np.arange(n_samples)[:, None]
        ranks[row_idx, order] = np.arange(1, n + 1, dtype=int)[None, :]
        if n > 3:
            podium_p[indices] = (ranks <= 3).mean(axis=0)
        clipped_rank = np.minimum(ranks, len(points_table)) - 1
        sim_pts = points_table[clipped_rank]
        # For season accumulation use unbiased expectation (mean); for single-race MAE use median
        if for_season:
            pred_pts[indices] = sim_pts.mean(axis=0)
        else:
            pred_pts[indices] = np.median(sim_pts, axis=0)
    return podium_p, pred_pts


def pl_predict(bundle, frame, *, for_season=False, n_samples=2500):
    scores = pl_strength(bundle, frame)
    return sample_pl_race_outcomes(frame, scores, bundle["points_table"], for_season=for_season, n_samples=n_samples)
