import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from addons import PRERACE_ADDON_FEATURES, add_prerace_addon_features
from nascar_race import JOINT, sample_cup_race
from plackett_luce import pl_predict
from podium import reconcile_podium

METHODS = ("random_forest", "lightgbm", "mlp", "hybrid")
LINEAR = "linear"
PLACKETT_LUCE = "plackett_luce"
POOLED_PL = "pooled_pl"
BASELINE = "recent_form"
ANCHORED = "form_blend"
SURFACE_FORM = "wrc_surface_form"
PIT_BOOST = "lightgbm_pit_boost"
SEEDS = (21, 42, 84)
CATEGORIES = ("driver_id", "team", "vehicle_make", "vehicle_model", "vehicle_generation", "circuit",
              "course_type", "surface", "scoring_format", "playoff_phase")
# P5: Keep only low-cardinality physical/format categories in OneHot; drop high-cardinality IDs
# (driver_id, team, circuit, vehicle_model, vehicle_make) that overfit small series & team rebrands.
LOW_CARD_CATEGORIES = ("course_type", "surface", "vehicle_generation", "scoring_format", "playoff_phase")
EVENT_VALUES = ("distance_km", "course_length_km", "turns_per_km", "has_sprint", "pit_boost")
CORE_ELO_FEATURES = ("core_elo_fast", "core_elo_slow", "core_elo_terrain", "core_elo_edge")
SHARED_RELATIVE_FEATURES = (
    "rel_elo_fast", "rel_elo_slow", "rel_elo_terrain",
    "rel_recent_quality", "rel_long_quality", "rel_exp_quality",
    "rel_recent_podium", "rel_recent_points",
    "rel_team_quality", "rel_team_edge",
    "rel_circuit_quality", "rel_track_quality",
    "rel_experience", "rel_absence",
)
FEATURES = [*CATEGORIES, *EVENT_VALUES, "starts", "days_since_race", "season_starts",
            "season_points", "season_podium", "career_quality", "recent_points", "recent_podium", "recent_quality",
            "recent_win", "last_quality", "long_points", "long_podium", "long_quality",
            "exp_points", "exp_podium", "exp_quality",
            "track_quality", "track_points",
            "circuit_quality", "team_points", "team_quality", "team_podium", "opponent_quality", "field_quality_rank",
            "field_points_rank", "field_podium_rank",
            "field_points_edge", "field_quality_edge", "team_points_edge",
            *CORE_ELO_FEATURES, *SHARED_RELATIVE_FEATURES, *PRERACE_ADDON_FEATURES,
            "form_baseline", "points_baseline"]
SCALES = {"f1": 33, "wrc": 35, "formula_e": 29, "nascar": 80}


def grouped_mean(data, field, value):
    return data.groupby(field, sort=False)[value].mean()


def _exp_decay_stats(history, group_cols, cutoff, half_life_days, max_rows):
    if history.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty
    recent = history.groupby(group_cols, sort=False).tail(max_rows).copy()
    age = (cutoff - recent["event_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
    w = np.exp2(-age / half_life_days)
    recent["_w"] = w
    recent["_wpodium"] = w * recent["podium"].to_numpy(dtype=float)
    recent["_wpoints"] = w * recent["points"].to_numpy(dtype=float)
    grouped = recent.groupby(group_cols, sort=False)[["_w", "_wpodium", "_wpoints"]].sum()
    eff_n = grouped["_w"]
    return eff_n, grouped["_wpodium"] / eff_n, grouped["_wpoints"] / eff_n


def surface_form(target, history):
    surface_history = history.dropna(subset="surface")
    by_driver = ["driver_id", "surface"]
    by_team = ["team", "surface"]
    cutoff = target["cutoff_date"].iloc[0]
    driver_n_s, driver_pod_s, driver_pts_s = _exp_decay_stats(surface_history, by_driver, cutoff, 270.0, 16)
    team_n_s, team_pod_s, team_pts_s = _exp_decay_stats(
        surface_history.dropna(subset="team"), by_team, cutoff, 365.0, 32)
    surface = surface_history.groupby("surface", sort=False).tail(100).groupby("surface", sort=False)
    driver_key = pd.MultiIndex.from_frame(target[by_driver])
    team_key = pd.MultiIndex.from_frame(target[by_team])
    driver_n = driver_n_s.reindex(driver_key, fill_value=0.0).to_numpy()
    team_n = team_n_s.reindex(team_key, fill_value=0.0).to_numpy()
    for signal, recent, d_stat, t_stat in (
        ("podium", "form_baseline", driver_pod_s, team_pod_s),
        ("points", "points_baseline", driver_pts_s, team_pts_s),
    ):
        overall = target[recent].to_numpy(dtype=float)
        series_prior = target.surface.map(surface[signal].mean()).fillna(history[signal].mean()).fillna(target[recent])
        team_mean = t_stat.reindex(team_key).fillna(0.0).to_numpy()
        team_prior = (team_n * team_mean + 6.0 * series_prior.to_numpy(dtype=float)) / (team_n + 6.0)
        driver_mean = d_stat.reindex(driver_key).fillna(0.0).to_numpy()
        mixed_prior = 0.65 * overall + 0.35 * team_prior
        pooled = (driver_n * driver_mean + 4.5 * mixed_prior) / (driver_n + 4.5)
        target[f"surface_form_{signal}"] = np.where(target.surface.eq("(unknown)"), overall, pooled)


def _compute_core_elo(entries, history):
    """Common Tier-0 Elo computed strictly from past finishing order (event_date < cutoff)."""
    terrain_col = "surface" if entries.series.iloc[0] == "wrc" else "course_type"
    source = history.sort_values(["event_date", "season", "round", "driver_id"])
    races = iter(source.groupby(["event_date", "season", "round"], sort=False))
    current = next(races, None)
    tables = ({}, {}, {})

    def read(tbl, key, date, half_life):
        val, then = tbl.get(key, (0.0, date))
        return val * np.exp2(-(date - then).days / half_life)

    def update(race):
        date = race.event_date.iloc[0]
        codes = race.driver_id.to_numpy()
        finish = race.finish.to_numpy(dtype=float)
        terr = str(race[terrain_col].iloc[0]) if terrain_col in race and pd.notna(race[terrain_col].iloc[0]) else "unknown"
        place = np.where(np.isfinite(finish) & (finish > 0), finish, len(race) + 1)
        observed = (place[:, None] < place[None, :]) + 0.5 * (place[:, None] == place[None, :])
        for tbl, keys, rate, life in zip(tables, (codes, codes, [(c, terr) for c in codes]),
                                         (1.05, 0.44, 0.85), (155.0, 430.0, 380.0), strict=True):
            prior = np.array([read(tbl, key, date, life) for key in keys])
            diff = observed - expit(prior[:, None] - prior[None, :])
            updated = prior + rate * diff.sum(axis=1) / max(len(race) - 1, 1)
            for key, value in zip(keys, updated, strict=True):
                tbl[key] = (float(value), date)

    out = pd.DataFrame(index=entries.index, columns=["core_elo_fast", "core_elo_slow", "core_elo_terrain"], dtype=float)
    for cutoff, grp in entries.groupby("cutoff_date", sort=True):
        while current is not None and current[0][0] < cutoff:
            update(current[1])
            current = next(races, None)
        terr_series = grp[terrain_col].astype("string").fillna("unknown") if terrain_col in grp else pd.Series("unknown", index=grp.index)
        vals = [
            (read(tables[0], did, cutoff, 155.0),
             read(tables[1], did, cutoff, 430.0),
             read(tables[2], (did, str(terr)), cutoff, 380.0))
            for did, terr in zip(grp.driver_id, terr_series, strict=True)
        ]
        out.loc[grp.index, ["core_elo_fast", "core_elo_slow", "core_elo_terrain"]] = vals
    grp_key = [entries.season, entries["round"]]
    out["core_elo_edge"] = out["core_elo_fast"] - out["core_elo_fast"].groupby(grp_key).transform("mean")
    return out


def feature_rows(entries, history, *, precomputed_elo=None):
    """The caller supplies only results published before the forecast cutoff."""
    target = entries.copy()
    for column in (*CATEGORIES, *EVENT_VALUES):
        if column not in target:
            target[column] = np.nan
    for column in CATEGORIES:
        target[column] = target[column].astype("string").fillna("(unknown)").astype(object)
    target["field_size"] = target.groupby(["season", "round"]).driver_id.transform("size")
    # A completed race with an unclassified driver is a poor performance, not a missing form observation.
    prior = history.copy()
    sizes = prior.groupby(["season", "round"]).driver_id.transform("size")
    prior["quality"] = (1 - (prior.finish - 1) / sizes).clip(0, 1).fillna(0)
    prior["win"] = prior.finish.eq(1)
    short = prior.groupby("driver_id", sort=False).tail(6)
    long = prior.groupby("driver_id", sort=False).tail(16)
    this_season = prior[prior.season.eq(target.season.iloc[0])]
    latest = prior.drop_duplicates("driver_id", keep="last").set_index("driver_id")
    target["starts"] = target.driver_id.map(prior.groupby("driver_id").size()).fillna(0)
    target["days_since_race"] = (target.cutoff_date - target.driver_id.map(latest.event_date)).dt.days
    target["season_starts"] = target.driver_id.map(this_season.groupby("driver_id").size()).fillna(0)
    target["last_quality"] = target.driver_id.map(latest.quality)
    for prefix, sample, signals in (
        ("career", prior, ("quality",)), ("season", this_season, ("points", "podium")),
        ("recent", short, ("points", "podium", "quality", "win")),
        ("long", long, ("points", "podium", "quality")),
    ):
        for signal in signals:
            target[f"{prefix}_{signal}"] = target.driver_id.map(grouped_mean(sample, "driver_id", signal))
    team = prior.dropna(subset="team").assign(team=lambda rows: rows.team.astype(str)).groupby("team", sort=False).tail(16)
    for signal in ("points", "quality", "podium"):
        target[f"team_{signal}"] = target.team.map(grouped_mean(team, "team", signal))
    terrain = "surface" if target.series.iloc[0] == "wrc" else "course_type"
    for key, prefix, signals in ((terrain, "track", ("points", "quality")),
                                  ("circuit", "circuit", ("quality",))):
        reference = prior.dropna(subset=key).assign(**{key: lambda rows: rows[key].astype(str)})
        reference = reference.groupby(["driver_id", key], sort=False).tail(12)
        index = pd.MultiIndex.from_frame(target[["driver_id", key]])
        for signal in signals:
            values = reference.groupby(["driver_id", key])[signal].mean()
            target[f"{prefix}_{signal}"] = values.reindex(index).to_numpy()
    target["opponent_quality"] = target.groupby(["season", "round"]).recent_quality.transform("mean")
    target["field_quality_rank"] = target.groupby(["season", "round"]).recent_quality.rank(ascending=False, pct=True)
    target["field_points_rank"] = target.groupby(["season", "round"]).recent_points.rank(ascending=False, pct=True)
    target["field_podium_rank"] = target.groupby(["season", "round"]).recent_podium.rank(ascending=False, pct=True)
    if not long.empty:
        cutoff_ts = target["cutoff_date"].iloc[0]
        exp_frame = long.copy()
        exp_age = (cutoff_ts - exp_frame["event_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        exp_rank = exp_frame.groupby("driver_id", sort=False).cumcount(ascending=False).to_numpy(dtype=float)
        exp_w = np.exp2(-exp_rank / 4.0 - exp_age / 240.0)
        exp_frame["_w"] = exp_w
        for sig in ("points", "podium", "quality"):
            exp_frame[f"_w_{sig}"] = exp_w * exp_frame[sig].to_numpy(dtype=float)
        exp_sum = exp_frame.groupby("driver_id", sort=False)[["_w", "_w_points", "_w_podium", "_w_quality"]].sum()
        for sig in ("points", "podium", "quality"):
            target[f"exp_{sig}"] = target.driver_id.map(exp_sum[f"_w_{sig}"] / exp_sum["_w"])
    else:
        for sig in ("points", "podium", "quality"):
            target[f"exp_{sig}"] = np.nan
    field_pts_mean = target.groupby(["season", "round"]).recent_points.transform("mean")
    target["field_points_edge"] = target.recent_points - field_pts_mean
    target["field_quality_edge"] = target.recent_quality - target.opponent_quality
    target["team_points_edge"] = target.recent_points - target.team_points
    field_prior = 3 / target.field_size
    target["form_baseline"] = target.recent_podium.fillna(target.team_podium).fillna(field_prior)
    target["points_baseline"] = target.recent_points.fillna(target.team_points).fillna(prior.points.mean()).fillna(0)
    if precomputed_elo is not None:
        for col in CORE_ELO_FEATURES:
            target[col] = precomputed_elo.loc[target.index, col].to_numpy()
    else:
        elo = _compute_core_elo(target, prior)
        for col in CORE_ELO_FEATURES:
            target[col] = elo[col].to_numpy()
    # P3: Within-race standardized common relative features (scale-invariant across all 4 series)
    race_grp = [target["season"], target["round"]]

    def _race_z(series_vals):
        s = pd.to_numeric(series_vals, errors="coerce")
        med = s.groupby(race_grp).transform("median").fillna(0.0)
        filled = s.fillna(med)
        mean = filled.groupby(race_grp).transform("mean")
        std = filled.groupby(race_grp).transform("std").fillna(0.0)
        z = np.where(std > 1e-6, (filled - mean) / std, 0.0)
        return np.clip(z, -3.5, 3.5)

    rel_sources = (
        ("rel_elo_fast", target["core_elo_fast"]),
        ("rel_elo_slow", target["core_elo_slow"]),
        ("rel_elo_terrain", target["core_elo_terrain"]),
        ("rel_recent_quality", target["recent_quality"]),
        ("rel_long_quality", target["long_quality"]),
        ("rel_exp_quality", target["exp_quality"]),
        ("rel_recent_podium", target["form_baseline"]),
        ("rel_recent_points", target["points_baseline"]),
        ("rel_team_quality", target["team_quality"]),
        ("rel_team_edge", target["recent_quality"] - target["team_quality"]),
        ("rel_circuit_quality", target["circuit_quality"]),
        ("rel_track_quality", target["track_quality"]),
        ("rel_experience", np.log1p(target["starts"].clip(lower=0))),
        ("rel_absence", np.log1p(target["days_since_race"].clip(lower=0, upper=365))),
    )
    for dst, raw_vals in rel_sources:
        target[dst] = _race_z(raw_vals)
    add_prerace_addon_features(target, prior)
    if target.series.iloc[0] == "wrc":
        surface_form(target, prior)
    if target.series.iloc[0] == "nascar":
        prior_in_season = this_season.groupby("driver_id").points.max()
        target["cup_eligible"] = target.driver_id.map(prior_in_season).fillna(1).gt(0)
        if "points_eligible" in target:
            target["cup_eligible"] = target.points_eligible.fillna(target.cup_eligible).astype(bool)
    return target


def build_features(results):
    elo = _compute_core_elo(results, results)
    return pd.concat([feature_rows(group, results[results.event_date < cutoff], precomputed_elo=elo)
                      for (_, cutoff), group in results.groupby(["season", "cutoff_date"], sort=True)],
                     ignore_index=True)


def make_preprocessor(frame, method, *, use_pit_boost=False):
    # P5: Never OneHot-encode high-cardinality IDs (driver_id/team/circuit/vehicle_model).
    categories = [column for column in LOW_CARD_CATEGORIES if column in frame and frame[column].nunique() > 1]
    numeric = [column for column in FEATURES if column not in CATEGORIES and column in frame and frame[column].notna().any()]
    if not use_pit_boost and "pit_boost" in numeric:
        numeric.remove("pit_boost")
    if method in ("mlp", LINEAR):
        numeric_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     FunctionTransformer(np.clip, kw_args={"a_min": -4.0, "a_max": 4.0}))
    else:
        numeric_pipe = SimpleImputer(strategy="median", add_indicator=True)
    if method == LINEAR:
        return ColumnTransformer([("numeric", numeric_pipe, numeric)])
    return ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore", min_frequency=3), categories),
                              ("numeric", numeric_pipe, numeric)])


def fit_family(frame, method, seeds=SEEDS):
    prep = make_preprocessor(frame, method, use_pit_boost=method == PIT_BOOST)
    scale = SCALES[frame.series.iloc[0]]
    baseline_pts = frame.points_baseline.to_numpy(dtype=float)
    residual_points = (frame.points.to_numpy(dtype=float) - baseline_pts) / scale
    matrix = prep.fit_transform(frame)
    if method in (LINEAR, "mlp") and hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    run_seeds = (seeds[0],) if method == LINEAR else tuple(seeds)
    classifiers, regressors, mean_regressors = [], [], []
    with threadpool_limits(limits=2):
        for seed in run_seeds:
            regression_mean = None
            if method == "random_forest":
                settings = dict(n_estimators=90, min_samples_leaf=8, max_features=0.75, random_state=seed, n_jobs=2)
                clf, reg = RandomForestClassifier(**settings), RandomForestRegressor(**settings)
            elif method in ("lightgbm", PIT_BOOST):
                common = dict(n_estimators=130, learning_rate=0.035, num_leaves=11, min_child_samples=20,
                              feature_fraction=0.85, subsample=0.85, subsample_freq=1,
                              reg_lambda=2.5, random_state=seed, n_jobs=2, verbosity=-1)
                clf = LGBMClassifier(reg_alpha=0.2, **common)
                reg = LGBMRegressor(objective="regression_l1", reg_alpha=0.5, **common)
                regression_mean = LGBMRegressor(objective="regression", reg_alpha=0.2, **common)
            elif method == "mlp":
                # P5: Stable regularized MLP without race-blind random early-stopping split
                settings = dict(hidden_layer_sizes=(32, 16), alpha=0.5, batch_size=64, max_iter=180,
                                learning_rate_init=0.002, early_stopping=False, random_state=seed)
                clf, reg = MLPClassifier(**settings), MLPRegressor(**settings)
            elif method == LINEAR:
                clf = LogisticRegression(C=0.15, max_iter=500)
                reg = HuberRegressor(alpha=25.0, max_iter=400)
                regression_mean = Ridge(alpha=50.0)
            else:
                raise ValueError(f"Unsupported family {method}.")
            clf.fit(matrix, frame.podium)
            reg.fit(matrix, residual_points)
            classifiers.append(clf)
            regressors.append(reg)
            if regression_mean is not None:
                regression_mean.fit(matrix, residual_points)
                mean_regressors.append(regression_mean)
    return {
        "kind": "multi_seed",
        "prep": prep,
        "classifiers": classifiers,
        "regressors": regressors,
        "mean_regressors": mean_regressors,
        "scale": scale,
        "residual_mode": True,
        "dense": method in (LINEAR, "mlp"),
    }


def family_predict(bundle, frame, *, for_season=False):
    if isinstance(bundle, dict) and bundle.get("kind") == "multi_seed":
        prep = bundle["prep"]
        scale = bundle["scale"]
        matrix = prep.transform(frame)
        if bundle.get("dense") and hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        regs = bundle["mean_regressors"] if (for_season and bundle["mean_regressors"]) else bundle["regressors"]
        with threadpool_limits(limits=2):
            probs = [
                clf.booster_.predict(matrix, num_threads=2) if isinstance(clf, LGBMClassifier)
                else clf.predict_proba(matrix)[:, 1]
                for clf in bundle["classifiers"]
            ]
            pts = [
                reg.booster_.predict(matrix, num_threads=2) if isinstance(reg, LGBMRegressor)
                else reg.predict(matrix)
                for reg in regs
            ]
        probability = np.mean(probs, axis=0)
        points = np.mean(pts, axis=0)
        predicted_points = frame.points_baseline.to_numpy(dtype=float) + points * scale if bundle["residual_mode"] else points * scale
        return np.clip(probability, 0.001, 0.999), np.clip(predicted_points, 0, scale)
    if len(bundle) == 6:
        prep, classifier, regressor, mean_regressor, scale, residual_mode = bundle
    elif len(bundle) == 5:
        prep, classifier, regressor, scale, residual_mode = bundle
        mean_regressor = None
    else:
        prep, classifier, regressor, scale = bundle
        mean_regressor, residual_mode = None, False
    active_regressor = mean_regressor if (for_season and mean_regressor is not None) else regressor
    matrix = prep.transform(frame)
    if isinstance(classifier, LogisticRegression) and hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    with threadpool_limits(limits=2):
        if isinstance(classifier, LGBMClassifier):
            probability = classifier.booster_.predict(matrix, num_threads=2)
            points = active_regressor.booster_.predict(matrix, num_threads=2)
        else:
            probability = classifier.predict_proba(matrix)[:, 1]
            points = active_regressor.predict(matrix)
    if residual_mode:
        predicted_points = frame.points_baseline.to_numpy(dtype=float) + points * scale
    else:
        predicted_points = points * scale
    return np.clip(probability, 0.001, 0.999), np.clip(predicted_points, 0, scale)


def fit_nascar_joint(frame):
    prep = make_preprocessor(frame, "lightgbm")
    transformed = prep.fit_transform(frame)
    finish = (0.5 - (frame.finish.fillna(frame.field_size) - 1) / frame.field_size) * 3
    available = frame.stage_points.notna()
    settings = dict(n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=18,
                    reg_lambda=1.0, random_state=21, n_jobs=2, verbosity=-1)
    finishing = LGBMRegressor(**settings).fit(transformed, finish)
    stage = LGBMRegressor(**settings).fit(transformed[available.to_numpy()], frame.loc[available, "stage_points"] / 5)
    return prep, finishing, stage


def joint_strengths(bundle, frame):
    prep, finish, stage = bundle
    transformed = prep.transform(frame)
    return finish.booster_.predict(transformed, num_threads=2), stage.booster_.predict(transformed, num_threads=2)


def joint_race_prediction(bundle, frame, trials=500):
    finishing, stage = joint_strengths(bundle, frame)
    p, points = np.zeros(len(frame)), np.zeros(len(frame))
    for (year, round_no), indices in frame.groupby(["season", "round"], sort=False).indices.items():
        field = frame.iloc[indices]
        rng = np.random.default_rng(int(year) * 100 + int(round_no))
        present = np.ones((trials, len(field)), dtype=bool)
        finalists = field.cup_finalist.to_numpy() if "cup_finalist" in field else None
        race = sample_cup_race(year, round_no, field.event.iloc[0], finishing[indices], stage[indices], present,
                               field.cup_eligible.to_numpy(), rng, finalists=finalists)
        p[indices] = ((race.finishes > 0) & (race.finishes <= 3)).mean(axis=0)
        points[indices] = race.points.mean(axis=0)
    return p, points


def forecast_values(bundles, frame, weights, anchor=None, *, coherent=True, for_season=False):
    values = {method: family_predict(bundle, frame, for_season=for_season)
              for method, bundle in bundles.items()
              if method not in (JOINT, PLACKETT_LUCE, POOLED_PL)}
    if JOINT in bundles:
        values[JOINT] = joint_race_prediction(bundles[JOINT], frame)
    for pl_name in (PLACKETT_LUCE, POOLED_PL):
        if pl_name in bundles:
            values[pl_name] = pl_predict(bundles[pl_name], frame, for_season=for_season)
    values[BASELINE] = (frame.form_baseline.to_numpy(), frame.points_baseline.to_numpy())
    if "surface_form_podium" in frame:
        values[SURFACE_FORM] = (frame.surface_form_podium.to_numpy(), frame.surface_form_points.to_numpy())
    if {"lightgbm", "mlp"}.issubset(values):
        values["hybrid"] = tuple(w * a + (1 - w) * b for w, a, b in
                                 zip(weights, values["lightgbm"], values["mlp"], strict=True))
    if anchor is not None:
        values[ANCHORED] = tuple(weight * values[model][i] + (1 - weight) * values[BASELINE][i]
                                 for i, (model, weight) in enumerate(anchor))
    if not coherent:
        return values
    return {method: (reconcile_podium(frame, probability), points)
            for method, (probability, points) in values.items()}


def point_error(expected, actual):
    return float(np.abs(np.asarray(expected) - np.asarray(actual)).mean())


def hit_rate(frame, probability, points):
    ranks = frame.assign(probability=probability, prediction=points).sort_values(
        ["season", "round", "probability", "prediction", "driver_id"], ascending=[True, True, False, False, True])
    return float(ranks.groupby(["season", "round"], sort=False).head(3).podium.mean())


def choose_weights(validation):
    # Score only predictions made by a model fitted on earlier seasons.
    candidates = (0.25, 0.5, 0.75, 0.9, 1.0)
    classifier = min(candidates, key=lambda w: (
        np.square(validation.podium - reconcile_podium(
            validation, w * validation.lightgbm_p + (1 - w) * validation.mlp_p)).mean(), abs(w - 0.5)))
    regressor = min(candidates, key=lambda w: (
        point_error(w * validation.lightgbm_pts + (1 - w) * validation.mlp_pts, validation.points), abs(w - 0.5)))
    return classifier, regressor


def choose_anchor(validation):
    base_models = [m for m in (*METHODS[:3], LINEAR, PLACKETT_LUCE, POOLED_PL) if f"{m}_p" in validation]
    candidates = [(method, weight) for method in base_models for weight in (0.15, 0.35, 0.6)]
    classifier = min(candidates, key=lambda item: np.square(
        validation.podium - reconcile_podium(validation, item[1] * validation[f"{item[0]}_p"]
                                            + (1 - item[1]) * validation[f"{BASELINE}_p"])).mean())
    regressor = min(candidates, key=lambda item: point_error(
        item[1] * validation[f"{item[0]}_pts"] + (1 - item[1]) * validation[f"{BASELINE}_pts"], validation.points))
    return classifier, regressor
