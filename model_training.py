import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from nascar_race import JOINT, sample_cup_race
from podium import reconcile_podium

METHODS = ("random_forest", "lightgbm", "mlp", "hybrid")
BASELINE = "recent_form"
ANCHORED = "form_blend"
SURFACE_FORM = "wrc_surface_form"
PIT_BOOST = "lightgbm_pit_boost"
RACE_POINTS_L1 = ("lightgbm_l1", "lightgbm_residual_l1")
RACE_POINTS_RESIDUAL_L2 = "lightgbm_residual_l2"
WRC_RACE_POINTS_FORM = "lightgbm_residual_l1_wrc_form"
WRC_FORM_FEATURES = ("exp_points", "exp_podium", "exp_quality", "field_points_edge", "field_quality_edge", "team_points_edge")
CATEGORIES = ("driver_id", "team", "vehicle_make", "vehicle_model", "vehicle_generation", "circuit",
              "course_type", "surface", "scoring_format", "playoff_phase")
EVENT_VALUES = ("distance_km", "course_length_km", "turns_per_km", "has_sprint", "pit_boost")
FEATURES = [*CATEGORIES, *EVENT_VALUES, "starts", "days_since_race", "season_starts",
            "season_points", "season_podium", "career_quality", "recent_points", "recent_podium", "recent_quality",
            "recent_win", "last_quality", "long_points", "long_podium", "long_quality", "track_quality", "track_points",
            "circuit_quality", "team_points", "team_quality", "team_podium", "opponent_quality", "field_quality_rank",
            "field_points_rank", "field_podium_rank",
            "form_baseline", "points_baseline"]
SCALES = {"f1": 33, "wrc": 35, "formula_e": 29, "nascar": 80}


def grouped_mean(data, field, value):
    return data.groupby(field, sort=False)[value].mean()


def surface_form(target, history):
    surface_history = history.dropna(subset="surface")
    by_driver = ["driver_id", "surface"]
    by_team = ["team", "surface"]
    driver = surface_history.groupby(by_driver, sort=False).tail(12).groupby(by_driver, sort=False)
    team = surface_history.dropna(subset="team").groupby(by_team, sort=False).tail(32).groupby(by_team, sort=False)
    surface = surface_history.groupby("surface", sort=False).tail(100).groupby("surface", sort=False)
    driver_key = pd.MultiIndex.from_frame(target[by_driver])
    team_key = pd.MultiIndex.from_frame(target[by_team])
    driver_n = driver.size().reindex(driver_key, fill_value=0).to_numpy()
    team_n = team.size().reindex(team_key, fill_value=0).to_numpy()
    for signal, recent in (("podium", "form_baseline"), ("points", "points_baseline")):
        overall = target[recent].to_numpy()
        series_prior = target.surface.map(surface[signal].mean()).fillna(history[signal].mean()).fillna(target[recent])
        team_mean = team[signal].mean().reindex(team_key).fillna(0).to_numpy()
        team_prior = (team_n * team_mean + 12 * series_prior.to_numpy()) / (team_n + 12)
        driver_mean = driver[signal].mean().reindex(driver_key).fillna(0).to_numpy()
        mixed_prior = 0.6 * overall + 0.4 * team_prior
        pooled = (driver_n * driver_mean + 6 * mixed_prior) / (driver_n + 6)
        target[f"surface_form_{signal}"] = np.where(target.surface.eq("(unknown)"), overall, pooled)


def add_wrc_form(target, long, cutoff):
    age = (cutoff - long.event_date).dt.days.clip(lower=0)
    rank = long.groupby("driver_id", sort=False).cumcount(ascending=False)
    weights = np.exp2(-rank / 4.0 - age / 240.0)
    totals = weights.groupby(long.driver_id, sort=False).sum()
    for signal in ("points", "podium", "quality"):
        weighted = (long[signal] * weights).groupby(long.driver_id, sort=False).sum()
        target[f"exp_{signal}"] = target.driver_id.map(weighted / totals)
    field_mean = target.groupby(["season", "round"]).recent_points.transform("mean")
    target["field_points_edge"] = target.recent_points - field_mean
    target["field_quality_edge"] = target.recent_quality - target.opponent_quality
    target["team_points_edge"] = target.recent_points - target.team_points


def feature_rows(entries, history, *, wrc_form=False):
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
    field_prior = 3 / target.field_size
    target["form_baseline"] = target.recent_podium.fillna(target.team_podium).fillna(field_prior)
    target["points_baseline"] = target.recent_points.fillna(target.team_points).fillna(prior.points.mean()).fillna(0)
    if target.series.iloc[0] == "wrc":
        surface_form(target, prior)
        if wrc_form:
            add_wrc_form(target, long, target.cutoff_date.iloc[0])
    if target.series.iloc[0] == "nascar":
        prior_in_season = this_season.groupby("driver_id").points.max()
        target["cup_eligible"] = target.driver_id.map(prior_in_season).fillna(1).gt(0)
        if "points_eligible" in target:
            target["cup_eligible"] = target.points_eligible.fillna(target.cup_eligible).astype(bool)
    return target


def build_features(results, *, wrc_form=False):
    return pd.concat([feature_rows(group, results[results.event_date < cutoff], wrc_form=wrc_form)
                      for (_, cutoff), group in results.groupby(["season", "cutoff_date"], sort=True)],
                     ignore_index=True)


def make_preprocessor(frame, method, *, use_pit_boost=False, extra_numeric=()):
    categories = [column for column in CATEGORIES if frame[column].nunique() > 1]
    numeric = [column for column in FEATURES if column not in CATEGORIES and frame[column].notna().any()]
    numeric.extend(column for column in extra_numeric if frame[column].notna().any())
    if not use_pit_boost and "pit_boost" in numeric:
        numeric.remove("pit_boost")
    if method == "mlp":
        numeric_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     FunctionTransformer(np.clip, kw_args={"a_min": -4.0, "a_max": 4.0}))
    else:
        numeric_pipe = SimpleImputer(strategy="median", add_indicator=True)
    return ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore", min_frequency=3), categories),
                              ("numeric", numeric_pipe, numeric)])


def lightgbm_settings(seed):
    return dict(n_estimators=150, learning_rate=0.035, num_leaves=15, min_child_samples=18,
                feature_fraction=0.85, reg_lambda=1.0, random_state=seed, n_jobs=2, verbosity=-1)


def fit_race_points(frame, methods, seed=21):
    prep = make_preprocessor(frame, "lightgbm")
    matrix = prep.fit_transform(frame)
    scale = SCALES[frame.series.iloc[0]]
    bundles = {}
    with threadpool_limits(limits=2):
        for method in methods:
            model_prep, model_matrix = prep, matrix
            if method == WRC_RACE_POINTS_FORM:
                model_prep = make_preprocessor(frame, "lightgbm", extra_numeric=WRC_FORM_FEATURES)
                model_matrix = model_prep.fit_transform(frame)
            residual = method in (RACE_POINTS_L1[1], RACE_POINTS_RESIDUAL_L2, WRC_RACE_POINTS_FORM)
            baseline = frame.points_baseline.to_numpy() if residual else 0
            target = (frame.points.to_numpy() - baseline) / scale
            objective = "regression" if method == RACE_POINTS_RESIDUAL_L2 else "regression_l1"
            regressor = LGBMRegressor(objective=objective, **lightgbm_settings(seed)).fit(model_matrix, target)
            bundles[method] = (model_prep, regressor, scale, residual)
    return bundles


def race_point_values(bundle, frame):
    prep, regressor, scale, residual = bundle
    baseline = frame.points_baseline.to_numpy() if residual else 0
    prediction = regressor.booster_.predict(prep.transform(frame), num_threads=2)
    return np.clip(baseline + prediction * scale, 0, scale)


def fit_family(frame, method, seed=21):
    prep = make_preprocessor(frame, method, use_pit_boost=method == PIT_BOOST)
    scale = SCALES[frame.series.iloc[0]]
    points = frame.points.to_numpy() / scale
    if method == "random_forest":
        settings = dict(n_estimators=140, min_samples_leaf=5, max_features=0.75, random_state=seed, n_jobs=2)
        classification, regression = RandomForestClassifier(**settings), RandomForestRegressor(**settings)
    elif method in ("lightgbm", PIT_BOOST):
        settings = lightgbm_settings(seed)
        classification, regression = LGBMClassifier(**settings), LGBMRegressor(**settings)
    elif method == "mlp":
        settings = dict(hidden_layer_sizes=(32, 16), alpha=0.12, batch_size=128, max_iter=130,
                        learning_rate_init=0.002, n_iter_no_change=14, random_state=seed)
        classification, regression = MLPClassifier(**settings), MLPRegressor(**settings)
    else:
        raise ValueError(f"Unsupported family {method}.")
    matrix = prep.fit_transform(frame)
    with threadpool_limits(limits=2):
        classification.fit(matrix, frame.podium)
        regression.fit(matrix, points)
    return prep, classification, regression, scale


def family_predict(bundle, frame):
    prep, classifier, regressor, scale = bundle
    matrix = prep.transform(frame)
    with threadpool_limits(limits=2):
        # Keeping the same ndarray/sparse representation used for fitting also serves unknown categories.
        if isinstance(classifier, LGBMClassifier):
            probability = classifier.booster_.predict(matrix, num_threads=2)
            points = regressor.booster_.predict(matrix, num_threads=2)
        else:
            probability = classifier.predict_proba(matrix)[:, 1]
            points = regressor.predict(matrix)
    return np.clip(probability, 0.001, 0.999), np.clip(points * scale, 0, scale)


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


def forecast_values(bundles, frame, weights, anchor=None, *, coherent=True):
    values = {method: family_predict(bundle, frame) for method, bundle in bundles.items() if method != JOINT}
    if JOINT in bundles:
        values[JOINT] = joint_race_prediction(bundles[JOINT], frame)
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
    # Score only predictions made by a model fitted on earlier seasons. Endpoints
    # remain available as separately reported single-family candidates.
    candidates = (0.25, 0.5, 0.75)
    classifier = min(candidates, key=lambda w: (
        np.square(validation.podium - reconcile_podium(
            validation, w * validation.lightgbm_p + (1 - w) * validation.mlp_p)).mean(), abs(w - 0.5)))
    regressor = min(candidates, key=lambda w: (
        point_error(w * validation.lightgbm_pts + (1 - w) * validation.mlp_pts, validation.points), abs(w - 0.5)))
    return classifier, regressor


def choose_anchor(validation):
    candidates = [(method, weight) for method in METHODS[:3] for weight in (0.15, 0.35, 0.6)]
    classifier = min(candidates, key=lambda item: np.square(
        validation.podium - reconcile_podium(validation, item[1] * validation[f"{item[0]}_p"]
                                            + (1 - item[1]) * validation[f"{BASELINE}_p"])).mean())
    regressor = min(candidates, key=lambda item: point_error(
        item[1] * validation[f"{item[0]}_pts"] + (1 - item[1]) * validation[f"{BASELINE}_pts"], validation.points))
    return classifier, regressor
