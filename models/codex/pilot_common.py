"""Exploratory alternatives, never serialized as production models."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
import joblib

from diagnose_common import OUT, read
from common_model import ROOT, INPUTS, anchor, point_forecasts
from race_calibration import low_points
from review_metrics import ENTRY_KEY, RACE_KEY
from train_common import earlier


def balance(train, test, templates):
    # Equal total weight per discipline, equal races within each discipline.
    n = train.groupby(RACE_KEY).driver_id.transform("size")
    games = (1 / n).groupby(train.series).transform("sum")
    w = len(train) / (4 * games * n)
    models = {}
    for name, group in templates.items():
        y = train.points - (anchor(train) if name == "residual" else 0.)
        models[name] = [clone(m).fit(train[INPUTS], y, sample_weight=w) for m in group]
    est = point_forecasts(models, test)
    return low_points(.5*est["direct"] + .25*est["residual"] + .25*est["smooth"], 6)


def thresholds(train, test):
    # A single binary model predicts Pr(points > t), non-increasing in t.
    cut = np.array([0,1,2,3,4,6,8,10,12,15,18,21,25,30,35,40,50,60], dtype=float)
    def expanded(frame, t):
        return np.column_stack((np.repeat(frame[INPUTS].to_numpy(np.float32), len(t), axis=0),
                                np.tile(t.astype(np.float32), len(frame))))
    y = (train.points.to_numpy()[:,None] > cut).ravel()
    model = LGBMClassifier(n_estimators=150, learning_rate=.06, num_leaves=15,
                           min_child_samples=120, reg_lambda=3., n_jobs=2, verbosity=-1,
                           monotone_constraints=[0]*len(INPUTS)+[-1], random_state=17)
    model.fit(expanded(train, cut), y)
    grid = np.arange(61)
    prob = model.booster_.predict(expanded(test, grid), num_threads=2).reshape(len(test), -1)
    assert np.all(np.diff(prob, axis=1) < 1e-8)
    return prob[:,0], (prob > .5).sum(axis=1)


def main():
    stack = pd.read_pickle(OUT/"_stack.pkl")
    templates = joblib.load(ROOT/"validation.joblib")["points"]
    result = []
    for year in range(2022,2027):
        test = stack[stack.season == year]
        train = earlier(stack, year, test.cutoff_date.min().normalize())
        balanced = balance(train, test, templates)
        prob, median = thresholds(train, test)
        result.append(test[ENTRY_KEY].assign(balanced=balanced, p_score=prob, median_pts=median))
        print("completed", year, flush=True)
    original = read(OUT/"variants.csv")
    out = original.merge(pd.concat(result), on=ENTRY_KEY, validate="one_to_one")
    assert len(out) == len(original)
    out["gate"] = np.where(out.p_score <= .5, 0., out.final)
    out[[*ENTRY_KEY, "balanced", "p_score", "median_pts", "gate"]].to_csv(OUT/"pilot.csv", index=False)


if __name__ == "__main__":
    main()
