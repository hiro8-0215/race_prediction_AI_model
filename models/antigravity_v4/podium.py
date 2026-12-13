import numpy as np
from scipy.special import expit, logit


def podium_marginals(frame, scores):
    """Convert a score per entrant into marginals for a three-place podium."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Podium scoring requires one finite value per entrant.")
    values = np.empty(len(frame))
    for indices in frame.groupby(["series", "season", "round"], sort=False).indices.values():
        local = scores[indices]
        if len(local) <= 3:
            values[indices] = 1
            continue
        target = logit(3 / len(local))
        low, high = target - local.max(), target - local.min()
        for _ in range(48):
            shift = (low + high) / 2
            if expit(local + shift).sum() > 3:
                high = shift
            else:
                low = shift
        values[indices] = expit(local + (low + high) / 2)
    return values


def reconcile_podium(frame, probability):
    """Shift log odds by a common amount within a race, preserving score order."""
    probability = np.asarray(probability, dtype=float)
    if probability.shape != (len(frame),) or not np.isfinite(probability).all():
        raise ValueError("Podium forecasting requires one finite probability per entrant.")
    bounded = np.clip(probability, 0, 1)
    mass = frame.assign(_probability=bounded).groupby(["series", "season", "round"], sort=False)["_probability"]
    target = mass.transform("size").clip(upper=3)
    adjust = ~np.isclose(mass.transform("sum"), target, rtol=0, atol=1e-12)
    if adjust.any():
        bounded[adjust] = podium_marginals(frame.loc[adjust], logit(np.clip(bounded[adjust], 1e-12, 1 - 1e-12)))
    return bounded
