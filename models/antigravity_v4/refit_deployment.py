import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
import warnings

from addons import DEFAULT_ADDONS_DIR, attach_addons
from model_training import SHARED_RELATIVE_FEATURES, build_features
from plackett_luce import fit_shared_pl
from published_inputs import event_revisions, load_publications
from race_model import SERIES, read_results
from rank_refinement import fit_ranker
from train_models import build_all_featured, fit_models


def main():
    parser = argparse.ArgumentParser(description="Refit validated configurations for use after the test season")
    parser.add_argument("--data", type=Path, default=Path("data/races.csv"))
    parser.add_argument("--validated", type=Path, default=Path("output/models"))
    parser.add_argument("--output", type=Path, default=Path("output/deployment"))
    parser.add_argument("--through", type=int, default=2026)
    parser.add_argument("--series", nargs="+", choices=SERIES, default=SERIES)
    parser.add_argument("--nascar-stages", type=Path, default=Path("data/nascar_stages.csv"))
    parser.add_argument("--addons", type=Path, default=DEFAULT_ADDONS_DIR)
    parser.add_argument("--no-addons", action="store_true")
    args = parser.parse_args()
    if args.validated.resolve() == args.output.resolve():
        parser.error("Keep deployment artifacts and held-out validation artifacts in different folders.")
    results = read_results(args.data)
    results = event_revisions(results, load_publications())
    if not args.no_addons and args.addons.exists():
        results = attach_addons(results, args.addons)
    if args.nascar_stages.exists():
        stages = pd.read_csv(args.nascar_stages, dtype={"driver_id": str}).assign(series="nascar")
        results = results.merge(stages, on=["series", "season", "round", "driver_id"], how="left", validate="one_to_one")
    args.output.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    featured_by_series, all_featured = build_all_featured(results[results.season.le(args.through)])
    shared_pl = fit_shared_pl(all_featured, SHARED_RELATIVE_FEATURES)
    for series in args.series:
        artifact = joblib.load(args.validated / f"{series}.joblib")
        training = results[results.series.eq(series) & results.season.le(args.through)]
        if training.empty or training.season.max() != args.through:
            raise ValueError(f"{series} has no completed results for deployment refit year {args.through}.")
        print(f"{series}: refitting with {args.through} results for future use", flush=True)
        features = featured_by_series[series]
        models = fit_models(features, shared_pl=shared_pl)
        artifact.update(models={name: bundle for name, bundle in models.items() if name in artifact["models"]},
                        trained_before=args.through + 1, validated_before=artifact["trained_before"])
        if "race_ranker" in artifact:
            artifact["race_ranker"] = fit_ranker(features)
        joblib.dump(artifact, args.output / f"{series}.joblib", compress=3)


if __name__ == "__main__":
    main()
