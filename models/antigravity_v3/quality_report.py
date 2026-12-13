import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TITLES = {"f1": "F1", "wrc": "WRC", "formula_e": "Formula E", "nascar": "NASCAR Cup"}


def podium_intervals(predictions, series, chosen):
    subset = predictions[predictions.series.eq(series) & predictions.method.isin([chosen, "recent_form"])].copy()
    subset["cutoff_date"] = pd.to_datetime(subset.cutoff_date, format="mixed").dt.normalize()
    event = (subset[subset.predicted_top3].groupby(["cutoff_date", "round", "method"]).podium.mean().unstack("method"))
    if event.isna().any().any():
        raise ValueError(f"Missing paired forecast for at least one {series} race.")
    joined = event.groupby(level="cutoff_date").agg(["sum", "size"])
    counts = joined[(chosen, "size")].to_numpy()
    rng = np.random.default_rng(72)
    draws = rng.integers(0, len(joined), size=(2000, len(joined)))
    hits = joined[(chosen, "sum")].to_numpy()
    base = joined[("recent_form", "sum")].to_numpy()
    denominator = counts[draws].sum(axis=1)
    intervals = [np.quantile(values[draws].sum(axis=1) / denominator, [0.025, 0.975])
                 for values in (hits, hits - base)]
    return {"top3_ci_low": intervals[0][0], "top3_ci_high": intervals[0][1],
            "top3_delta_ci_low": intervals[1][0], "top3_delta_ci_high": intervals[1][1]}


def plot_seasons(output, selections, trajectory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 2, figsize=(13, 18), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for index, config in enumerate(selections):
        s, chosen = config["series"], config["season_method"]
        rows = trajectory[trajectory.series.eq(s) & trajectory.method.eq(chosen)]
        final = rows[rows["round"].eq(rows["round"].max())]
        best = final.sort_values("actual_earned_points", ascending=False).head(4).driver_id
        axes[index, 0].set_title(f"{TITLES[s]} — accumulated earned points ({chosen})")
        axes[index, 1].set_title(f"{TITLES[s]} — championship rank ({chosen})")
        for clr, driver in zip(colors, best):
            series = rows[rows.driver_id.eq(driver)].sort_values("round")
            points, rank = axes[index]
            points.plot(series["round"], series.actual_earned_points, color=clr, label=series.driver.iloc[-1])
            points.plot(series["round"], series.predicted_earned_points, "--", color=clr)
            actual_rank = series.published_rank.fillna(series.replayed_rank)
            rank.plot(series["round"], actual_rank, color=clr)
            rank.plot(series["round"], series.predicted_rank, "--", color=clr)
        axes[index, 0].legend(fontsize=8, ncol=2, frameon=False)
        axes[index, 1].invert_yaxis()
        for ax in axes[index]:
            ax.set_xlabel("Round")
            ax.grid(alpha=0.25)
    figure.suptitle("2026 midpoint forecasts — actual (solid), prediction (dashed)", fontsize=16)
    figure.savefig(output / "season_validation.png", dpi=145)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Summarize chosen methods against the recent-form baseline")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    directory = args.output
    selections = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    races = pd.read_csv(directory / "race_metrics.csv").set_index(["series", "method"])
    seasons = pd.read_csv(directory / "season_metrics.csv").set_index(["series", "method"])
    predictions = pd.read_csv(directory / "race_predictions.csv", low_memory=False)
    selected = []
    for config in selections:
        s = config["series"]
        podium = races.loc[s, config["podium_method"]]
        points = races.loc[s, config["points_method"]]
        season = seasons.loc[s, config["season_method"]]
        selected.append({**config, "test_races": int(podium.races),
            "top3_hit_rate": podium.top3_hit_rate, "random_top3_hit_rate": podium.random_top3_hit_rate,
            "baseline_top3_hit_rate": races.loc[s, "recent_form"].top3_hit_rate,
            "round_points_mae": points.points_mae, "baseline_round_points_mae": races.loc[s, "recent_form"].points_mae,
            "final_points_mae": season.final_points_mae, "baseline_final_points_mae": seasons.loc[s, "recent_form"].final_points_mae,
            "final_rank_mae": season.final_rank_mae, "baseline_final_rank_mae": seasons.loc[s, "recent_form"].final_rank_mae,
            "interval_coverage": season.points_interval_coverage,
            **podium_intervals(predictions, s, config["podium_method"]),
        })
    result = pd.DataFrame(selected)
    result.to_csv(directory / "selected_validation.csv", index=False, encoding="utf-8-sig")
    if args.plots:
        plot_seasons(directory, selections, pd.read_csv(directory / "season_predictions.csv", dtype={"driver_id": str}))
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
