"""
driver_affinity.py — Compute driver performance affinity per circuit cluster.

For each driver × cluster combination, compute:
  - win_rate       = wins / races_at_cluster
  - podium_rate    = podiums / races_at_cluster
  - avg_points     = mean points per race at cluster
  - race_count     = total races at that cluster

Only include driver × cluster combinations with ≥ 3 races (configurable).
"""

import numpy as np
import pandas as pd

MIN_RACES = 3  # minimum races at a cluster to include in affinity table


def compute_affinity(
    results_df: pd.DataFrame,
    circuit_clustered: pd.DataFrame,
    min_races: int = MIN_RACES,
) -> pd.DataFrame:
    """
    Compute driver affinity scores per cluster.

    Args:
        results_df: from data_loader.load_race_results()
        circuit_clustered: circuit_df with 'cluster' column from clustering.run_pipeline()
        min_races: minimum number of races at a cluster to include

    Returns:
        DataFrame with columns:
            driver_id, driver_name, cluster, cluster_name,
            race_count, win_rate, podium_rate, avg_points,
            affinity_score (composite)
    """
    # Merge results with cluster labels
    cluster_map = circuit_clustered.set_index("circuit_id")[["cluster", "cluster_name"]].to_dict("index")

    merged = results_df.copy()
    merged["cluster"] = merged["circuit_id"].map(
        lambda cid: cluster_map.get(cid, {}).get("cluster", None)
    )
    merged["cluster_name"] = merged["circuit_id"].map(
        lambda cid: cluster_map.get(cid, {}).get("cluster_name", None)
    )

    # Drop rows without cluster mapping (circuits not in our feature table)
    merged = merged.dropna(subset=["cluster"])
    merged["cluster"] = merged["cluster"].astype(int)

    # Aggregate per driver × cluster
    agg = (
        merged.groupby(["driver_id", "driver_name", "cluster", "cluster_name"])
        .agg(
            race_count=("position", "count"),
            wins=("win", "sum"),
            podiums=("podium", "sum"),
            total_points=("points", "sum"),
        )
        .reset_index()
    )

    # Filter by minimum races
    agg = agg[agg["race_count"] >= min_races].copy()

    # Rates
    agg["win_rate"] = agg["wins"] / agg["race_count"]
    agg["podium_rate"] = agg["podiums"] / agg["race_count"]
    agg["avg_points"] = agg["total_points"] / agg["race_count"]

    # Composite affinity score (weighted average, normalised)
    # Weights: podium_rate 50%, avg_points 30%, win_rate 20%
    max_points = merged["points"].max() if not merged.empty else 25.0
    agg["affinity_score"] = (
        0.50 * agg["podium_rate"]
        + 0.30 * (agg["avg_points"] / max(max_points, 1))
        + 0.20 * agg["win_rate"]
    )

    return agg.sort_values(
        ["cluster", "podium_rate"], ascending=[True, False]
    ).reset_index(drop=True)


def pivot_affinity_heatmap(affinity_df: pd.DataFrame, metric: str = "podium_rate") -> pd.DataFrame:
    """
    Pivot the affinity table to a matrix: rows = drivers, columns = clusters.
    Missing combinations are filled with NaN.

    Args:
        affinity_df: output of compute_affinity()
        metric: one of 'win_rate', 'podium_rate', 'avg_points', 'affinity_score'

    Returns:
        DataFrame shaped (n_drivers × 4)
    """
    pivot = affinity_df.pivot_table(
        index="driver_name",
        columns="cluster_name",
        values=metric,
        aggfunc="mean",
    )
    return pivot


def get_top_drivers_per_cluster(
    affinity_df: pd.DataFrame, n: int = 5, metric: str = "podium_rate"
) -> dict:
    """Return the top N drivers for each cluster."""
    result = {}
    for cluster_name, group in affinity_df.groupby("cluster_name"):
        top = group.nlargest(n, metric)[
            ["driver_name", metric, "race_count"]
        ].reset_index(drop=True)
        result[cluster_name] = top
    return result


def get_driver_profile(
    affinity_df: pd.DataFrame, driver_name: str
) -> pd.DataFrame:
    """Return affinity scores for a single driver across all clusters."""
    return affinity_df[affinity_df["driver_name"] == driver_name].copy()


def get_head_to_head(
    affinity_df: pd.DataFrame, driver1: str, driver2: str
) -> pd.DataFrame:
    """
    Return a merged comparison table for two drivers.
    """
    d1 = affinity_df[affinity_df["driver_name"] == driver1].set_index("cluster_name")
    d2 = affinity_df[affinity_df["driver_name"] == driver2].set_index("cluster_name")

    metrics = ["win_rate", "podium_rate", "avg_points", "race_count", "affinity_score"]

    rows = []
    all_clusters = sorted(set(list(d1.index) + list(d2.index)))
    for cluster in all_clusters:
        row = {"cluster_name": cluster}
        for m in metrics:
            row[f"{driver1}_{m}"] = d1.loc[cluster, m] if cluster in d1.index else np.nan
            row[f"{driver2}_{m}"] = d2.loc[cluster, m] if cluster in d2.index else np.nan
        rows.append(row)

    return pd.DataFrame(rows)
