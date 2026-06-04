"""
clustering.py — K-Means circuit clustering pipeline.

Workflow:
  1. Load circuit features (numeric only)
  2. StandardScaler normalisation
  3. Elbow method + Silhouette scores
  4. K-Means with k=4
  5. PCA to 2D for visualisation
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ── Configuration ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "lap_length_km",
    "corners_count",
    "avg_top_speed_kmh",
    "downforce_level",
    "street_circuit",
    "overtaking_difficulty",
    "tyre_degradation",
    "safety_car_probability",
]

# All numeric columns (used for display/correlation but NOT for clustering)
ALL_NUMERIC_COLS = FEATURE_COLS + ["altitude_m"]

N_CLUSTERS = 4
RANDOM_STATE = 42

# Human-readable cluster names + metadata
CLUSTER_META = {
    0: {
        "name": "Street Fighters",
        "emoji": "🏙️",
        "color": "#FF1E00",
        "description": "Slow, technical circuits with tight walls and high safety car probability. Overtaking is nearly impossible.",
        "key_traits": ["High safety car risk", "Minimal overtaking", "Maximum precision required"],
    },
    1: {
        "name": "Power Tracks",
        "emoji": "⚡",
        "color": "#FFD700",
        "description": "High-speed venues where raw engine power and low drag dominate. Best overtaking on the calendar.",
        "key_traits": ["Low downforce setup", "Max top speed", "Engine-sensitive"],
    },
    2: {
        "name": "Technical Temples",
        "emoji": "🔧",
        "color": "#00D2BE",
        "description": "High-downforce, tyre-sensitive venues rewarding precise setup and driver smoothness.",
        "key_traits": ["Maximum downforce", "High tyre wear", "Setup-critical"],
    },
    3: {
        "name": "Balanced Circuits",
        "emoji": "⚖️",
        "color": "#6B7FD7",
        "description": "All-round tracks with mixed characteristics that reward the complete package — car and driver.",
        "key_traits": ["Mixed characteristics", "Rewards versatility", "Competitive racing"],
    },
}


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(circuit_df: pd.DataFrame) -> dict:
    """
    Run the full clustering pipeline on circuit features.

    Args:
        circuit_df: DataFrame from data_loader.load_circuit_features()

    Returns:
        dict with keys:
            - circuit_df_clustered: original df + cluster labels + PCA coords
            - scaler: fitted StandardScaler
            - kmeans: fitted KMeans model
            - pca: fitted PCA model
            - elbow_data: dict(k_values, inertias, silhouette_scores)
            - cluster_meta: CLUSTER_META dict
            - feature_importance: feature importance from PCA loadings
    """
    df = circuit_df.copy()

    # ── 1. Extract & scale features ──────────────────────────────────────────
    X_raw = df[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # ── 2. Elbow method + Silhouette scores ──────────────────────────────────
    k_range = range(2, 11)
    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        if k > 1:
            silhouettes.append(silhouette_score(X_scaled, labels))
        else:
            silhouettes.append(None)

    elbow_data = {
        "k_values": list(k_range),
        "inertias": inertias,
        "silhouette_scores": silhouettes,
    }

    # ── 3. K-Means with k=4 ──────────────────────────────────────────────────
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=50)
    raw_labels = kmeans.fit_predict(X_scaled)

    # ── 4. Relabel clusters to match our named assignment ────────────────────
    # Assign cluster labels deterministically by matching cluster center
    # to the expected circuit type (by safety_car_probability and street_circuit)
    labels = _remap_labels(df, raw_labels, X_scaled)

    df["cluster"] = labels
    df["cluster_name"] = df["cluster"].map(
        lambda c: f"{CLUSTER_META[c]['emoji']} {CLUSTER_META[c]['name']}"
    )

    # ── 5. PCA to 2D ─────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(X_scaled)
    df["pca_x"] = pca_coords[:, 0]
    df["pca_y"] = pca_coords[:, 1]

    # ── 6. Feature importance from PCA loadings ──────────────────────────────
    loadings = pd.DataFrame(
        pca.components_.T,
        index=FEATURE_COLS,
        columns=["PC1", "PC2"],
    )
    loadings["importance"] = np.sqrt(loadings["PC1"] ** 2 + loadings["PC2"] ** 2)
    loadings = loadings.sort_values("importance", ascending=False)

    # ── 7. Cluster centres (in original feature space, indexed by named cluster) ─
    centres_scaled = kmeans.cluster_centers_
    centres_raw = scaler.inverse_transform(centres_scaled)
    # raw_centres[i] = centre for raw label i; we need to re-index by named label
    # Build a mapping: named_label → raw_label
    named_to_raw = {v: k for k, v in _build_raw_to_named(df, raw_labels).items()}
    # Reorder centres so index = named cluster id (0,1,2,3)
    reordered_centres = np.array([
        centres_raw[named_to_raw[named_id]]
        for named_id in range(N_CLUSTERS)
    ])
    cluster_centres = pd.DataFrame(reordered_centres, columns=FEATURE_COLS)

    return {
        "circuit_df_clustered": df,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "elbow_data": elbow_data,
        "cluster_meta": CLUSTER_META,
        "feature_importance": loadings,
        "cluster_centres": cluster_centres,
        "pca_explained_variance": pca.explained_variance_ratio_,
        "feature_cols": FEATURE_COLS,
        "all_numeric_cols": ALL_NUMERIC_COLS,
        "X_scaled": X_scaled,
    }


def _build_raw_to_named(df: pd.DataFrame, raw_labels: np.ndarray) -> dict:
    """
    Build a mapping from raw K-Means label integers to named cluster IDs (0–3).

    Named cluster semantics:
      0 = Street Fighters  (high safety car, street layout)
      1 = Power Tracks     (high top speed, low downforce)
      2 = Technical Temples (high downforce + tyre deg, low overtaking)
      3 = Balanced Circuits (remainder)
    """
    df_temp = df.copy()
    df_temp["_raw_cluster"] = raw_labels
    cluster_means = df_temp.groupby("_raw_cluster")[FEATURE_COLS].mean()

    scores = {}
    for raw_c in cluster_means.index:
        row = cluster_means.loc[raw_c]
        scores[raw_c] = {
            "street": row["safety_car_probability"] * 0.5 + row["street_circuit"] * 0.5,
            "power": row["avg_top_speed_kmh"] / 400,
            "technical": (row["downforce_level"] / 10) * 0.5 + (row["tyre_degradation"] / 10) * 0.5,
        }

    raw_to_named = {}
    assigned = set()

    street_winner = max(scores, key=lambda c: scores[c]["street"])
    raw_to_named[street_winner] = 0
    assigned.add(street_winner)

    power_winner = max(
        (c for c in scores if c not in assigned), key=lambda c: scores[c]["power"]
    )
    raw_to_named[power_winner] = 1
    assigned.add(power_winner)

    tech_winner = max(
        (c for c in scores if c not in assigned), key=lambda c: scores[c]["technical"]
    )
    raw_to_named[tech_winner] = 2
    assigned.add(tech_winner)

    for c in scores:
        if c not in assigned:
            raw_to_named[c] = 3

    return raw_to_named


def _remap_labels(df: pd.DataFrame, raw_labels: np.ndarray, X_scaled: np.ndarray) -> np.ndarray:
    """Remap raw K-Means integer labels to semantic cluster IDs 0–3."""
    raw_to_named = _build_raw_to_named(df, raw_labels)
    return np.array([raw_to_named[lbl] for lbl in raw_labels])


def get_cluster_radar_data(cluster_centres: pd.DataFrame) -> dict:
    """
    Return radar chart data: for each cluster, normalise feature values to 0–10.
    """
    # Features relevant for radar display (exclude binary/geographic)
    radar_features = [
        "lap_length_km",
        "avg_top_speed_kmh",
        "downforce_level",
        "overtaking_difficulty",
        "tyre_degradation",
        "safety_car_probability",
        "corners_count",
    ]

    radar_labels = [
        "Lap Length",
        "Top Speed",
        "Downforce",
        "Overtaking Diff.",
        "Tyre Degradation",
        "Safety Car Risk",
        "Corner Count",
    ]

    # Normalise each feature to 0–10 range
    mins = cluster_centres[radar_features].min()
    maxs = cluster_centres[radar_features].max()

    radar_data = {}
    for cluster_id in range(N_CLUSTERS):
        if cluster_id >= len(cluster_centres):
            continue
        row = cluster_centres.iloc[cluster_id]
        normalised = []
        for feat in radar_features:
            rng = maxs[feat] - mins[feat]
            val = (row[feat] - mins[feat]) / rng * 10 if rng > 0 else 5.0
            normalised.append(round(val, 2))
        radar_data[cluster_id] = normalised

    return {"labels": radar_labels, "data": radar_data}
