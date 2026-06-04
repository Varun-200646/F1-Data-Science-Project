"""
Page 2 — Explore Circuits: PCA scatter, world map, radar charts.
"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.clustering import get_cluster_radar_data

def hex_to_rgba(hex_color, alpha):
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"

# ── Data ──────────────────────────────────────────────────────────────────────
data = st.session_state.get("app_data")
if not data:
    st.error("Data not loaded. Please restart the app.")
    st.stop()

circuit_df = data["circuit_df"]
pipeline = data["pipeline"]
cluster_meta = pipeline["cluster_meta"]

CLUSTER_COLORS = {
    cid: meta["color"] for cid, meta in cluster_meta.items()
}
CLUSTER_LABELS = {
    cid: f"{meta['emoji']} {meta['name']}" for cid, meta in cluster_meta.items()
}

circuit_df["cluster_label"] = circuit_df["cluster"].map(CLUSTER_LABELS)

# ── Page Header ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:1.5rem;">
        <div class="f1-badge">🗺️ CIRCUIT EXPLORER</div>
        <h1 style="margin:0.5rem 0 0.25rem 0;">Explore Circuits</h1>
        <p style="color:#8888AA;">Visualise how 25 F1 circuits cluster in feature space — and explore each DNA type's fingerprint.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔵 PCA Scatter Plot", "🌍 World Map", "📡 Cluster Radar"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: PCA SCATTER
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### Circuit Clusters in 2D PCA Space")
    st.caption(
        f"PCA explains **{pipeline['pca_explained_variance'][0]:.1%}** (PC1) + "
        f"**{pipeline['pca_explained_variance'][1]:.1%}** (PC2) = "
        f"**{sum(pipeline['pca_explained_variance']):.1%}** of total variance."
    )

    # Sidebar filter
    selected_clusters = st.multiselect(
        "Filter clusters",
        options=list(CLUSTER_LABELS.values()),
        default=list(CLUSTER_LABELS.values()),
        key="pca_filter",
    )

    filtered_df = circuit_df[circuit_df["cluster_label"].isin(selected_clusters)]

    fig_pca = go.Figure()

    for cluster_id, meta in cluster_meta.items():
        label = CLUSTER_LABELS[cluster_id]
        subset = filtered_df[filtered_df["cluster"] == cluster_id]
        if subset.empty:
            continue

        fig_pca.add_trace(
            go.Scatter(
                x=subset["pca_x"],
                y=subset["pca_y"],
                mode="markers+text",
                name=label,
                text=subset["circuit_name"].str.replace(" Grand Prix", "").str.replace(" GP", ""),
                textposition="top center",
                textfont=dict(size=10, color="#C0C0D5"),
                marker=dict(
                    size=14,
                    color=meta["color"],
                    line=dict(width=2, color="#0A0A0F"),
                    opacity=0.9,
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"Cluster: {label}<br>"
                    "PC1: %{x:.3f}<br>"
                    "PC2: %{y:.3f}<extra></extra>"
                ),
            )
        )

    # Add cluster convex hull shading
    for cluster_id, meta in cluster_meta.items():
        label = CLUSTER_LABELS[cluster_id]
        subset = filtered_df[filtered_df["cluster"] == cluster_id]
        if len(subset) < 3:
            continue
        try:
            from scipy.spatial import ConvexHull
            pts = subset[["pca_x", "pca_y"]].values
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
            hull_pts = np.vstack([hull_pts, hull_pts[0]])  # close the polygon
            fig_pca.add_trace(
                go.Scatter(
                    x=hull_pts[:, 0],
                    y=hull_pts[:, 1],
                    fill="toself",
                    fillcolor=hex_to_rgba(meta["color"], 0.09), # approx 18 in hex
                    line=dict(color=hex_to_rgba(meta["color"], 0.25), width=1), # approx 40 in hex
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        except Exception:
            pass

    fig_pca.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F0F0F5"),
        height=560,
        showlegend=True,
        legend=dict(
            bgcolor="rgba(18,18,26,0.9)",
            bordercolor="#2A2A3E",
            borderwidth=1,
            font=dict(size=12),
        ),
        xaxis=dict(
            title="Principal Component 1",
            gridcolor="#1E1E2E",
            zerolinecolor="#2A2A3E",
            title_font=dict(color="#8888AA"),
            tickfont=dict(color="#8888AA"),
        ),
        yaxis=dict(
            title="Principal Component 2",
            gridcolor="#1E1E2E",
            zerolinecolor="#2A2A3E",
            title_font=dict(color="#8888AA"),
            tickfont=dict(color="#8888AA"),
        ),
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    # Feature importance bar
    st.markdown("#### Feature Contributions to PCA")
    fi = pipeline["feature_importance"].reset_index()
    fig_fi = go.Figure(
        go.Bar(
            x=fi["importance"],
            y=fi["index"],
            orientation="h",
            marker=dict(
                color=fi["importance"],
                colorscale=[[0, "#1A1A26"], [0.5, "#8B0020"], [1, "#E8002D"]],
                showscale=False,
            ),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>",
        )
    )
    fig_fi.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(
            title="PCA Loading Magnitude",
            gridcolor="#1E1E2E",
            tickfont=dict(color="#8888AA"),
            title_font=dict(color="#8888AA"),
        ),
        yaxis=dict(tickfont=dict(color="#C0C0D5")),
        font=dict(color="#F0F0F5"),
    )
    st.plotly_chart(fig_fi, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: WORLD MAP
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### F1 Circuits by Cluster — World Map")
    st.caption("Each pin represents a Grand Prix circuit, coloured by its DNA cluster.")

    color_seq = [CLUSTER_COLORS[i] for i in sorted(CLUSTER_COLORS.keys())]

    fig_map = go.Figure()

    for cluster_id, meta in cluster_meta.items():
        subset = circuit_df[circuit_df["cluster"] == cluster_id]
        label = CLUSTER_LABELS[cluster_id]

        fig_map.add_trace(
            go.Scattergeo(
                lat=subset["lat"],
                lon=subset["lng"],
                mode="markers+text",
                name=label,
                marker=dict(
                    size=12,
                    color=meta["color"],
                    line=dict(width=1.5, color="#0A0A0F"),
                    opacity=0.95,
                ),
                text=subset["circuit_name"].str.replace(" Grand Prix", ""),
                textposition="top center",
                textfont=dict(size=9, color=meta["color"]),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"Cluster: {label}<br>"
                    "Lat: %{lat:.2f} | Lon: %{lon:.2f}<extra></extra>"
                ),
            )
        )

    fig_map.update_geos(
        bgcolor="rgba(0,0,0,0)",
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#2A2A3E",
        showland=True,
        landcolor="#0D0D18",
        showocean=True,
        oceancolor="#080810",
        showlakes=False,
        showcountries=True,
        countrycolor="#1E1E2E",
        projection_type="natural earth",
    )
    fig_map.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=520,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            bgcolor="rgba(18,18,26,0.9)",
            bordercolor="#2A2A3E",
            borderwidth=1,
            font=dict(color="#F0F0F5", size=12),
        ),
        font=dict(color="#F0F0F5"),
    )
    st.plotly_chart(fig_map, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: RADAR CHARTS
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Cluster DNA Fingerprints — Radar Charts")
    st.caption(
        "Each radar shows a cluster's normalised feature profile. "
        "The shape is its 'personality'."
    )

    radar = get_cluster_radar_data(pipeline["cluster_centres"])
    labels = radar["labels"]
    radar_data = radar["data"]

    cols = st.columns(2)
    for idx, (cluster_id, meta) in enumerate(cluster_meta.items()):
        col = cols[idx % 2]
        vals = radar_data.get(cluster_id, [5] * len(labels))

        # Close the loop for radar
        vals_closed = vals + [vals[0]]
        labels_closed = labels + [labels[0]]

        fig_r = go.Figure(
            go.Scatterpolar(
                r=vals_closed,
                theta=labels_closed,
                fill="toself",
                fillcolor=hex_to_rgba(meta["color"], 0.19), # approx 30 in hex
                line=dict(color=meta["color"], width=2.5),
                marker=dict(size=6, color=meta["color"]),
                hovertemplate="<b>%{theta}</b><br>Score: %{r:.1f}/10<extra></extra>",
                name=meta["name"],
            )
        )
        fig_r.update_layout(
            polar=dict(
                bgcolor="rgba(18,18,26,0.6)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 10],
                    tickfont=dict(color="#8888AA", size=9),
                    gridcolor="#2A2A3E",
                    linecolor="#2A2A3E",
                ),
                angularaxis=dict(
                    tickfont=dict(color="#C0C0D5", size=11),
                    gridcolor="#2A2A3E",
                    linecolor="#2A2A3E",
                ),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=30, r=30, t=60, b=20),
            title=dict(
                text=f"{meta['emoji']} {meta['name']}",
                font=dict(
                    family="Rajdhani, sans-serif",
                    size=18,
                    color=meta["color"],
                ),
                x=0.5,
            ),
            showlegend=False,
        )
        with col:
            st.plotly_chart(fig_r, use_container_width=True)

    # Feature table per cluster
    st.markdown("#### Circuit Assignments by Cluster")
    for cluster_id, meta in cluster_meta.items():
        subset = circuit_df[circuit_df["cluster"] == cluster_id][
            ["circuit_name", "country", "lap_length_km", "avg_top_speed_kmh",
             "downforce_level", "overtaking_difficulty", "tyre_degradation",
             "safety_car_probability", "street_circuit"]
        ].copy()
        subset.columns = [
            "Circuit", "Country", "Lap (km)", "Top Speed (km/h)",
            "Downforce", "Overtaking Diff.", "Tyre Deg.", "SC Prob.", "Street"
        ]
        subset["SC Prob."] = subset["SC Prob."].map("{:.0%}".format)
        subset["Street"] = subset["Street"].map({1: "✅", 0: "—"})

        with st.expander(
            f"{meta['emoji']} {meta['name']} — {len(subset)} circuits",
            expanded=(cluster_id == 0),
        ):
            st.dataframe(
                subset.reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
            )
