"""
Page 3 — Driver Affinity: Heatmap + per-driver breakdown.
"""

import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import numpy as np

from src.driver_affinity import pivot_affinity_heatmap, get_top_drivers_per_cluster

# ── Data ──────────────────────────────────────────────────────────────────────
data = st.session_state.get("app_data")
if not data:
    st.error("Data not loaded. Please restart the app.")
    st.stop()

affinity_df = data["affinity_df"]
circuit_df = data["circuit_df"]
pipeline = data["pipeline"]
cluster_meta = pipeline["cluster_meta"]

CLUSTER_COLORS = {cid: meta["color"] for cid, meta in cluster_meta.items()}
CLUSTER_LABELS = {cid: f"{meta['emoji']} {meta['name']}" for cid, meta in cluster_meta.items()}

# ── Page Header ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:1.5rem;">
        <div class="f1-badge">🏆 DRIVER AFFINITY</div>
        <h1 style="margin:0.5rem 0 0.25rem 0;">Driver Affinity Analysis</h1>
        <p style="color:#8888AA;">Which drivers dominate which circuit DNA? Explore podium rates across all cluster types.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if affinity_df.empty:
    st.warning("No race data loaded yet. The Jolpica API may be rate-limiting. Please wait and refresh.")
    st.stop()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    metric_options = {
        "Podium Rate": "podium_rate",
        "Win Rate": "win_rate",
        "Avg Points per Race": "avg_points",
        "Affinity Score": "affinity_score",
    }
    selected_metric_label = st.selectbox("Metric", list(metric_options.keys()), index=0)
    selected_metric = metric_options[selected_metric_label]

    min_races_filter = st.slider(
        "Min races per cluster", min_value=1, max_value=20, value=3, step=1
    )

    season_filter = st.multiselect(
        "Season filter",
        options=sorted(data["results_df"]["season"].unique().tolist()),
        default=[],
        placeholder="All seasons",
    )

# Apply filters
filtered_affinity = affinity_df[affinity_df["race_count"] >= min_races_filter].copy()

if season_filter:
    # Re-compute affinity for selected seasons only
    from src.driver_affinity import compute_affinity
    season_results = data["results_df"][data["results_df"]["season"].isin(season_filter)]
    if not season_results.empty:
        filtered_affinity = compute_affinity(
            season_results, circuit_df, min_races=min_races_filter
        )
    else:
        st.warning("No results for selected seasons.")
        st.stop()

# ── Full Heatmap ───────────────────────────────────────────────────────────────
st.markdown(f"### {selected_metric_label} Heatmap — All Drivers × All Clusters")

pivot = pivot_affinity_heatmap(filtered_affinity, metric=selected_metric)

# Sort drivers by row mean descending
pivot["_mean"] = pivot.mean(axis=1)
pivot = pivot.sort_values("_mean", ascending=True).drop("_mean", axis=1)

z_vals = pivot.values
y_labels = pivot.index.tolist()
x_labels = pivot.columns.tolist()

# Format for hover
if selected_metric in ("win_rate", "podium_rate", "affinity_score"):
    hover_fmt = ".1%"
    tick_fmt = ".0%"
    colorbar_title = selected_metric_label
else:
    hover_fmt = ".1f"
    tick_fmt = ".0f"
    colorbar_title = "Avg Pts"

fig_heat = go.Figure(
    data=go.Heatmap(
        z=z_vals,
        x=x_labels,
        y=y_labels,
        colorscale=[
            [0.0, "#0A0A0F"],
            [0.15, "#0D0D25"],
            [0.35, "#1A0A30"],
            [0.55, "#5B0018"],
            [0.75, "#A00025"],
            [1.0, "#E8002D"],
        ],
        showscale=True,
        colorbar=dict(
            title=dict(text=colorbar_title, font=dict(color="#8888AA", size=11)),
            tickformat=tick_fmt,
            tickfont=dict(color="#8888AA", size=10),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="#2A2A3E",
        ),
        hovertemplate=f"<b>%{{y}}</b><br>%{{x}}<br>{selected_metric_label}: %{{z:{hover_fmt}}}<extra></extra>",
        zmin=0,
    )
)
fig_heat.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#F0F0F5"),
    height=max(450, len(y_labels) * 22),
    margin=dict(l=10, r=10, t=20, b=10),
    xaxis=dict(
        title=None,
        tickfont=dict(size=12, color="#C0C0D5"),
        gridcolor="#2A2A3E",
    ),
    yaxis=dict(
        title=None,
        tickfont=dict(size=10, color="#C0C0D5"),
        gridcolor="#2A2A3E",
    ),
)
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("---")

# ── Top Drivers per Cluster ────────────────────────────────────────────────────
st.markdown("### 🥇 Top 5 Drivers per Cluster")
top_drivers = get_top_drivers_per_cluster(filtered_affinity, n=5, metric=selected_metric)

cols = st.columns(4)
for i, (cluster_id, meta) in enumerate(cluster_meta.items()):
    cluster_label = CLUSTER_LABELS[cluster_id]
    top = top_drivers.get(cluster_label, pd.DataFrame())
    with cols[i]:
        st.markdown(
            f"""<div style="font-family:'Rajdhani',sans-serif; font-size:1.1rem; font-weight:700;
                color:{meta['color']}; margin-bottom:0.75rem;">{meta['emoji']} {meta['name']}</div>""",
            unsafe_allow_html=True,
        )
        if top.empty:
            st.caption("No data")
        else:
            for rank, (_, row) in enumerate(top.iterrows()):
                val = row[selected_metric]
                fmt_val = f"{val:.1%}" if selected_metric in ("win_rate", "podium_rate", "affinity_score") else f"{val:.1f} pts"
                medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][rank]
                st.markdown(
                    f"""
                    <div style="background:#12121A; border:1px solid #2A2A3E; border-radius:8px;
                                padding:8px 12px; margin-bottom:6px; display:flex;
                                justify-content:space-between; align-items:center;">
                        <div>
                            <span style="margin-right:6px;">{medal}</span>
                            <span style="color:#F0F0F5; font-size:0.875rem;">{row['driver_name']}</span>
                        </div>
                        <div style="color:{meta['color']}; font-family:'Rajdhani',sans-serif;
                                    font-weight:700; font-size:1rem;">{fmt_val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

st.markdown("---")

# ── Per-Driver Breakdown ───────────────────────────────────────────────────────
st.markdown("### 🔍 Per-Driver Deep Dive")

all_drivers = sorted(filtered_affinity["driver_name"].unique().tolist())
selected_driver = st.selectbox("Select Driver", all_drivers, index=0 if all_drivers else None)

if selected_driver:
    driver_data = filtered_affinity[filtered_affinity["driver_name"] == selected_driver].copy()
    driver_data = driver_data.sort_values("cluster")

    col_stats, col_chart = st.columns([1, 2])

    with col_stats:
        st.markdown(f"**{selected_driver}**")
        total_races = driver_data["race_count"].sum()
        avg_podium = driver_data["podium_rate"].mean()
        best_cluster = driver_data.loc[driver_data["podium_rate"].idxmax(), "cluster_name"] if not driver_data.empty else "—"
        worst_cluster = driver_data.loc[driver_data["podium_rate"].idxmin(), "cluster_name"] if not driver_data.empty else "—"

        st.metric("Races in dataset", int(total_races))
        st.metric("Avg Podium Rate", f"{avg_podium:.1%}")
        st.markdown(f"**Best cluster:** {best_cluster}")
        st.markdown(f"**Worst cluster:** {worst_cluster}")

        # Swing
        if len(driver_data) > 1:
            swing = driver_data["podium_rate"].max() - driver_data["podium_rate"].min()
            st.metric("Podium Rate Swing", f"{swing:.1%}", help="Difference between best and worst cluster")

    with col_chart:
        fig_bar = go.Figure()
        colors = [CLUSTER_COLORS.get(int(row["cluster"]), "#666") for _, row in driver_data.iterrows()]

        fig_bar.add_trace(
            go.Bar(
                x=driver_data["cluster_name"],
                y=driver_data[selected_metric],
                marker=dict(color=colors, line=dict(width=0)),
                text=[
                    f"{v:.1%}" if selected_metric in ("win_rate", "podium_rate", "affinity_score") else f"{v:.1f}"
                    for v in driver_data[selected_metric]
                ],
                textposition="outside",
                textfont=dict(color="#C0C0D5", size=12),
                hovertemplate="<b>%{x}</b><br>" + selected_metric_label + ": %{y:.2f}<extra></extra>",
            )
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=10, r=10, t=30, b=10),
            font=dict(color="#F0F0F5"),
            title=dict(
                text=f"{selected_driver} — {selected_metric_label} by Cluster",
                font=dict(family="Rajdhani, sans-serif", size=16, color="#F0F0F5"),
            ),
            xaxis=dict(
                tickfont=dict(color="#C0C0D5", size=11),
                gridcolor="#1E1E2E",
            ),
            yaxis=dict(
                tickformat=tick_fmt if selected_metric in ("win_rate", "podium_rate", "affinity_score") else ".0f",
                gridcolor="#1E1E2E",
                tickfont=dict(color="#8888AA"),
                zeroline=False,
            ),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Circuit-level breakdown
    if not data["results_df"].empty:
        st.markdown(f"#### Circuit-by-Circuit Results — {selected_driver}")
        driver_results = data["results_df"][
            data["results_df"]["driver_name"] == selected_driver
        ].copy()

        # Merge with cluster info
        cluster_map = circuit_df.set_index("circuit_id")[["cluster_name", "cluster"]].to_dict("index")
        driver_results["cluster_name"] = driver_results["circuit_id"].map(
            lambda c: cluster_map.get(c, {}).get("cluster_name", "Unknown")
        )

        circuit_summary = (
            driver_results.groupby(["circuit_id", "cluster_name"])
            .agg(
                races=("position", "count"),
                wins=("win", "sum"),
                podiums=("podium", "sum"),
                avg_pts=("points", "mean"),
            )
            .reset_index()
        )
        circuit_summary["win_rate"] = circuit_summary["wins"] / circuit_summary["races"]
        circuit_summary["podium_rate"] = circuit_summary["podiums"] / circuit_summary["races"]
        circuit_summary = circuit_summary.sort_values("podium_rate", ascending=False)
        circuit_summary["win_rate"] = circuit_summary["win_rate"].map("{:.0%}".format)
        circuit_summary["podium_rate"] = circuit_summary["podium_rate"].map("{:.0%}".format)
        circuit_summary["avg_pts"] = circuit_summary["avg_pts"].map("{:.1f}".format)
        circuit_summary.columns = ["Circuit", "Cluster", "Races", "Wins", "Podiums", "Avg Pts", "Win Rate", "Podium Rate"]

        st.dataframe(circuit_summary[["Circuit", "Cluster", "Races", "Wins", "Podiums", "Win Rate", "Podium Rate", "Avg Pts"]],
                     use_container_width=True, hide_index=True)
