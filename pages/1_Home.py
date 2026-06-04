"""
Page 1 — Home: Project intro, key insights, and teaser heatmap.
"""

import plotly.graph_objects as go
import streamlit as st
import pandas as pd

# ── Data ──────────────────────────────────────────────────────────────────────
data = st.session_state.get("app_data")
if not data:
    st.error("Data not loaded. Please restart the app.")
    st.stop()

circuit_df = data["circuit_df"]
affinity_df = data["affinity_df"]
results_df = data["results_df"]
pipeline = data["pipeline"]
cluster_meta = pipeline["cluster_meta"]

# ── Hero Section ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="f1-hero">
        <div class="f1-badge">🔬 UNSUPERVISED ML · K-MEANS · PCA</div>
        <h1 style="margin:0; font-size:3.2rem; background: linear-gradient(135deg, #F0F0F5 0%, #C0C0D5 100%);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            Circuit DNA
        </h1>
        <p style="color:#8888AA; font-size:1.15rem; max-width:640px; margin:0.75rem 0 1.5rem 0; line-height:1.6;">
            Every F1 circuit has a personality. This project uses <b style="color:#F0F0F5;">K-Means clustering</b>
            on 9 circuit features to classify all 25 grands prix into 4 distinct DNA types —
            then reveals which drivers truly dominate each track personality.
        </p>
        <div style="display:flex; gap:1.5rem; flex-wrap:wrap;">
            <div style="background:rgba(232,0,45,0.1); border:1px solid rgba(232,0,45,0.3); border-radius:8px; padding:8px 16px;">
                <span style="color:#E8002D; font-family:'Rajdhani',sans-serif; font-weight:700;">25</span>
                <span style="color:#8888AA; font-size:0.85rem;"> circuits</span>
            </div>
            <div style="background:rgba(255,215,0,0.08); border:1px solid rgba(255,215,0,0.25); border-radius:8px; padding:8px 16px;">
                <span style="color:#FFD700; font-family:'Rajdhani',sans-serif; font-weight:700;">4</span>
                <span style="color:#8888AA; font-size:0.85rem;"> DNA clusters</span>
            </div>
            <div style="background:rgba(0,210,190,0.08); border:1px solid rgba(0,210,190,0.25); border-radius:8px; padding:8px 16px;">
                <span style="color:#00D2BE; font-family:'Rajdhani',sans-serif; font-weight:700;">2018–2024</span>
                <span style="color:#8888AA; font-size:0.85rem;"> race seasons</span>
            </div>
            <div style="background:rgba(107,127,215,0.08); border:1px solid rgba(107,127,215,0.25); border-radius:8px; padding:8px 16px;">
                <span style="color:#6B7FD7; font-family:'Rajdhani',sans-serif; font-weight:700;">9</span>
                <span style="color:#8888AA; font-size:0.85rem;"> circuit features</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Key Metrics ────────────────────────────────────────────────────────────────
st.markdown("### 📊 Key Numbers")
col1, col2, col3, col4 = st.columns(4)

n_races = len(results_df["round"].unique()) if not results_df.empty else 0
n_seasons = results_df["season"].nunique() if not results_df.empty else 0
n_drivers = affinity_df["driver_name"].nunique() if not affinity_df.empty else 0
total_race_entries = len(results_df)

with col1:
    st.metric("Race Weekends", f"{results_df.drop_duplicates(['season','round']).shape[0]}", help="Unique race weekends 2018–2024")
with col2:
    st.metric("Race Entries", f"{total_race_entries:,}", help="Individual driver-race results")
with col3:
    st.metric("Unique Drivers", f"{n_drivers}", help="Drivers with ≥3 races per cluster")
with col4:
    # Max podium rate swing
    if not affinity_df.empty:
        swing = affinity_df.groupby("driver_name")["podium_rate"].agg(lambda x: x.max() - x.min())
        max_swing = swing.max()
        st.metric("Max Podium Rate Swing", f"{max_swing:.0%}", help="Biggest difference in a driver's podium rate between best and worst cluster type")
    else:
        st.metric("Max Podium Rate Swing", "—")

st.markdown("---")

# ── Cluster Cards ──────────────────────────────────────────────────────────────
st.markdown("### 🧬 The Four Circuit DNA Types")

cols = st.columns(4)
cluster_circuits = circuit_df.groupby("cluster")["circuit_name"].apply(list).to_dict()

for i, (cluster_id, meta) in enumerate(cluster_meta.items()):
    circuits_in_cluster = cluster_circuits.get(cluster_id, [])
    circuit_list = "<br>".join(f"• {c}" for c in circuits_in_cluster[:5])
    if len(circuits_in_cluster) > 5:
        circuit_list += f"<br><span style='color:#8888AA'>+{len(circuits_in_cluster)-5} more</span>"
    traits = " · ".join(meta["key_traits"])

    with cols[i]:
        st.markdown(
            f"""
            <div class="cluster-card" style="border-left: 3px solid {meta['color']};">
                <div style="font-size:2rem; margin-bottom:0.5rem;">{meta['emoji']}</div>
                <div style="font-family:'Rajdhani',sans-serif; font-size:1.3rem; font-weight:700;
                            color:{meta['color']}; margin-bottom:0.4rem;">
                    {meta['name']}
                </div>
                <div style="color:#8888AA; font-size:0.75rem; letter-spacing:0.04em; margin-bottom:0.8rem;">
                    {traits}
                </div>
                <div style="color:#C0C0D5; font-size:0.85rem; line-height:1.8;">
                    {circuit_list}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── Teaser Heatmap ─────────────────────────────────────────────────────────────
st.markdown("### 🏆 Driver Affinity Teaser — Podium Rate by Cluster")
st.caption("Which drivers thrive on which track DNA? Full analysis on the Driver Affinity page.")

if not affinity_df.empty:
    # Pivot for heatmap
    pivot = affinity_df.pivot_table(
        index="driver_name",
        columns="cluster_name",
        values="podium_rate",
        aggfunc="mean",
    )

    # Sort drivers by overall mean podium rate
    pivot["_mean"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("_mean", ascending=True).drop("_mean", axis=1)

    # Build plotly heatmap
    z_vals = pivot.values
    y_labels = pivot.index.tolist()
    x_labels = pivot.columns.tolist()

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            colorscale=[
                [0.0, "#0D0D18"],
                [0.2, "#1A1040"],
                [0.4, "#2D0A3D"],
                [0.6, "#8B0020"],
                [0.8, "#CC0030"],
                [1.0, "#E8002D"],
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text="Podium Rate", font=dict(color="#8888AA", size=11)),
                tickformat=".0%",
                tickfont=dict(color="#8888AA", size=10),
                bgcolor="rgba(0,0,0,0)",
                bordercolor="#2A2A3E",
            ),
            hovertemplate="<b>%{y}</b><br>%{x}<br>Podium Rate: %{z:.1%}<extra></extra>",
            zmin=0,
            zmax=1,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#F0F0F5"),
        height=max(400, len(y_labels) * 22),
        margin=dict(l=10, r=10, t=30, b=10),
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
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No affinity data available yet. Race results may still be loading.")

st.markdown("---")

# ── Key Findings ───────────────────────────────────────────────────────────────
st.markdown("### 🔍 Key Findings")

findings = [
    {
        "icon": "⚡",
        "color": "#FFD700",
        "title": "Safety Car Probability is the Strongest Cluster Differentiator",
        "body": "Correlation of 0.84 between street circuit flag and safety car probability. Street Fighters show 3× the SC rate of Power Tracks.",
    },
    {
        "icon": "🏙️",
        "color": "#E8002D",
        "title": "Street Circuits Form the Tightest Cluster in PCA Space",
        "body": "Monaco, Baku, Singapore, and Jeddah cluster so tightly they're nearly indistinguishable in PCA — confirming a genuinely distinct DNA.",
    },
    {
        "icon": "📉",
        "color": "#00D2BE",
        "title": "Driver Podium Rates Swing by >30% Across Cluster Types",
        "body": "Even within the same season, the same car can produce vastly different results depending on track personality — evidence of driver-track affinity.",
    },
    {
        "icon": "🔧",
        "color": "#6B7FD7",
        "title": "Altitude Separates Mexico as an Outlier in Technical Temples",
        "body": "Mexico City's 2,240m altitude (3× the next highest circuit) creates unique aerodynamic behaviour, making it the most distinct data point in Cluster 2.",
    },
]

for f in findings:
    st.markdown(
        f"""
        <div style="background:#12121A; border:1px solid #2A2A3E; border-left:4px solid {f['color']};
                    border-radius:10px; padding:1rem 1.25rem; margin-bottom:0.75rem; display:flex; gap:1rem;">
            <div style="font-size:1.5rem; flex-shrink:0;">{f['icon']}</div>
            <div>
                <div style="font-family:'Rajdhani',sans-serif; font-weight:600; color:#F0F0F5;
                            font-size:1rem; margin-bottom:0.25rem;">{f['title']}</div>
                <div style="color:#8888AA; font-size:0.875rem; line-height:1.6;">{f['body']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
