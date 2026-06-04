"""
Page 4 — Head to Head: Compare two drivers across all cluster types.
"""

import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import numpy as np

from src.driver_affinity import get_head_to_head

# ── Data ──────────────────────────────────────────────────────────────────────
data = st.session_state.get("app_data")
if not data:
    st.error("Data not loaded. Please restart the app.")
    st.stop()

affinity_df = data["affinity_df"]
pipeline = data["pipeline"]
cluster_meta = pipeline["cluster_meta"]

CLUSTER_COLORS = {cid: meta["color"] for cid, meta in cluster_meta.items()}
CLUSTER_LABELS = {cid: f"{meta['emoji']} {meta['name']}" for cid, meta in cluster_meta.items()}

# ── Page Header ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:1.5rem;">
        <div class="f1-badge">⚔️ HEAD TO HEAD</div>
        <h1 style="margin:0.5rem 0 0.25rem 0;">Head to Head</h1>
        <p style="color:#8888AA;">Pick any two drivers and compare their circuit DNA affinity side by side.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if affinity_df.empty:
    st.warning("No race data loaded yet.")
    st.stop()

all_drivers = sorted(affinity_df["driver_name"].unique().tolist())

# ── Driver Selection ───────────────────────────────────────────────────────────
col_d1, col_vs, col_d2 = st.columns([5, 1, 5])

DEFAULT_D1 = "Max Verstappen" if "Max Verstappen" in all_drivers else all_drivers[0]
DEFAULT_D2 = "Lewis Hamilton" if "Lewis Hamilton" in all_drivers else (all_drivers[1] if len(all_drivers) > 1 else all_drivers[0])

with col_d1:
    driver1 = st.selectbox("Driver 1", all_drivers, index=all_drivers.index(DEFAULT_D1), key="d1")
with col_vs:
    st.markdown(
        """<div style="text-align:center; font-family:'Rajdhani',sans-serif;
                       font-size:2rem; font-weight:700; color:#E8002D;
                       padding-top:1.75rem;">VS</div>""",
        unsafe_allow_html=True,
    )
with col_d2:
    d2_options = [d for d in all_drivers if d != driver1]
    default_d2_idx = d2_options.index(DEFAULT_D2) if DEFAULT_D2 in d2_options else 0
    driver2 = st.selectbox("Driver 2", d2_options, index=default_d2_idx, key="d2")

st.markdown("---")

# ── Build comparison data ──────────────────────────────────────────────────────
d1_data = affinity_df[affinity_df["driver_name"] == driver1].set_index("cluster_name")
d2_data = affinity_df[affinity_df["driver_name"] == driver2].set_index("cluster_name")

all_cluster_names = list(CLUSTER_LABELS.values())

metrics = ["podium_rate", "win_rate", "avg_points", "race_count"]
metric_labels = ["Podium Rate", "Win Rate", "Avg Points", "Races"]
metric_fmts = ["{:.1%}", "{:.1%}", "{:.1f}", "{:.0f}"]

# ── Summary Cards ──────────────────────────────────────────────────────────────
D1_COLOR = "#E8002D"
D2_COLOR = "#00D2BE"

col1, col2 = st.columns(2)

def driver_summary_card(driver_name, driver_data_indexed, color):
    total_races = driver_data_indexed["race_count"].sum() if not driver_data_indexed.empty else 0
    avg_podium = driver_data_indexed["podium_rate"].mean() if not driver_data_indexed.empty else 0
    best = driver_data_indexed["podium_rate"].idxmax() if not driver_data_indexed.empty else "—"
    worst = driver_data_indexed["podium_rate"].idxmin() if not driver_data_indexed.empty else "—"
    return f"""
    <div style="background:#12121A; border:1px solid #2A2A3E; border-top:3px solid {color};
                border-radius:12px; padding:1.5rem;">
        <div style="font-family:'Rajdhani',sans-serif; font-size:1.5rem; font-weight:700;
                    color:{color}; margin-bottom:1rem;">{driver_name}</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem;">
            <div>
                <div style="color:#8888AA; font-size:0.75rem; text-transform:uppercase; letter-spacing:.07em;">Races</div>
                <div style="font-family:'Rajdhani',sans-serif; font-size:2rem; font-weight:700; color:#F0F0F5;">{int(total_races)}</div>
            </div>
            <div>
                <div style="color:#8888AA; font-size:0.75rem; text-transform:uppercase; letter-spacing:.07em;">Avg Podium Rate</div>
                <div style="font-family:'Rajdhani',sans-serif; font-size:2rem; font-weight:700; color:#F0F0F5;">{avg_podium:.1%}</div>
            </div>
        </div>
        <div style="margin-top:1rem; font-size:0.85rem; color:#C0C0D5;">
            🟢 Best: <b>{best}</b><br>
            🔴 Worst: <b>{worst}</b>
        </div>
    </div>
    """

with col1:
    st.markdown(driver_summary_card(driver1, d1_data, D1_COLOR), unsafe_allow_html=True)
with col2:
    st.markdown(driver_summary_card(driver2, d2_data, D2_COLOR), unsafe_allow_html=True)

st.markdown("---")

# ── Radar Comparison ───────────────────────────────────────────────────────────
st.markdown("### 📡 Affinity Radar — Podium Rate by Cluster")

radar_labels = all_cluster_names + [all_cluster_names[0]]  # close loop

def get_radar_vals(driver_data_indexed, cluster_names):
    vals = []
    for cn in cluster_names:
        if cn in driver_data_indexed.index:
            vals.append(driver_data_indexed.loc[cn, "podium_rate"])
        else:
            vals.append(0.0)
    return vals

d1_vals = get_radar_vals(d1_data, all_cluster_names) + [get_radar_vals(d1_data, all_cluster_names)[0]]
d2_vals = get_radar_vals(d2_data, all_cluster_names) + [get_radar_vals(d2_data, all_cluster_names)[0]]

fig_radar = go.Figure()
fig_radar.add_trace(go.Scatterpolar(
    r=d1_vals, theta=radar_labels, fill="toself",
    fillcolor="rgba(232, 0, 45, 0.15)", line=dict(color=D1_COLOR, width=2.5),
    marker=dict(size=7, color=D1_COLOR),
    name=driver1,
    hovertemplate="<b>" + driver1 + "</b><br>%{theta}<br>Podium Rate: %{r:.1%}<extra></extra>",
))
fig_radar.add_trace(go.Scatterpolar(
    r=d2_vals, theta=radar_labels, fill="toself",
    fillcolor="rgba(0, 210, 190, 0.15)", line=dict(color=D2_COLOR, width=2.5),
    marker=dict(size=7, color=D2_COLOR),
    name=driver2,
    hovertemplate="<b>" + driver2 + "</b><br>%{theta}<br>Podium Rate: %{r:.1%}<extra></extra>",
))
fig_radar.update_layout(
    polar=dict(
        bgcolor="rgba(18,18,26,0.6)",
        radialaxis=dict(
            visible=True, range=[0, 1],
            tickformat=".0%",
            tickfont=dict(color="#8888AA", size=9),
            gridcolor="#2A2A3E", linecolor="#2A2A3E",
        ),
        angularaxis=dict(
            tickfont=dict(color="#C0C0D5", size=12),
            gridcolor="#2A2A3E", linecolor="#2A2A3E",
        ),
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    height=460,
    legend=dict(
        bgcolor="rgba(18,18,26,0.9)", bordercolor="#2A2A3E",
        borderwidth=1, font=dict(color="#F0F0F5", size=13),
        orientation="h", x=0.5, xanchor="center", y=-0.05,
    ),
    margin=dict(l=40, r=40, t=30, b=60),
)
st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("---")

# ── Side-by-Side Bar Chart ──────────────────────────────────────────────────────
st.markdown("### 📊 Cluster Comparison — Podium Rate")

metric_sel_label = st.radio(
    "Metric",
    ["Podium Rate", "Win Rate", "Avg Points"],
    horizontal=True,
    key="h2h_metric",
)
metric_sel = {"Podium Rate": "podium_rate", "Win Rate": "win_rate", "Avg Points": "avg_points"}[metric_sel_label]
is_pct = metric_sel in ("podium_rate", "win_rate")

d1_bar = [d1_data.loc[cn, metric_sel] if cn in d1_data.index else np.nan for cn in all_cluster_names]
d2_bar = [d2_data.loc[cn, metric_sel] if cn in d2_data.index else np.nan for cn in all_cluster_names]

fig_bar = go.Figure()
fig_bar.add_trace(go.Bar(
    name=driver1, x=all_cluster_names, y=d1_bar,
    marker=dict(color=D1_COLOR, opacity=0.9),
    text=[f"{v:.1%}" if (is_pct and not np.isnan(v)) else (f"{v:.1f}" if not np.isnan(v) else "N/A") for v in d1_bar],
    textposition="outside",
    textfont=dict(color="#C0C0D5", size=11),
))
fig_bar.add_trace(go.Bar(
    name=driver2, x=all_cluster_names, y=d2_bar,
    marker=dict(color=D2_COLOR, opacity=0.9),
    text=[f"{v:.1%}" if (is_pct and not np.isnan(v)) else (f"{v:.1f}" if not np.isnan(v) else "N/A") for v in d2_bar],
    textposition="outside",
    textfont=dict(color="#C0C0D5", size=11),
))
fig_bar.update_layout(
    barmode="group",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=380,
    margin=dict(l=10, r=10, t=30, b=10),
    font=dict(color="#F0F0F5"),
    legend=dict(
        bgcolor="rgba(18,18,26,0.9)", bordercolor="#2A2A3E",
        borderwidth=1, font=dict(color="#F0F0F5", size=12),
    ),
    xaxis=dict(tickfont=dict(color="#C0C0D5", size=11), gridcolor="#1E1E2E"),
    yaxis=dict(
        tickformat=".0%" if is_pct else ".0f",
        gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
        zeroline=False,
    ),
)
st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ── Detailed Stats Table ───────────────────────────────────────────────────────
st.markdown("### 📋 Full Comparison Table")

rows = []
for cn in all_cluster_names:
    row = {"Cluster": cn}
    for metric, label, fmt in zip(metrics, metric_labels, metric_fmts):
        v1 = d1_data.loc[cn, metric] if cn in d1_data.index else np.nan
        v2 = d2_data.loc[cn, metric] if cn in d2_data.index else np.nan
        row[f"{driver1} {label}"] = fmt.format(v1) if not np.isnan(v1) else "—"
        row[f"{driver2} {label}"] = fmt.format(v2) if not np.isnan(v2) else "—"
        # Who wins this metric?
        if not np.isnan(v1) and not np.isnan(v2):
            row[f"Edge ({label})"] = f"✅ {driver1}" if v1 > v2 else (f"✅ {driver2}" if v2 > v1 else "🤝 Tied")
        else:
            row[f"Edge ({label})"] = "—"
    rows.append(row)

comparison_df = pd.DataFrame(rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)
