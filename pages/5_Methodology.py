"""
Page 5 — Methodology: Elbow curve, PCA explained variance, feature correlation, and written explanation.
"""

import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import pandas as pd
import numpy as np

# ── Data ──────────────────────────────────────────────────────────────────────
data = st.session_state.get("app_data")
if not data:
    st.error("Data not loaded. Please restart the app.")
    st.stop()

circuit_df = data["circuit_df"]
pipeline = data["pipeline"]
cluster_meta = pipeline["cluster_meta"]
elbow = pipeline["elbow_data"]
feature_cols = pipeline["feature_cols"]

# ── Page Header ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:1.5rem;">
        <div class="f1-badge">🔬 METHODOLOGY</div>
        <h1 style="margin:0.5rem 0 0.25rem 0;">How It Works</h1>
        <p style="color:#8888AA;">
            A transparent walkthrough of the data pipeline — from raw circuit features
            to cluster assignments and driver affinity scores.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Pipeline Diagram ───────────────────────────────────────────────────────────
st.markdown("### 🔄 Pipeline Overview")
st.markdown(
    """
    <div style="display:flex; align-items:center; gap:0; flex-wrap:wrap; margin:1rem 0 2rem 0;">
    """ + "".join([
        f"""
        <div style="background:#12121A; border:1px solid #2A2A3E; border-radius:10px;
                    padding:0.75rem 1.25rem; text-align:center; min-width:130px;">
            <div style="font-size:1.4rem;">{icon}</div>
            <div style="font-family:'Rajdhani',sans-serif; font-weight:600; color:#F0F0F5;
                        font-size:0.95rem; margin-top:4px;">{title}</div>
            <div style="color:#8888AA; font-size:0.72rem; margin-top:2px;">{sub}</div>
        </div>
        {"<div style='color:#E8002D; font-size:1.5rem; padding:0 8px;'>→</div>" if i < 5 else ""}
        """
        for i, (icon, title, sub) in enumerate([
            ("📊", "Circuit Features", "25 circuits × 9 features"),
            ("📐", "StandardScaler", "Zero mean, unit variance"),
            ("🔍", "K-Means (k=4)", "Cluster assignment"),
            ("🎯", "Label Remapping", "Semantic naming"),
            ("📉", "PCA (2D)", "Visualisation"),
            ("🏆", "Driver Affinity", "Win/podium rates"),
        ])
    ]) + """
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["📈 Elbow & Silhouette", "📉 PCA Variance", "🌡️ Feature Correlation", "📝 Written Explainer"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: ELBOW + SILHOUETTE
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### Elbow Method — Choosing k=4")
    st.caption(
        "Inertia (within-cluster sum of squares) drops rapidly up to k=4, then flattens — "
        "indicating k=4 captures most structure without over-fragmenting."
    )

    k_vals = elbow["k_values"]
    inertias = elbow["inertias"]
    sils = elbow["silhouette_scores"]

    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(
        x=k_vals, y=inertias,
        mode="lines+markers",
        name="Inertia",
        line=dict(color="#E8002D", width=2.5),
        marker=dict(size=8, color="#E8002D", line=dict(width=2, color="#0A0A0F")),
        hovertemplate="k=%{x}<br>Inertia: %{y:.1f}<extra></extra>",
    ))
    # Annotate k=4
    fig_elbow.add_vline(
        x=4, line=dict(color="#FFD700", width=1.5, dash="dash"),
        annotation_text="k = 4 (selected)",
        annotation_font=dict(color="#FFD700", size=11),
        annotation_position="top right",
    )
    fig_elbow.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=340,
        margin=dict(l=20, r=20, t=30, b=20),
        font=dict(color="#F0F0F5"),
        xaxis=dict(
            title="Number of Clusters (k)",
            tickmode="linear", dtick=1,
            gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
            title_font=dict(color="#8888AA"),
        ),
        yaxis=dict(
            title="Inertia (WCSS)",
            gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
            title_font=dict(color="#8888AA"),
        ),
        showlegend=False,
    )
    st.plotly_chart(fig_elbow, use_container_width=True)

    st.markdown("#### Silhouette Scores")
    st.caption(
        "Silhouette score measures how well each point fits its own cluster vs neighbours. "
        "Higher is better (max = 1.0). k=4 achieves a strong score."
    )

    sil_vals = [s if s is not None else 0 for s in sils]
    colors_sil = ["#E8002D" if k == 4 else "#2A2A3E" for k in k_vals]
    fig_sil = go.Figure(go.Bar(
        x=k_vals, y=sil_vals,
        marker=dict(color=colors_sil, line=dict(width=0)),
        text=[f"{v:.3f}" for v in sil_vals],
        textposition="outside",
        textfont=dict(color="#C0C0D5", size=11),
        hovertemplate="k=%{x}<br>Silhouette: %{y:.3f}<extra></extra>",
    ))
    fig_sil.add_vline(
        x=4, line=dict(color="#FFD700", width=1.5, dash="dash"),
    )
    fig_sil.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=20, r=20, t=30, b=20),
        font=dict(color="#F0F0F5"),
        xaxis=dict(
            title="k", tickmode="linear", dtick=1,
            gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
        ),
        yaxis=dict(
            title="Silhouette Score", range=[0, max(sil_vals) * 1.25],
            gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
        ),
        showlegend=False,
    )
    st.plotly_chart(fig_sil, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: PCA EXPLAINED VARIANCE
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### PCA Explained Variance")
    st.caption(
        "How much of the total dataset variance is captured by each principal component. "
        "PC1 + PC2 together explain the 2D scatter plot you see in the Explore Circuits page."
    )

    ev = pipeline["pca_explained_variance"]
    n_components = len(ev)
    cumulative = np.cumsum(ev)

    fig_pca = go.Figure()
    fig_pca.add_trace(go.Bar(
        x=[f"PC{i+1}" for i in range(n_components)],
        y=ev,
        marker=dict(
            color=["#E8002D" if i < 2 else "#2A2A3E" for i in range(n_components)],
        ),
        name="Individual",
        text=[f"{v:.1%}" for v in ev],
        textposition="outside",
        textfont=dict(color="#C0C0D5", size=11),
    ))
    fig_pca.add_trace(go.Scatter(
        x=[f"PC{i+1}" for i in range(n_components)],
        y=cumulative,
        mode="lines+markers",
        name="Cumulative",
        line=dict(color="#00D2BE", width=2),
        marker=dict(size=7, color="#00D2BE"),
        yaxis="y2",
    ))
    fig_pca.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
        font=dict(color="#F0F0F5"),
        xaxis=dict(gridcolor="#1E1E2E", tickfont=dict(color="#C0C0D5")),
        yaxis=dict(
            title="Explained Variance Ratio", tickformat=".0%",
            gridcolor="#1E1E2E", tickfont=dict(color="#8888AA"),
            title_font=dict(color="#8888AA"),
        ),
        yaxis2=dict(
            title="Cumulative Variance",
            overlaying="y", side="right",
            tickformat=".0%",
            tickfont=dict(color="#00D2BE"),
            title_font=dict(color="#00D2BE"),
            showgrid=False,
        ),
        legend=dict(
            bgcolor="rgba(18,18,26,0.9)", bordercolor="#2A2A3E",
            borderwidth=1, font=dict(color="#F0F0F5"),
        ),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    # PCA loadings table
    st.markdown("#### PCA Loadings — PC1 and PC2")
    st.caption("How much each feature contributes to each principal component. Large absolute values = stronger contribution.")
    loadings = pipeline["feature_importance"][["PC1", "PC2", "importance"]].copy()
    loadings.index.name = "Feature"
    loadings = loadings.reset_index()
    loadings.columns = ["Feature", "PC1 Loading", "PC2 Loading", "Importance"]
    loadings["PC1 Loading"] = loadings["PC1 Loading"].map("{:.3f}".format)
    loadings["PC2 Loading"] = loadings["PC2 Loading"].map("{:.3f}".format)
    loadings["Importance"] = loadings["Importance"].map("{:.3f}".format)
    st.dataframe(loadings, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: FEATURE CORRELATION
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Feature Correlation Heatmap")
    st.caption(
        "Pearson correlation between all 9 circuit features. "
        "Strong positive/negative correlations reveal inherent structure in the data."
    )

    all_numeric_cols = pipeline.get("all_numeric_cols", feature_cols)
    numeric_df = circuit_df[[c for c in all_numeric_cols if c in circuit_df.columns]]
    corr = numeric_df.corr()

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0, "#00D2BE"],
            [0.5, "#0A0A0F"],
            [1.0, "#E8002D"],
        ],
        zmin=-1, zmax=1,
        showscale=True,
        colorbar=dict(
            title=dict(text="Pearson r", font=dict(color="#8888AA", size=11)),
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=["-1.0", "-0.5", "0", "+0.5", "+1.0"],
            tickfont=dict(color="#8888AA", size=10),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="#2A2A3E",
        ),
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=10, color="#C0C0D5"),
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>r = %{z:.2f}<extra></extra>",
    ))
    fig_corr.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=500,
        margin=dict(l=10, r=10, t=20, b=10),
        font=dict(color="#F0F0F5"),
        xaxis=dict(tickfont=dict(color="#C0C0D5", size=10), tickangle=-35),
        yaxis=dict(tickfont=dict(color="#C0C0D5", size=10)),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Strong correlations table
    st.markdown("#### Strongest Correlations (|r| > 0.5)")
    corr_pairs = []
    for i, r in enumerate(corr.index):
        for j, c in enumerate(corr.columns):
            if i < j:
                val = corr.iloc[i, j]
                if abs(val) > 0.5:
                    corr_pairs.append({"Feature A": r, "Feature B": c, "Pearson r": f"{val:.3f}", "|r|": abs(val)})
    if corr_pairs:
        cp_df = pd.DataFrame(corr_pairs).sort_values("|r|", ascending=False).drop("|r|", axis=1)
        st.dataframe(cp_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No correlation pairs above 0.5.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: WRITTEN EXPLAINER
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("""
### Why K-Means?

**K-Means** is an unsupervised algorithm that partitions n data points into k clusters by minimising
the within-cluster sum of squared distances to cluster centroids. It's ideal here because:

- We have a small, clean feature matrix (25 × 9) — no curse of dimensionality
- We want hard cluster assignments, not fuzzy probabilities
- The result is interpretable and visualisable via PCA

### Why k = 4?

We selected k=4 by combining two criteria:

1. **Elbow method**: Inertia drops sharply from k=2 to k=4, then flattens
2. **Silhouette score**: k=4 produces well-separated, cohesive clusters
3. **Domain interpretability**: The 4 clusters map cleanly onto known F1 circuit archetypes

### Feature Engineering

All 9 features were compiled from:
- Official F1 Circuit Guide (technical notes)
- Wikipedia lap records and circuit statistics
- Historical safety car data (2010–2024)
- FIA DRS zone documentation for overtaking difficulty

Features were **StandardScaler** normalised before clustering to prevent
high-variance features (e.g. `avg_top_speed_kmh`) from dominating distance calculations.

### Driver Affinity Score

For each **driver × cluster** pair across 2018–2024:

```
affinity_score = 0.50 × podium_rate
              + 0.30 × (avg_points / max_points)
              + 0.20 × win_rate
```

Only combinations with **≥3 races** at that cluster type are included to ensure
statistical validity. Drivers with only 1–2 races at a cluster type would produce
misleading 0% or 100% rates.

### What This Doesn't Capture

- **Car competitiveness**: A driver in a dominant car inflates their affinity scores
- **Season-to-season rule changes**: Aero regulations shift which circuits suit which cars
- **Weather events**: Rain races radically alter results (Monaco 2021, etc.)
- **Strategy and team calls**: Some "losses" are deliberate (team orders, tyre experiments)

This analysis is descriptive, not causal. It surfaces patterns worth investigating, not definitive rankings.
""")

    # Feature descriptions table
    st.markdown("### Circuit Feature Dictionary")
    feature_dict = pd.DataFrame([
        {"Feature": "lap_length_km", "Description": "Circuit lap distance in kilometres", "Range": "3.3 – 7.0 km", "Source": "FIA"},
        {"Feature": "corners_count", "Description": "Total number of corners per lap", "Range": "10 – 27", "Source": "Wikipedia"},
        {"Feature": "avg_top_speed_kmh", "Description": "Average peak speed recorded in qualifying", "Range": "160 – 370 km/h", "Source": "F1 Technical"},
        {"Feature": "downforce_level", "Description": "Wing configuration required (1=min, 10=max)", "Range": "1 – 9", "Source": "F1 Technical"},
        {"Feature": "street_circuit", "Description": "Binary: is this a temporary street layout?", "Range": "0 or 1", "Source": "FIA"},
        {"Feature": "overtaking_difficulty", "Description": "Historical overtaking difficulty (1=easy, 10=impossible)", "Range": "3 – 10", "Source": "Historical data"},
        {"Feature": "tyre_degradation", "Description": "Tyre wear severity per lap (1=low, 10=extreme)", "Range": "4 – 9", "Source": "Pirelli"},
        {"Feature": "safety_car_probability", "Description": "Historical probability of at least one SC per race", "Range": "0.28 – 0.72", "Source": "Historical records"},
        {"Feature": "altitude_m", "Description": "Circuit altitude above sea level in metres", "Range": "0 – 2240 m", "Source": "Geography"},
    ])
    st.dataframe(feature_dict, use_container_width=True, hide_index=True)
