"""
app.py — F1 Circuit DNA: Main Streamlit entry point.

Loads and caches all data, then delegates to page modules.
"""

import sys
from pathlib import Path

import streamlit as st

# Ensure src/ is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Circuit DNA — F1 Track Clustering",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "F1 Circuit DNA — Unsupervised ML to classify F1 circuits by racing personality and reveal driver affinities.",
    },
)

# ── Global CSS / Dark F1 Theme ────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Rajdhani:wght@400;500;600;700&display=swap');

    /* ── Root variables ── */
    :root {
        --f1-red: #E8002D;
        --f1-red-dark: #B30023;
        --f1-gold: #FFD700;
        --f1-teal: #00D2BE;
        --f1-purple: #6B7FD7;
        --bg-primary: #0A0A0F;
        --bg-card: #12121A;
        --bg-card-hover: #1A1A26;
        --text-primary: #F0F0F5;
        --text-secondary: #8888AA;
        --border: #2A2A3E;
    }

    /* ── Global background ── */
    .stApp {
        background-color: var(--bg-primary);
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D0D18 0%, #0A0A14 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--text-primary);
    }

    /* ── Typography ── */
    h1, h2, h3 { font-family: 'Rajdhani', sans-serif; letter-spacing: 0.02em; }
    h1 { font-size: 2.8rem; font-weight: 700; }
    h2 { font-size: 1.9rem; font-weight: 600; }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        transition: border-color 0.2s;
    }
    [data-testid="stMetric"]:hover { border-color: var(--f1-red); }
    [data-testid="stMetricLabel"] { color: var(--text-secondary) !important; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
    [data-testid="stMetricValue"] { color: var(--text-primary) !important; font-family: 'Rajdhani', sans-serif; font-size: 2rem !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: var(--f1-red) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.06em !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        background: var(--f1-red-dark) !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(232, 0, 45, 0.3) !important;
    }

    /* ── Select boxes and sliders ── */
    .stSelectbox > div > div {
        background: var(--bg-card) !important;
        border-color: var(--border) !important;
        color: var(--text-primary) !important;
    }

    /* ── Divider ── */
    hr { border-color: var(--border) !important; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: transparent;
        border-bottom: 2px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--text-secondary);
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        letter-spacing: 0.06em;
    }
    .stTabs [aria-selected="true"] {
        color: var(--f1-red) !important;
        border-bottom-color: var(--f1-red) !important;
    }

    /* ── Sidebar nav ── */
    [data-testid="stSidebarNavLink"] {
        font-family: 'Rajdhani', sans-serif;
        font-weight: 500;
        letter-spacing: 0.04em;
        color: var(--text-secondary);
        border-radius: 8px;
        margin: 2px 0;
        transition: all 0.2s;
    }
    [data-testid="stSidebarNavLink"]:hover { color: var(--text-primary) !important; background: var(--bg-card-hover) !important; }
    [data-testid="stSidebarNavLinkActive"] { color: var(--f1-red) !important; background: rgba(232, 0, 45, 0.1) !important; }

    /* ── Plotly chart background ── */
    .js-plotly-plot .plotly .bg { fill: transparent !important; }

    /* ── Alert / info boxes ── */
    .stAlert {
        border-radius: 10px;
        border-left-width: 4px;
    }

    /* ── Progress bar ── */
    .stProgress > div > div { background: var(--f1-red) !important; }

    /* ── Data editor / dataframe ── */
    [data-testid="stDataFrameContainer"] {
        border: 1px solid var(--border);
        border-radius: 10px;
    }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: var(--f1-red) !important; }

    /* ── Custom hero section ── */
    .f1-hero {
        background: linear-gradient(135deg, #0D0D18 0%, #1A0A18 50%, #0D1020 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .f1-hero::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(232,0,45,0.08) 0%, transparent 70%);
        pointer-events: none;
    }
    .f1-badge {
        display: inline-block;
        background: rgba(232, 0, 45, 0.15);
        border: 1px solid rgba(232, 0, 45, 0.4);
        color: var(--f1-red);
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        font-size: 0.8rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 1rem;
    }
    .cluster-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.25rem;
        transition: all 0.25s ease;
        height: 100%;
    }
    .cluster-card:hover {
        border-color: #333355;
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.3);
    }
    .insight-number {
        font-family: 'Rajdhani', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        line-height: 1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data Loading (cached at app level) ────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_all_data():
    """Load and cache the full pipeline output."""
    from src.data_loader import load_circuit_features, load_race_results
    from src.clustering import run_pipeline
    from src.driver_affinity import compute_affinity

    circuit_df = load_circuit_features()
    pipeline = run_pipeline(circuit_df)

    results_df = load_race_results()
    affinity_df = compute_affinity(
        results_df,
        pipeline["circuit_df_clustered"],
        min_races=3,
    )

    return {
        "circuit_df": pipeline["circuit_df_clustered"],
        "results_df": results_df,
        "affinity_df": affinity_df,
        "pipeline": pipeline,
    }


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.5rem 0 1.5rem 0;">
            <div style="font-family: 'Rajdhani', sans-serif; font-size: 1.6rem; font-weight: 700; color: #F0F0F5; line-height: 1.1;">
                🏎️ Circuit DNA
            </div>
            <div style="color: #8888AA; font-size: 0.8rem; margin-top: 4px; letter-spacing: 0.06em;">
                F1 TRACK CLUSTERING
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Data loading status
    with st.spinner("Loading F1 data…"):
        try:
            data = load_all_data()
            st.session_state["app_data"] = data
            n_races = len(data["results_df"])
            n_drivers = data["results_df"]["driver_id"].nunique()
            st.success(f"✅ {n_races:,} race results loaded")
        except Exception as e:
            st.error(f"Failed to load data: {e}")
            data = None

    st.markdown("---")
    st.markdown(
        """
        <div style="color: #8888AA; font-size: 0.75rem; line-height: 1.8;">
            <b style="color:#F0F0F5;">Data Sources</b><br>
            Jolpica F1 API (2018–2024)<br>
            F1 Technical Specifications<br>
            Historical safety car data
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Main Page (redirect hint) ─────────────────────────────────────────────────
pg = st.navigation(
    [
        st.Page("pages/1_Home.py", title="Home", icon="🏠"),
        st.Page("pages/2_Explore_Circuits.py", title="Explore Circuits", icon="🗺️"),
        st.Page("pages/3_Driver_Affinity.py", title="Driver Affinity", icon="🏆"),
        st.Page("pages/4_Head_to_Head.py", title="Head to Head", icon="⚔️"),
        st.Page("pages/5_Methodology.py", title="Methodology", icon="🔬"),
    ]
)
pg.run()
