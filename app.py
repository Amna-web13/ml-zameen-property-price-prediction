"""
app.py
------
Zameen AI – House Price Prediction System
Kawaii glassmorphism Streamlit dashboard.

Run:  streamlit run app.py
"""

import os, time, io, base64, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ── Local modules ──────────────────────────────────────────────────────────
from preprocessing  import load_and_preprocess, get_dataset_summary
from model_training import train_all_models, get_feature_importances, load_best_model
from utils import (
    plot_price_distribution, plot_price_vs_area, plot_location_prices,
    plot_correlation_heatmap, plot_model_comparison_r2,
    plot_model_comparison_errors, plot_feature_importance,
    plot_actual_vs_predicted, plot_room_distributions,
)

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zameen AI ✿",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS  –  Soft Maroon × Baby Blue Kawaii Glassmorphism
# ══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=Nunito:wght@300;400;600;700&display=swap');

/* ── CSS variables ── */
:root {
    --maroon:      #7D2B3B;
    --dusty-rose:  #B85C6B;
    --soft-pink:   #F2A7B7;
    --baby-blue:   #A8D5E2;
    --sky:         #C5E8F0;
    --cream:       #FFF5F7;
    --lavender:    #D4B8E0;
    --gold:        #F5C842;
    --text-dark:   #3A1520;
    --glass-bg:    rgba(255,245,247,0.55);
    --glass-border:rgba(255,180,200,0.35);
    --glass-shadow:rgba(125,43,59,0.12);
}

/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Nunito', sans-serif;
    color: var(--text-dark);
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #fce4ec 0%, #e3f4f9 40%, #f8e8f0 70%, #d4e8f7 100%);
    min-height: 100vh;
}

/* floating orbs */
[data-testid="stAppViewContainer"]::before {
    content:'';
    position:fixed; top:-80px; right:-80px;
    width:320px; height:320px;
    border-radius:50%;
    background:radial-gradient(circle, rgba(168,213,226,0.45) 0%, transparent 70%);
    pointer-events:none; z-index:0;
    animation: floatOrb 8s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::after {
    content:'';
    position:fixed; bottom:-60px; left:-60px;
    width:260px; height:260px;
    border-radius:50%;
    background:radial-gradient(circle, rgba(242,167,183,0.45) 0%, transparent 70%);
    pointer-events:none; z-index:0;
    animation: floatOrb 10s ease-in-out infinite alternate-reverse;
}
@keyframes floatOrb {
    from { transform: translate(0,0) scale(1); }
    to   { transform: translate(20px,20px) scale(1.08); }
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(125,43,59,0.92) 0%, rgba(90,30,50,0.96) 100%) !important;
    border-right: 1px solid rgba(255,180,200,0.2);
}
[data-testid="stSidebar"] * { color: #FFE8EE !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label { color: #FFCCD5 !important; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #F2A7B7 !important; }

/* Sidebar nav buttons */
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,180,200,0.3);
    color: #FFE8EE !important;
    border-radius: 14px;
    font-size: 0.92rem;
    font-family: 'Nunito', sans-serif;
    font-weight: 600;
    width: 100%;
    margin-bottom: 4px;
    transition: all 0.25s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.22);
    transform: translateX(4px);
    border-color: rgba(255,200,215,0.5);
}

/* ── Glass card mixin via class ── */
.glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    box-shadow: 0 8px 32px var(--glass-shadow);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.1rem;
    position: relative;
    overflow: hidden;
}
.glass-card::before {
    content:'';
    position:absolute; top:0; left:0; right:0; height:3px;
    background: linear-gradient(90deg, var(--soft-pink), var(--baby-blue), var(--lavender));
    border-radius: 20px 20px 0 0;
}

/* ── Metric tiles ── */
.metric-tile {
    background: var(--glass-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    box-shadow: 0 4px 20px var(--glass-shadow);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-tile:hover { transform: translateY(-4px); box-shadow: 0 10px 28px var(--glass-shadow); }
.metric-tile .m-icon { font-size: 1.8rem; margin-bottom: 0.3rem; }
.metric-tile .m-val  { font-family:'Playfair Display', serif; font-size:1.5rem;
                        font-weight:700; color:var(--maroon); }
.metric-tile .m-lbl  { font-size:0.75rem; color:var(--dusty-rose);
                        font-weight:600; letter-spacing:0.05em; text-transform:uppercase; }

/* ── Section headings ── */
.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--maroon);
    margin: 0.6rem 0 0.9rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.section-sub {
    font-size: 0.88rem;
    color: var(--dusty-rose);
    font-weight: 400;
    margin-top: -0.6rem;
    margin-bottom: 1rem;
}

/* ── Model results table ── */
.model-table { width:100%; border-collapse:collapse; }
.model-table th {
    background: linear-gradient(90deg, var(--maroon), var(--dusty-rose));
    color: white;
    font-family:'Nunito',sans-serif;
    font-weight:700;
    padding:10px 14px;
    text-align:left;
    font-size:0.85rem;
    letter-spacing:0.04em;
}
.model-table td { padding:9px 14px; font-size:0.88rem; border-bottom:1px solid rgba(255,180,200,0.2); }
.model-table tr:hover td { background:rgba(168,213,226,0.15); }
.best-row td { background:rgba(125,43,59,0.08) !important; font-weight:700; }
.best-row td:first-child::after { content:' 🏆'; }

/* ── Prediction card ── */
.pred-card {
    background: linear-gradient(135deg, rgba(125,43,59,0.88), rgba(184,92,107,0.85));
    backdrop-filter: blur(16px);
    border-radius: 24px;
    padding: 2rem;
    text-align: center;
    color: white;
    box-shadow: 0 12px 40px rgba(125,43,59,0.35);
    position: relative;
    overflow: hidden;
    animation: predPulse 3s ease-in-out infinite;
}
.pred-card::before {
    content:'✦'; position:absolute; top:12px; left:18px;
    font-size:1.2rem; opacity:0.4; animation: spin 6s linear infinite;
}
.pred-card::after {
    content:'✦'; position:absolute; bottom:14px; right:20px;
    font-size:1rem; opacity:0.3; animation: spin 9s linear infinite reverse;
}
@keyframes predPulse {
    0%,100% { box-shadow:0 12px 40px rgba(125,43,59,0.35); }
    50%      { box-shadow:0 16px 50px rgba(125,43,59,0.5); }
}
@keyframes spin { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }
.pred-price { font-family:'Playfair Display',serif; font-size:2.6rem; font-weight:700;
               color:#FFE8EE; text-shadow:0 2px 12px rgba(0,0,0,0.25); }
.pred-label { font-size:0.85rem; letter-spacing:0.12em; text-transform:uppercase;
               opacity:0.75; margin-bottom:0.4rem; }

/* ── Predict button ── */
.stButton > button[kind="primary"], div[data-testid="stForm"] .stButton > button {
    background: linear-gradient(135deg, var(--maroon) 0%, var(--dusty-rose) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    font-family: 'Nunito', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 0.65rem 2.5rem !important;
    letter-spacing: 0.05em !important;
    box-shadow: 0 6px 20px rgba(125,43,59,0.3) !important;
    transition: all 0.25s !important;
    width: 100%;
}
.stButton > button[kind="primary"]:hover, div[data-testid="stForm"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 28px rgba(125,43,59,0.45) !important;
}

/* ── Tab styling ── */
[data-testid="stTabs"] [role="tablist"] {
    gap: 6px;
    border-bottom: 2px solid rgba(255,180,200,0.3);
}
[data-testid="stTabs"] [role="tab"] {
    font-family:'Nunito',sans-serif; font-weight:600;
    border-radius:12px 12px 0 0;
    color: var(--dusty-rose);
    background: rgba(255,245,247,0.4);
    padding: 8px 18px;
    border: 1px solid rgba(255,180,200,0.2);
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: white;
    color: var(--maroon);
    border-bottom: 2px solid white;
}

/* ── Decorative strawberry badge ── */
.strawberry-badge {
    display:inline-block; background:rgba(242,167,183,0.25);
    border:1px solid rgba(242,167,183,0.5); border-radius:30px;
    padding:3px 12px; font-size:0.78rem; color:var(--maroon);
    font-weight:700; letter-spacing:0.04em; margin-left:8px;
}

/* ── Progress / confidence bar ── */
.conf-wrap { background:rgba(200,180,190,0.2); border-radius:99px; height:10px; margin-top:6px; }
.conf-fill  { background:linear-gradient(90deg,var(--soft-pink),var(--baby-blue));
               border-radius:99px; height:100%; transition:width 0.8s ease; }

/* ── Floating decorative particles (pure CSS) ── */
.particles-wrap { position:fixed; top:0; left:0; width:100%; height:100%;
                   pointer-events:none; z-index:0; overflow:hidden; }
.p { position:absolute; font-size:1.1rem; opacity:0.18; animation:floatP 12s ease-in-out infinite; }
.p:nth-child(1)  { top:8%;  left:6%;  animation-delay:0s;   }
.p:nth-child(2)  { top:15%; left:82%; animation-delay:2s;   }
.p:nth-child(3)  { top:40%; left:12%; animation-delay:4s;   }
.p:nth-child(4)  { top:60%; left:88%; animation-delay:1.5s; }
.p:nth-child(5)  { top:75%; left:35%; animation-delay:3s;   }
.p:nth-child(6)  { top:30%; left:55%; animation-delay:5s;   }
.p:nth-child(7)  { top:85%; left:70%; animation-delay:0.5s; }
.p:nth-child(8)  { top:50%; left:45%; animation-delay:6s;   }
@keyframes floatP {
    0%,100% { transform:translateY(0) rotate(0deg); }
    33%      { transform:translateY(-22px) rotate(8deg); }
    66%      { transform:translateY(10px) rotate(-5deg); }
}

/* ── Selectbox & input ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input {
    border-radius: 12px !important;
    border: 1.5px solid rgba(242,167,183,0.5) !important;
    background: rgba(255,245,247,0.7) !important;
}

/* ── Plotly chart container ── */
[data-testid="stPlotlyChart"] {
    background: rgba(255,245,247,0.45);
    border-radius: 16px;
    border: 1px solid rgba(255,180,200,0.2);
    padding: 0.5rem;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(125,43,59,0.25); border-radius: 99px; }

/* ── Download button ── */
.stDownloadButton > button {
    background: rgba(168,213,226,0.3) !important;
    color: var(--maroon) !important;
    border: 1.5px solid rgba(168,213,226,0.6) !important;
    border-radius: 50px !important;
    font-weight: 700 !important;
    font-family: 'Nunito', sans-serif !important;
}
</style>
"""

# ── Decorative floating particles HTML ──────────────────────────────────────
PARTICLES_HTML = """
<div class="particles-wrap">
  <div class="p">🍓</div><div class="p">🌸</div><div class="p">☁️</div>
  <div class="p">✨</div><div class="p">🍓</div><div class="p">💙</div>
  <div class="p">🎀</div><div class="p">⭐</div>
</div>
"""


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def init_session():
    defaults = {
        "page":          "🏠 Home",
        "trained":       False,
        "results":       None,
        "best_name":     None,
        "best_model":    None,
        "df_clean":      None,
        "X_train":       None,
        "X_test":        None,
        "y_train":       None,
        "y_test":        None,
        "feature_names": None,
        "loc_encoder":   None,
        "fitted_models": None,
        "importances":   None,
        "summary":       None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding:1rem 0 0.5rem;'>
            <div style='font-size:2.6rem;'>🍓</div>
            <div style='font-family:"Playfair Display",serif; font-size:1.25rem;
                         font-weight:700; color:#FFE8EE; margin-top:4px;'>
                Zameen AI
            </div>
            <div style='font-size:0.75rem; color:#F2A7B7; letter-spacing:0.1em;
                         text-transform:uppercase; margin-top:2px;'>
                House Price Oracle
            </div>
        </div>
        <hr style='border-color:rgba(255,180,200,0.2); margin:0.8rem 0;'>
        """, unsafe_allow_html=True)

        pages = [
            "🏠 Home",
            "📊 Data Insights",
            "🤖 Train Models",
            "📈 Model Results",
            "🔮 Predict Price",
        ]
        for p in pages:
            if st.button(p, key=f"nav_{p}"):
                st.session_state.page = p

        st.markdown("""
        <hr style='border-color:rgba(255,180,200,0.2); margin:1rem 0;'>
        <div style='text-align:center; font-size:0.72rem; color:#F2A7B7; opacity:0.7;'>
            ✿ Crafted with love & ML ✿<br>Islamabad Property Market
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.trained:
            st.markdown("""
            <div style='text-align:center; margin-top:1rem;
                         background:rgba(168,213,226,0.15); border-radius:12px; padding:0.6rem;'>
                <div style='font-size:0.78rem; color:#A8D5E2;'>✓ Models Trained</div>
                <div style='font-size:0.85rem; color:#FFE8EE; font-weight:700;'>
            """ + (st.session_state.best_name or "") + """
                </div>
                <div style='font-size:0.72rem; color:#F2A7B7;'>Best Model 🏆</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HOME PAGE
# ══════════════════════════════════════════════════════════════════════════════

def page_home():
    st.markdown("""
    <div style='text-align:center; padding: 1.5rem 0 0.5rem;'>
        <div style='font-size:3.5rem; margin-bottom:0.3rem;'>🍓✨🏡✨🍓</div>
        <h1 style='font-family:"Playfair Display",serif; font-size:2.4rem;
                    color:#7D2B3B; margin:0; font-weight:700;'>
            Zameen AI
        </h1>
        <p style='color:#B85C6B; font-size:1rem; margin-top:0.4rem;
                   font-weight:600; letter-spacing:0.06em; text-transform:uppercase;'>
            Islamabad House Price Prediction System
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Load data on first visit
    csv_path = os.path.join(os.path.dirname(__file__), "dataset", "zameen_expanded.csv")
    if not os.path.exists(csv_path):
        st.error("⚠️ Dataset not found. Please place `zameen_expanded.csv` in the `dataset/` folder.")
        return

    if st.session_state.df_clean is None:
        with st.spinner("🌸 Loading & preprocessing data…"):
            df_clean, X, y, feat_names, loc_enc = load_and_preprocess(csv_path)
            st.session_state.df_clean      = df_clean
            st.session_state.X             = X
            st.session_state.y             = y
            st.session_state.feature_names = feat_names
            st.session_state.loc_encoder   = loc_enc
            st.session_state.summary       = get_dataset_summary(df_clean)

    s = st.session_state.summary

    # ── Key metric tiles ──────────────────────────────────────────────────
    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    tiles = [
        (c1, "🏡", f"{s['total_properties']:,}", "Properties"),
        (c2, "💰", f"₨ {s['avg_price_lakhs']:.0f}L", "Avg Price"),
        (c3, "📍", f"{s['num_locations']}", "Locations"),
        (c4, "📐", f"{s['avg_area_sqft']:.0f}", "Avg sqft"),
        (c5, "🏆", f"₨ {s['median_price_lakhs']:.0f}L", "Median Price"),
    ]
    for col, icon, val, lbl in tiles:
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="m-icon">{icon}</div>
                <div class="m-val">{val}</div>
                <div class="m-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # ── Quick overview cards ───────────────────────────────────────────────
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("""
        <div class="glass-card">
            <div class="section-heading">🎀 What can Zameen AI do?</div>
            <ul style='margin:0; padding-left:1.2rem; line-height:2;'>
                <li>🍓 Clean & engineer your Zameen.com dataset</li>
                <li>☁️ Train 6 powerful ML regression models</li>
                <li>📊 Compare model performance with rich charts</li>
                <li>🔮 Predict house prices from your inputs</li>
                <li>💾 Auto-save the best model for later use</li>
                <li>📄 Download a prediction report</li>
            </ul>
        </div>""", unsafe_allow_html=True)
    with col_r:
        st.markdown("""
        <div class="glass-card">
            <div class="section-heading">✨ Quick Start Guide</div>
            <div style='line-height:2; font-size:0.92rem;'>
                <b style='color:#7D2B3B;'>① Data Insights</b> – Explore your dataset visually<br>
                <b style='color:#7D2B3B;'>② Train Models</b> – One click to train all 6 models<br>
                <b style='color:#7D2B3B;'>③ Model Results</b> – Compare MAE, RMSE, R² metrics<br>
                <b style='color:#7D2B3B;'>④ Predict Price</b> – Enter house details & get a price<br>
                <br>
                <span style='color:#B85C6B; font-size:0.82rem;'>
                ☁️ Data is auto-loaded from <code>dataset/zameen_expanded.csv</code>
                </span>
            </div>
        </div>""", unsafe_allow_html=True)

    # ── Price range insight ────────────────────────────────────────────────
    st.markdown(f"""
    <div class="glass-card" style='text-align:center;'>
        <div style='font-family:"Playfair Display",serif; font-size:1.1rem; color:#7D2B3B; font-weight:600;'>
            🌸 Price Range in Dataset
        </div>
        <div style='display:flex; justify-content:center; gap:3rem; margin-top:0.8rem;'>
            <div>
                <div style='font-size:0.75rem; color:#B85C6B; text-transform:uppercase; letter-spacing:.06em;'>Minimum</div>
                <div style='font-family:"Playfair Display",serif; font-size:1.4rem; color:#7D2B3B; font-weight:700;'>
                    ₨ {s['price_min']:.1f}L
                </div>
            </div>
            <div style='color:rgba(125,43,59,0.2); font-size:2rem;'>⟷</div>
            <div>
                <div style='font-size:0.75rem; color:#B85C6B; text-transform:uppercase; letter-spacing:.06em;'>Maximum</div>
                <div style='font-family:"Playfair Display",serif; font-size:1.4rem; color:#7D2B3B; font-weight:700;'>
                    ₨ {s['price_max']:.1f}L
                </div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA INSIGHTS PAGE
# ══════════════════════════════════════════════════════════════════════════════

def page_data_insights():
    st.markdown('<div class="section-heading">📊 Data Insights <span class="strawberry-badge">🍓 EDA</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Explore your Islamabad property dataset through beautiful visualisations.</div>',
                unsafe_allow_html=True)

    if st.session_state.df_clean is None:
        st.info("🌸 Please visit **Home** first to load the dataset.")
        return

    df = st.session_state.df_clean

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💰 Price Dist.", "📐 Price vs Area",
        "📍 By Location", "🔥 Correlations", "🛏 Rooms"
    ])

    with tab1:
        st.plotly_chart(plot_price_distribution(df), use_container_width=True)
    with tab2:
        st.plotly_chart(plot_price_vs_area(df), use_container_width=True)
    with tab3:
        st.plotly_chart(plot_location_prices(df), use_container_width=True)
    with tab4:
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
    with tab5:
        st.plotly_chart(plot_room_distributions(df), use_container_width=True)

    # ── Raw data preview ──────────────────────────────────────────────────
    with st.expander("🔍 Preview Cleaned Dataset", expanded=False):
        preview_cols = ["Price_Lakhs", "Area_sqft", "Bedrooms", "Bathrooms",
                        "Kitchens", "Year_Built", "Neighbourhood"]
        st.dataframe(
            df[preview_cols].head(50).style.format({
                "Price_Lakhs": "{:.1f}",
                "Area_sqft":   "{:.0f}",
                "Year_Built":  "{:.0f}",
            }),
            use_container_width=True, height=320
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN MODELS PAGE
# ══════════════════════════════════════════════════════════════════════════════

def page_train():
    st.markdown('<div class="section-heading">🤖 Train Models <span class="strawberry-badge">6 Algorithms</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Train Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost & CatBoost.</div>',
                unsafe_allow_html=True)

    if st.session_state.df_clean is None:
        st.info("🌸 Please visit **Home** first to load the dataset.")
        return

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        test_size = st.slider("Test Split %", min_value=10, max_value=35, value=20, step=5) / 100
    with col_b:
        random_state = st.number_input("Random Seed", value=42, step=1)

    if st.button("🌸 Train All Models", type="primary"):
        prog = st.progress(0, text="Preparing data…")
        time.sleep(0.3)

        X = st.session_state.X
        y = st.session_state.y
        feature_names = st.session_state.feature_names

        prog.progress(15, text="⚙️ Training Linear Regression…")
        results, best_name, best_model, X_train, X_test, y_train, y_test, fitted = \
            train_all_models(X, y, feature_names, test_size=test_size, random_state=int(random_state))
        prog.progress(90, text="📊 Computing importances…")

        importances = get_feature_importances(fitted, feature_names)
        prog.progress(100, text="✅ Done!")
        time.sleep(0.4)
        prog.empty()

        st.session_state.results       = results
        st.session_state.best_name     = best_name
        st.session_state.best_model    = best_model
        st.session_state.X_train       = X_train
        st.session_state.X_test        = X_test
        st.session_state.y_train       = y_train
        st.session_state.y_test        = y_test
        st.session_state.fitted_models = fitted
        st.session_state.importances   = importances
        st.session_state.trained       = True

        st.success(f"✨ Training complete! Best model: **{best_name}** "
                   f"(R² = {results[best_name]['R2']:.4f})")
        st.balloons()

    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.trained:
        st.markdown("### 🏆 Quick Leaderboard")
        results = st.session_state.results
        best_name = st.session_state.best_name
        rows = []
        for name, m in results.items():
            rows.append({
                "Model": name,
                "MAE (Lakhs)":  f"{m['MAE']:.2f}",
                "RMSE (Lakhs)": f"{m['RMSE']:.2f}",
                "R²":           f"{m['R2']:.4f}",
            })
        df_res = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
        st.dataframe(df_res, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL RESULTS PAGE
# ══════════════════════════════════════════════════════════════════════════════

def page_results():
    st.markdown('<div class="section-heading">📈 Model Results <span class="strawberry-badge">✦ Analytics</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Deep-dive into model performance metrics and feature importances.</div>',
                unsafe_allow_html=True)

    if not st.session_state.trained:
        st.info("🌸 Please train models first on the **Train Models** page.")
        return

    results       = st.session_state.results
    best_name     = st.session_state.best_name
    fitted_models = st.session_state.fitted_models
    importances   = st.session_state.importances
    feature_names = st.session_state.feature_names
    X_test        = st.session_state.X_test
    y_test        = st.session_state.y_test

    # ── Summary table ─────────────────────────────────────────────────────
    rows_html = ""
    for name, m in sorted(results.items(), key=lambda x: x[1]["R2"], reverse=True):
        cls = "best-row" if name == best_name else ""
        rows_html += f"""
        <tr class='{cls}'>
            <td>{name}</td>
            <td>{m['MAE']:.2f}</td>
            <td>{m['MSE']:.2f}</td>
            <td>{m['RMSE']:.2f}</td>
            <td>{m['R2']:.4f}</td>
        </tr>"""

    st.markdown(f"""
    <div class="glass-card">
        <div class="section-heading" style="font-size:1.1rem;">🏆 Model Leaderboard</div>
        <table class="model-table">
            <thead><tr>
                <th>Model</th><th>MAE (Lakhs)</th>
                <th>MSE</th><th>RMSE (Lakhs)</th><th>R² Score</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
        <div style='margin-top:0.8rem; font-size:0.8rem; color:#B85C6B;'>
            🏆 Best model highlighted · Saved to <code>saved_models/best_model.pkl</code>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 R² Comparison", "📉 Error Comparison",
        "🌟 Feature Importance", "🎯 Actual vs Predicted"
    ])

    with tab1:
        st.plotly_chart(plot_model_comparison_r2(results, best_name), use_container_width=True)
    with tab2:
        st.plotly_chart(plot_model_comparison_errors(results), use_container_width=True)
    with tab3:
        model_choice = st.selectbox(
            "Select model for feature importance",
            [n for n in ["Random Forest", "Gradient Boosting", "XGBoost", "CatBoost", "Decision Tree"]
             if n in importances],
            key="fi_model"
        )
        fig_fi = plot_feature_importance(importances, feature_names, model_choice)
        if fig_fi:
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance not available for this model.")
    with tab4:
        model_choice2 = st.selectbox(
            "Select model for Actual vs Predicted",
            list(fitted_models.keys()), key="avp_model"
        )
        st.plotly_chart(
            plot_actual_vs_predicted(fitted_models[model_choice2], X_test, y_test, model_choice2),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICT PAGE
# ══════════════════════════════════════════════════════════════════════════════

def page_predict():
    st.markdown('<div class="section-heading">🔮 Predict House Price <span class="strawberry-badge">🍓 AI Magic</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter property details below and let the AI estimate the price.</div>',
                unsafe_allow_html=True)

    if not st.session_state.trained:
        st.info("🌸 Please train models first on the **Train Models** page.")
        return

    best_model    = st.session_state.best_model
    best_name     = st.session_state.best_name
    loc_encoder   = st.session_state.loc_encoder
    feature_names = st.session_state.feature_names
    results       = st.session_state.results
    fitted_models = st.session_state.fitted_models

    locations = sorted(loc_encoder.keys())

    col_form, col_result = st.columns([1.1, 0.9])

    with col_form:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-heading" style="font-size:1.1rem;">🏡 Property Details</div>',
                    unsafe_allow_html=True)

        area_marla  = st.number_input("📐 Area (Marla)", min_value=1.0, max_value=100.0, value=10.0, step=0.5)
        bedrooms    = st.number_input("🛏 Bedrooms",     min_value=1,   max_value=12,    value=4,    step=1)
        bathrooms   = st.number_input("🚿 Bathrooms",    min_value=1,   max_value=12,    value=4,    step=1)
        kitchens    = st.number_input("🍳 Kitchens",     min_value=1,   max_value=5,     value=1,    step=1)
        servant_q   = st.number_input("🏠 Servant Quarters", min_value=0, max_value=4,   value=1,    step=1)
        year_built  = st.number_input("📅 Year Built",   min_value=1990, max_value=2026, value=2020, step=1)
        location    = st.selectbox("📍 Location / Neighbourhood", locations)
        chosen_name = st.selectbox(
            "🤖 Model",
            list(fitted_models.keys()),
            index=list(fitted_models.keys()).index(best_name),
            help=f"Best model by R² is {best_name}"
        )
        predict_btn = st.button("✨ Predict House Price", type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        if predict_btn:
            # ── Feature vector ──────────────────────────────────────────
            MARLA_TO_SQFT = 272.25
            area_sqft     = area_marla * MARLA_TO_SQFT
            loc_code      = loc_encoder.get(location, 0)
            bed_bath_ratio = bedrooms / (bathrooms + 1)
            room_total     = bedrooms + bathrooms

            X_input = np.array([[
                area_sqft, bedrooms, bathrooms, kitchens,
                servant_q, year_built,
                bed_bath_ratio, room_total, loc_code
            ]])

            pred_lakhs = float(fitted_models[chosen_name].predict(X_input)[0])
            pred_crore = pred_lakhs / 100
            r2_val     = results[chosen_name]["R2"]
            conf_pct   = min(int(r2_val * 100), 99)

            # ── Result card ─────────────────────────────────────────────
            st.markdown(f"""
            <div class="pred-card">
                <div class="pred-label">🌸 Estimated Price 🌸</div>
                <div class="pred-price">₨ {pred_lakhs:.1f}L</div>
                <div style='font-size:1rem; opacity:0.75; margin-top:4px;'>
                    ≈ {pred_crore:.2f} Crore PKR
                </div>
                <div style='margin-top:1rem; font-size:0.78rem; opacity:0.6; letter-spacing:.06em;'>
                    PREDICTED BY {chosen_name.upper()}
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class="glass-card" style='margin-top:0.8rem;'>
                <div style='font-size:0.82rem; font-weight:700; color:#7D2B3B; margin-bottom:6px;'>
                    🎯 Model Confidence
                </div>
                <div class="conf-wrap">
                    <div class="conf-fill" style='width:{conf_pct}%;'></div>
                </div>
                <div style='font-size:0.78rem; color:#B85C6B; margin-top:4px;'>
                    R² = {r2_val:.4f} &nbsp;·&nbsp; Confidence ≈ {conf_pct}%
                </div>
            </div>""", unsafe_allow_html=True)

            # ── Download report ──────────────────────────────────────────
            report_lines = [
                "╔══════════════════════════════════════════╗",
                "║     ZAMEEN AI – PREDICTION REPORT        ║",
                "╚══════════════════════════════════════════╝",
                "",
                "Property Details:",
                f"  Area          : {area_marla} Marla ({area_sqft:.0f} sqft)",
                f"  Bedrooms      : {bedrooms}",
                f"  Bathrooms     : {bathrooms}",
                f"  Kitchens      : {kitchens}",
                f"  Servant Qtrs  : {servant_q}",
                f"  Year Built    : {year_built}",
                f"  Location      : {location}",
                "",
                "Prediction:",
                f"  Estimated Price : PKR {pred_lakhs:.2f} Lakhs",
                f"                    PKR {pred_crore:.3f} Crore",
                "",
                f"  Model Used      : {chosen_name}",
                f"  Model R²        : {r2_val:.4f}",
                f"  Confidence      : ~{conf_pct}%",
                "",
                "══════════════════════════════════════════",
                "  Generated by Zameen AI 🍓",
            ]
            report_txt = "\n".join(report_lines)
            st.download_button(
                label="📄 Download Report",
                data=report_txt,
                file_name="zameen_ai_prediction.txt",
                mime="text/plain",
            )
        else:
            st.markdown("""
            <div class="glass-card" style='text-align:center; padding:2.5rem 1rem;'>
                <div style='font-size:3rem; margin-bottom:0.5rem;'>🔮</div>
                <div style='font-family:"Playfair Display",serif; color:#7D2B3B;
                             font-size:1.1rem; font-weight:600;'>
                    Your prediction will appear here
                </div>
                <div style='color:#B85C6B; font-size:0.85rem; margin-top:0.4rem;'>
                    Fill in the property details and click Predict ✨
                </div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    init_session()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(PARTICLES_HTML, unsafe_allow_html=True)

    render_sidebar()

    page = st.session_state.page
    if page == "🏠 Home":
        page_home()
    elif page == "📊 Data Insights":
        page_data_insights()
    elif page == "🤖 Train Models":
        page_train()
    elif page == "📈 Model Results":
        page_results()
    elif page == "🔮 Predict Price":
        page_predict()


if __name__ == "__main__":
    main()
