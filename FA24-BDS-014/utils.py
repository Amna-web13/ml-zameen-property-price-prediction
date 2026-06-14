"""
utils.py
--------
Chart / figure generation utilities used by app.py.
All functions return Plotly figures so they render natively in Streamlit.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Kawaii colour palette ──────────────────────────────────────────────────
MAROON   = "#7D2B3B"
DUSTY    = "#B85C6B"
PINK     = "#F2A7B7"
BABY_BLUE = "#A8D5E2"
SOFT_BLUE = "#C5E8F0"
CREAM    = "#FFF5F7"
LAVENDER = "#D4B8E0"
MINT     = "#B8E8D4"
GOLD     = "#F5C842"

MODEL_COLORS = [MAROON, DUSTY, BABY_BLUE, LAVENDER, MINT, GOLD]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Price Distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_price_distribution(df_clean):
    fig = px.histogram(
        df_clean, x="Price_Lakhs",
        nbins=50,
        color_discrete_sequence=[MAROON],
        title="",
        labels={"Price_Lakhs": "Price (PKR Lakhs)"},
    )
    fig.update_traces(marker_line_width=0.5, marker_line_color=CREAM, opacity=0.85)
    fig.update_layout(**_base_layout(), xaxis_title="Price (PKR Lakhs)", yaxis_title="Count")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Price vs Area scatter
# ─────────────────────────────────────────────────────────────────────────────

def plot_price_vs_area(df_clean):
    fig = px.scatter(
        df_clean, x="Area_sqft", y="Price_Lakhs",
        color="Neighbourhood",
        opacity=0.7,
        title="",
        labels={"Area_sqft": "Area (sq ft)", "Price_Lakhs": "Price (PKR Lakhs)"},
        hover_data=["Bedrooms", "Bathrooms"],
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig.update_traces(marker_size=6)
    fig.update_layout(**_base_layout())
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Top Locations by median price
# ─────────────────────────────────────────────────────────────────────────────

def plot_location_prices(df_clean, top_n=12):
    med = (
        df_clean.groupby("Neighbourhood")["Price_Lakhs"]
        .median()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    fig = px.bar(
        med, x="Price_Lakhs", y="Neighbourhood",
        orientation="h",
        color="Price_Lakhs",
        color_continuous_scale=["#F2A7B7", MAROON],
        title="",
        labels={"Price_Lakhs": "Median Price (PKR Lakhs)", "Neighbourhood": ""},
    )
    fig.update_layout(**_base_layout(), coloraxis_showscale=False)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df_clean):
    num_cols = ["Price_Lakhs", "Area_sqft", "Bedrooms",
                "Bathrooms", "Kitchens", "Servant_Quarters", "Year_Built"]
    corr = df_clean[num_cols].corr().round(2)

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[[0, BABY_BLUE], [0.5, CREAM], [1, MAROON]],
        text=corr.values,
        texttemplate="%{text}",
        textfont={"size": 11},
        hoverongaps=False,
    ))
    fig.update_layout(**_base_layout(), height=420)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Model comparison – R² bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison_r2(results, best_name):
    names  = list(results.keys())
    r2s    = [results[n]["R2"] for n in names]
    colors = [MAROON if n == best_name else BABY_BLUE for n in names]

    fig = go.Figure(go.Bar(
        x=r2s, y=names, orientation="h",
        marker_color=colors,
        text=[f"{v:.4f}" for v in r2s],
        textposition="inside",
        insidetextfont=dict(color="white", size=12),
    ))
    fig.update_layout(
        **_base_layout(),
        xaxis_title="R² Score",
        xaxis_range=[0, 1.05],
        height=360,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Model comparison – MAE / RMSE grouped bar
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison_errors(results):
    names = list(results.keys())
    maes  = [results[n]["MAE"]  for n in names]
    rmses = [results[n]["RMSE"] for n in names]

    fig = go.Figure([
        go.Bar(name="MAE",  x=names, y=maes,  marker_color=PINK),
        go.Bar(name="RMSE", x=names, y=rmses, marker_color=MAROON),
    ])
    fig.update_layout(**_base_layout(), barmode="group",
                      yaxis_title="Error (PKR Lakhs)", height=380)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(importances, feature_names, model_name):
    imp = importances.get(model_name)
    if imp is None:
        return None
    pairs = sorted(zip(feature_names, imp), key=lambda x: x[1])
    feats = [p[0] for p in pairs]
    vals  = [p[1] for p in pairs]

    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h",
        marker=dict(
            color=vals,
            colorscale=[[0, BABY_BLUE], [1, MAROON]],
        ),
    ))
    fig.update_layout(**_base_layout(), xaxis_title="Importance", height=380)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8. Actual vs Predicted scatter
# ─────────────────────────────────────────────────────────────────────────────

def plot_actual_vs_predicted(model, X_test, y_test, model_name):
    preds = model.predict(X_test)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_test, y=preds,
        mode="markers",
        marker=dict(color=MAROON, opacity=0.55, size=6),
        name="Predictions",
    ))
    mn = min(y_test.min(), preds.min())
    mx = max(y_test.max(), preds.max())
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines",
        line=dict(color=BABY_BLUE, width=2, dash="dash"),
        name="Perfect Fit",
    ))
    fig.update_layout(
        **_base_layout(),
        xaxis_title="Actual Price (Lakhs)",
        yaxis_title="Predicted Price (Lakhs)",
        height=400,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. Bedroom / Bathroom distributions
# ─────────────────────────────────────────────────────────────────────────────

def plot_room_distributions(df_clean):
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Bedrooms Distribution", "Bathrooms Distribution"))
    bed_counts = df_clean["Bedrooms"].value_counts().sort_index()
    bath_counts = df_clean["Bathrooms"].value_counts().sort_index()

    fig.add_trace(go.Bar(x=bed_counts.index.astype(str), y=bed_counts.values,
                         marker_color=MAROON, name="Bedrooms"), row=1, col=1)
    fig.add_trace(go.Bar(x=bath_counts.index.astype(str), y=bath_counts.values,
                         marker_color=BABY_BLUE, name="Bathrooms"), row=1, col=2)
    fig.update_layout(**_base_layout(), height=340, showlegend=False)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Shared layout helper
# ─────────────────────────────────────────────────────────────────────────────

def _base_layout():
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font=dict(family="Georgia, serif", color="#4A2030", size=12),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            bgcolor="rgba(255,255,255,0.2)",
            bordercolor="rgba(255,255,255,0.3)",
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="rgba(200,180,190,0.2)", zeroline=False),
        yaxis=dict(gridcolor="rgba(200,180,190,0.2)", zeroline=False),
    )
