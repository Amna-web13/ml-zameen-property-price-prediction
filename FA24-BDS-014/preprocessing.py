"""
preprocessing.py
----------------
Handles all data loading, cleaning, feature engineering,
and train/test splitting for the Zameen house price dataset.
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Price parsing helpers
# ─────────────────────────────────────────────

def parse_price(price_str):
    """
    Convert messy price strings like 'PKR6.35 Crore' or 'PKR78 Lakh'
    into a uniform float value in PKR Lakhs.
    """
    if pd.isna(price_str):
        return np.nan
    price_str = str(price_str).strip().upper()
    # Remove currency prefix
    price_str = price_str.replace("PKR", "").strip()
    try:
        if "CRORE" in price_str:
            num = float(price_str.replace("CRORE", "").strip())
            return num * 100          # 1 Crore = 100 Lakhs
        elif "LAKH" in price_str:
            num = float(price_str.replace("LAKH", "").strip())
            return num
        else:
            return float(price_str)
    except (ValueError, TypeError):
        return np.nan


# ─────────────────────────────────────────────
# Area parsing helpers
# ─────────────────────────────────────────────

MARLA_TO_SQFT   = 272.25   # 1 Marla  ≈ 272.25 sqft
KANAL_TO_SQFT   = 4356.0   # 1 Kanal  = 20 Marla ≈ 4356 sqft

def parse_area(area_str):
    """
    Convert area strings like '10 Marla', '1 Kanal', '2.5 Kanal'
    into square feet (float).
    """
    if pd.isna(area_str):
        return np.nan
    area_str = str(area_str).strip().upper()
    try:
        if "KANAL" in area_str:
            num = float(area_str.replace("KANAL", "").strip())
            return num * KANAL_TO_SQFT
        elif "MARLA" in area_str:
            num = float(area_str.replace("MARLA", "").strip())
            return num * MARLA_TO_SQFT
        else:
            return float(area_str)
    except (ValueError, TypeError):
        return np.nan


# ─────────────────────────────────────────────
# Numeric field cleaner
# ─────────────────────────────────────────────

def clean_numeric(val, fallback=np.nan):
    """
    Coerce a value to float; return fallback if it can't be parsed
    or if it equals '-'.
    """
    if pd.isna(val):
        return fallback
    s = str(val).strip()
    if s in ("-", "", "N/A", "n/a"):
        return fallback
    try:
        return float(s)
    except ValueError:
        return fallback


# ─────────────────────────────────────────────
# Year Built cleaner
# ─────────────────────────────────────────────

def clean_year(val):
    """
    Extract a sensible 4-digit year; return NaN otherwise.
    """
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    # Only accept 4-digit years in a plausible range
    match = re.search(r"(19|20)\d{2}", s)
    if match:
        return float(match.group())
    return np.nan


# ─────────────────────────────────────────────
# Simplify location to neighbourhood only
# ─────────────────────────────────────────────

def simplify_location(loc_str):
    """
    'DHA Defence, Islamabad, Islamabad Capital'  →  'DHA Defence'
    """
    if pd.isna(loc_str):
        return "Unknown"
    return str(loc_str).split(",")[0].strip()


# ─────────────────────────────────────────────
# Main preprocessing pipeline
# ─────────────────────────────────────────────

def load_and_preprocess(csv_path: str):
    """
    Full preprocessing pipeline.

    Returns
    -------
    df_clean   : cleaned dataframe (for EDA / analytics)
    X          : feature matrix (numpy array)
    y          : target vector  (numpy array, price in PKR Lakhs)
    feature_names : list of column names used as features
    location_encoder : dict mapping neighbourhood → integer code
    """

    # ── Load ──────────────────────────────────
    df = pd.read_csv(csv_path)

    # ── Drop irrelevant columns ───────────────
    drop_cols = [c for c in ["URL", "Purpose", "Added", "Type"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # ── Parse target: Price → PKR Lakhs ───────
    df["Price_Lakhs"] = df["Price"].apply(parse_price)
    df = df.drop(columns=["Price"])

    # ── Parse Area → sq ft ────────────────────
    df["Area_sqft"] = df["Area"].apply(parse_area)
    df = df.drop(columns=["Area"])

    # ── Clean numeric features ────────────────
    df["Bedrooms"]   = df["Bedroom(s)"].apply(clean_numeric)
    df["Bathrooms"]  = df["Bath(s)"].apply(clean_numeric)
    df["Kitchens"]   = df["Kitchens"].apply(clean_numeric)
    df["Servant_Quarters"] = df["Servant Quarters"].apply(clean_numeric)
    df["Year_Built"] = df["Year Built"].apply(clean_year)
    df = df.drop(columns=["Bedroom(s)", "Bath(s)", "Servant Quarters", "Year Built"])

    # ── Simplify & encode Location ────────────
    df["Neighbourhood"] = df["Location"].apply(simplify_location)
    df = df.drop(columns=["Location"])

    # ── Drop rows with missing target or area ─
    df = df.dropna(subset=["Price_Lakhs", "Area_sqft"])

    # ── Remove duplicates ─────────────────────
    df = df.drop_duplicates()

    # ── Remove obvious outliers (top/bottom 1%) ──
    lo = df["Price_Lakhs"].quantile(0.01)
    hi = df["Price_Lakhs"].quantile(0.99)
    df = df[(df["Price_Lakhs"] >= lo) & (df["Price_Lakhs"] <= hi)]

    # ── Feature engineering ───────────────────
    df["Price_per_sqft"] = df["Price_Lakhs"] / df["Area_sqft"]  # (for EDA only)
    df["Bed_Bath_Ratio"]  = df["Bedrooms"] / (df["Bathrooms"] + 1)  # avoid div/0
    df["Room_Total"]      = df["Bedrooms"].fillna(0) + df["Bathrooms"].fillna(0)

    # ── Encode Neighbourhood ──────────────────
    loc_counts = df["Neighbourhood"].value_counts()
    # Collapse rare locations (<5 listings) into "Other"
    rare = loc_counts[loc_counts < 5].index
    df["Neighbourhood"] = df["Neighbourhood"].replace(rare, "Other")
    location_encoder = {loc: i for i, loc in enumerate(df["Neighbourhood"].unique())}
    df["Location_Code"] = df["Neighbourhood"].map(location_encoder)

    # ── Fill remaining NaNs with median ───────
    numeric_cols = ["Bedrooms", "Bathrooms", "Kitchens",
                    "Servant_Quarters", "Year_Built",
                    "Bed_Bath_Ratio", "Room_Total"]
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # ── Select final feature set ──────────────
    feature_names = [
        "Area_sqft", "Bedrooms", "Bathrooms", "Kitchens",
        "Servant_Quarters", "Year_Built",
        "Bed_Bath_Ratio", "Room_Total", "Location_Code"
    ]

    df_clean = df.copy()

    X = df[feature_names].values
    y = df["Price_Lakhs"].values

    return df_clean, X, y, feature_names, location_encoder


def get_dataset_summary(df_clean):
    """Return a dict of quick stats for the dashboard."""
    return {
        "total_properties": len(df_clean),
        "avg_price_lakhs":  round(df_clean["Price_Lakhs"].mean(), 2),
        "median_price_lakhs": round(df_clean["Price_Lakhs"].median(), 2),
        "avg_area_sqft":    round(df_clean["Area_sqft"].mean(), 2),
        "num_locations":    df_clean["Neighbourhood"].nunique(),
        "price_min":        round(df_clean["Price_Lakhs"].min(), 2),
        "price_max":        round(df_clean["Price_Lakhs"].max(), 2),
    }
