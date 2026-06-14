"""
model_training.py
-----------------
Trains 6 regression models, evaluates them, picks the best,
and persists the winner via joblib.
"""

import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────

def get_model_zoo():
    """Return a dict of model_name → untrained model instance."""
    zoo = {
        "Linear Regression":        LinearRegression(),
        "Decision Tree":            DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest":            RandomForestRegressor(n_estimators=200, max_depth=12,
                                                          random_state=42, n_jobs=-1),
        "Gradient Boosting":        GradientBoostingRegressor(n_estimators=200,
                                                               learning_rate=0.08,
                                                               max_depth=5, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        zoo["XGBoost"] = XGBRegressor(n_estimators=200, learning_rate=0.08,
                                       max_depth=6, random_state=42,
                                       verbosity=0, eval_metric="rmse")
    if CATBOOST_AVAILABLE:
        zoo["CatBoost"] = CatBoostRegressor(iterations=200, learning_rate=0.08,
                                             depth=6, random_state=42,
                                             verbose=False)
    return zoo


# ─────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test):
    """Compute MAE, MSE, RMSE, R² for a fitted model."""
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    mse   = mean_squared_error(y_test, preds)
    rmse  = np.sqrt(mse)
    r2    = r2_score(y_test, preds)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


# ─────────────────────────────────────────────
# Main training pipeline
# ─────────────────────────────────────────────

def train_all_models(X, y, feature_names, test_size=0.2, random_state=42):
    """
    Split data, train every model, evaluate, pick the best,
    save it to disk, and return all results.

    Returns
    -------
    results        : dict  {model_name: metrics_dict}
    best_name      : str
    best_model     : fitted sklearn-compatible model
    X_train, X_test, y_train, y_test
    fitted_models  : dict {model_name: fitted_model}
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    zoo = get_model_zoo()
    results        = {}
    fitted_models  = {}

    for name, model in zoo.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name]       = metrics
        fitted_models[name] = model

    # Pick best by R²
    best_name  = max(results, key=lambda n: results[n]["R2"])
    best_model = fitted_models[best_name]

    # Persist best model + metadata
    joblib.dump({
        "model":         best_model,
        "model_name":    best_name,
        "feature_names": feature_names,
    }, os.path.join(MODELS_DIR, "best_model.pkl"))

    return results, best_name, best_model, X_train, X_test, y_train, y_test, fitted_models


# ─────────────────────────────────────────────
# Feature importance helper
# ─────────────────────────────────────────────

def get_feature_importances(fitted_models, feature_names):
    """
    Extract feature importances from tree-based models.
    Returns dict {model_name: [importance_per_feature]}.
    """
    importances = {}
    tree_based = ["Random Forest", "Decision Tree",
                  "Gradient Boosting", "XGBoost", "CatBoost"]
    for name in tree_based:
        if name not in fitted_models:
            continue
        m = fitted_models[name]
        if hasattr(m, "feature_importances_"):
            importances[name] = m.feature_importances_.tolist()
    return importances


# ─────────────────────────────────────────────
# Load saved model for inference
# ─────────────────────────────────────────────

def load_best_model():
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    if not os.path.exists(path):
        return None, None, None
    bundle = joblib.load(path)
    return bundle["model"], bundle["model_name"], bundle["feature_names"]
