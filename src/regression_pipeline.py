"""
Regression & Statistical ML Pipeline for Patent Novelty Checker.
Implements all 9 workflow steps for Novelty Score (0-100) prediction:
  1. Dataset loading
  2. Dataset statistics
  3. Feature-target selection (7 specified features -> NoveltyScore)
  4. Correlation analysis (Pearson & Spearman matrices + heatmap)
  5. Linear Regression (OLS)
  6. Prediction (Test-set evaluation & live claim scoring)
  7. SSE / MSE / RMSE (+ MAE & R2)
  8. Ridge Regression (L2 regularization & alpha tuning)
  9. Compare models (Linear Regression vs Ridge Regression)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_loader import (
    load_patent_dataset,
    get_dataset_stats,
    REGRESSION_FEATURE_COLS,
    REGRESSION_TARGET_COL,
)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REGRESSION_BUNDLE_PATH = os.path.join(MODELS_DIR, "regression_models.joblib")

FEATURE_DISPLAY_NAMES = {
    "number_of_claims": "Number of Claims",
    "number_of_citations": "Number of Citations",
    "number_of_inventors": "Number of Inventors",
    "patent_age": "Patent Age (Years)",
    "number_of_technical_terms": "Number of Technical Terms",
    "number_of_similar_patents": "Number of Similar Patents",
    "similarity_score": "Similarity Score",
    "novelty_score": "Novelty Score (0-100)",
}


def get_regression_bundle_path(dataset_key: str = "real") -> str:
    safe_key = dataset_key if dataset_key in ("real", "global", "demo") else "demo"
    return os.path.join(MODELS_DIR, f"regression_models_{safe_key}.joblib")


def load_regression_dataset(dataset_key: str = "real") -> pd.DataFrame:
    """Step 1: Loads the selected dataset ('real' or 'demo') with all 7 features and NoveltyScore target."""
    return load_patent_dataset(dataset_key=dataset_key)


def compute_dataset_statistics(df: pd.DataFrame = None, dataset_key: str = "real") -> dict:
    """Step 2: Computes comprehensive descriptive statistics for features and target."""
    if df is None:
        df = load_regression_dataset(dataset_key=dataset_key)
    return get_dataset_stats(df, dataset_key=dataset_key)


def select_features_and_target(
    df: pd.DataFrame,
    selected_features: list[str] = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Step 3: Selects the specified input features (X) and NoveltyScore target (y)."""
    features = selected_features if selected_features else list(REGRESSION_FEATURE_COLS)
    X = df[features].copy()
    y = df[REGRESSION_TARGET_COL].copy()
    return X, y


def compute_correlation_analysis(
    df: pd.DataFrame,
    features: list[str] = None,
    target: str = REGRESSION_TARGET_COL,
    method: str = "pearson"
) -> tuple[pd.DataFrame, pd.Series]:
    """Step 4: Computes correlation matrix and feature correlations sorted against target."""
    cols = (features if features else list(REGRESSION_FEATURE_COLS)) + [target]
    corr_matrix = df[cols].corr(method=method).round(4)
    target_corr = corr_matrix[target].drop(index=target).sort_values()
    return corr_matrix, target_corr


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Step 7: Computes exact SSE, MSE, RMSE, MAE, and R2 metrics.
    SSE  = sum((y_true - y_pred)^2)
    MSE  = mean((y_true - y_pred)^2)
    RMSE = sqrt(MSE)
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    sse = float(np.sum(residuals ** 2))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "SSE": round(sse, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
    }


def run_regression_workflow(
    df: pd.DataFrame = None,
    selected_features: list[str] = None,
    test_size: float = 0.20,
    ridge_alpha: float = 10.0,
    random_state: int = 42,
    save_artifacts: bool = True,
    dataset_key: str = "real",
) -> dict:
    """
    Executes Steps 1 through 9 end-to-end:
      - Splits dataset into Train/Test (80/20 default)
      - Fits Linear Regression (OLS) and Ridge Regression (L2) + RidgeCV
      - Evaluates SSE, MSE, RMSE, MAE, R2 on Train & Test sets
      - Extracts raw and standardized coefficients & alpha sensitivity sweep
    """
    if df is None:
        df = load_regression_dataset(dataset_key=dataset_key)

    features = selected_features if selected_features else list(REGRESSION_FEATURE_COLS)
    X, y = select_features_and_target(df, features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Step 5: Linear Regression (standardized pipeline + raw OLS for interpretable equation)
    linear_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    linear_pipe.fit(X_train, y_train)

    raw_linear = LinearRegression().fit(X_train, y_train)

    # Step 8: Ridge Regression (user-selected alpha + cross-validated optimal alpha)
    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=float(ridge_alpha), random_state=random_state)),
    ])
    ridge_pipe.fit(X_train, y_train)

    alphas = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    ridge_cv_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", RidgeCV(alphas=alphas, cv=5)),
    ])
    ridge_cv_pipe.fit(X_train, y_train)
    best_alpha = float(ridge_cv_pipe.named_steps["regressor"].alpha_)

    # Step 6 & 7: Predictions and SSE/MSE/RMSE metrics
    models_map = {
        "Linear Regression": linear_pipe,
        f"Ridge Regression (alpha={ridge_alpha:g})": ridge_pipe,
        f"RidgeCV Optimal (alpha={best_alpha:g})": ridge_cv_pipe,
    }

    test_metrics = {}
    train_metrics = {}
    predictions_test = {}

    for model_name, model_obj in models_map.items():
        y_pred_train = np.clip(model_obj.predict(X_train), 0.0, 100.0)
        y_pred_test = np.clip(model_obj.predict(X_test), 0.0, 100.0)
        train_metrics[model_name] = compute_regression_metrics(y_train, y_pred_train)
        test_metrics[model_name] = compute_regression_metrics(y_test, y_pred_test)
        predictions_test[model_name] = y_pred_test

    # Step 9: Comparison DataFrame (including 5-fold CV RMSE & R2)
    comparison_rows = []
    for model_name, m in test_metrics.items():
        model_obj = models_map[model_name]
        cv_rmse = -float(np.mean(cross_val_score(model_obj, X, y, cv=5, scoring="neg_root_mean_squared_error")))
        cv_r2 = float(np.mean(cross_val_score(model_obj, X, y, cv=5, scoring="r2")))
        comparison_rows.append({
            "Model": model_name,
            "Train RMSE": train_metrics[model_name]["RMSE"],
            "Test SSE": m["SSE"],
            "Test MSE": m["MSE"],
            "Test RMSE": m["RMSE"],
            "Test MAE": m["MAE"],
            "Test R²": m["R2"],
            "5-Fold CV RMSE": round(cv_rmse, 4),
            "5-Fold CV R²": round(cv_r2, 4),
        })
    comparison_df = pd.DataFrame(comparison_rows)

    # Readable OLS mathematical equation string
    eq_terms = [f"{raw_linear.intercept_:.2f}"]
    for fname, coef_val in zip(features, raw_linear.coef_):
        sign = "+" if coef_val >= 0 else "-"
        eq_terms.append(f"{sign} {abs(coef_val):.3f}·{fname}")
    linear_equation_str = "NoveltyScore = " + " ".join(eq_terms)

    # Coefficients comparison (standardized coefficients for fair magnitude comparison)
    coef_df = pd.DataFrame({
        "Feature": features,
        "Display Name": [FEATURE_DISPLAY_NAMES.get(f, f) for f in features],
        "Linear Coef (Raw)": np.round(raw_linear.coef_, 4),
        "Linear Coef (Std)": np.round(linear_pipe.named_steps["regressor"].coef_, 4),
        "Ridge Coef (Std)": np.round(ridge_pipe.named_steps["regressor"].coef_, 4),
        "RidgeCV Coef (Std)": np.round(ridge_cv_pipe.named_steps["regressor"].coef_, 4),
    })

    # Alpha sweep curve for Ridge diagnostic visualization
    alpha_sweep_rows = []
    for a in alphas:
        r_tmp = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=a, random_state=random_state)),
        ])
        r_tmp.fit(X_train, y_train)
        p_tr = np.clip(r_tmp.predict(X_train), 0.0, 100.0)
        p_te = np.clip(r_tmp.predict(X_test), 0.0, 100.0)
        m_tr = compute_regression_metrics(y_train, p_tr)
        m_te = compute_regression_metrics(y_test, p_te)
        alpha_sweep_rows.append({
            "alpha": a,
            "Train RMSE": m_tr["RMSE"],
            "Test RMSE": m_te["RMSE"],
            "Test SSE": m_te["SSE"],
            "Test R2": m_te["R2"],
        })
    alpha_sweep_df = pd.DataFrame(alpha_sweep_rows)

    # Sample test predictions DataFrame
    lin_key = "Linear Regression"
    ridge_key = f"Ridge Regression (alpha={ridge_alpha:g})"
    predictions_df = X_test.copy()
    predictions_df["Actual NoveltyScore"] = y_test.values
    predictions_df["Linear Pred"] = np.round(predictions_test[lin_key], 2)
    predictions_df["Ridge Pred"] = np.round(predictions_test[ridge_key], 2)
    predictions_df["Linear Residual"] = np.round(y_test.values - predictions_test[lin_key], 2)
    predictions_df["Ridge Residual"] = np.round(y_test.values - predictions_test[ridge_key], 2)

    best_model_name = min(test_metrics, key=lambda k: test_metrics[k]["RMSE"])

    bundle = {
        "features": features,
        "target": REGRESSION_TARGET_COL,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "ridge_alpha": float(ridge_alpha),
        "best_alpha": best_alpha,
        "best_model_name": best_model_name,
        "linear_intercept_raw": round(float(raw_linear.intercept_), 4),
        "linear_intercept_std": round(float(linear_pipe.named_steps["regressor"].intercept_), 4),
        "ridge_intercept_std": round(float(ridge_pipe.named_steps["regressor"].intercept_), 4),
        "linear_equation": linear_equation_str,
        "linear_model": linear_pipe,
        "ridge_model": ridge_pipe,
        "ridge_cv_model": ridge_cv_pipe,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "comparison_df": comparison_df,
        "coef_df": coef_df,
        "alpha_sweep_df": alpha_sweep_df,
        "predictions_df": predictions_df,
        "y_test": y_test.values,
        "predictions_test": predictions_test,
    }

    # Save default full-feature models for live claim prediction
    if save_artifacts and set(features) == set(REGRESSION_FEATURE_COLS):
        os.makedirs(MODELS_DIR, exist_ok=True)
        bundle_path = get_regression_bundle_path(dataset_key)
        joblib.dump({
            "features": list(REGRESSION_FEATURE_COLS),
            "linear_model": linear_pipe,
            "ridge_model": ridge_cv_pipe,
            "best_alpha": best_alpha,
            "test_metrics": test_metrics,
            "comparison_df": comparison_df,
        }, bundle_path)

    return bundle


def get_saved_regression_models(dataset_key: str = "real") -> dict:
    """Loads saved full-feature Linear & Ridge regression models, training if missing."""
    bundle_path = get_regression_bundle_path(dataset_key)
    if not os.path.exists(bundle_path):
        run_regression_workflow(save_artifacts=True, dataset_key=dataset_key)
    return joblib.load(bundle_path)


def predict_novelty_score(claim_features: dict, dataset_key: str = "real") -> dict:
    """
    Predicts NoveltyScore (0-100) for a single claim's 7 extracted features
    using both Linear Regression and Ridge Regression.
    """
    bundle = get_saved_regression_models(dataset_key=dataset_key)
    features = bundle["features"]
    row_df = pd.DataFrame([[claim_features[f] for f in features]], columns=features)

    lin_score = float(np.clip(bundle["linear_model"].predict(row_df)[0], 0.0, 100.0))
    ridge_score = float(np.clip(bundle["ridge_model"].predict(row_df)[0], 0.0, 100.0))

    return {
        "linear_novelty_score": round(lin_score, 2),
        "ridge_novelty_score": round(ridge_score, 2),
        "best_alpha": bundle.get("best_alpha", 10.0),
    }


# -----------------------------------------------------------------------------
# VISUALIZATION HELPERS
# -----------------------------------------------------------------------------

def create_feature_distribution_chart(df: pd.DataFrame):
    """Creates a clean grid of histograms for all 7 features and NoveltyScore."""
    cols = REGRESSION_FEATURE_COLS + [REGRESSION_TARGET_COL]
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), dpi=115)
    axes_flat = axes.flatten()

    for idx, col in enumerate(cols):
        ax = axes_flat[idx]
        color = "#10B981" if col == REGRESSION_TARGET_COL else "#2563EB"
        sns.histplot(df[col], bins=18, kde=True, color=color, ax=ax, edgecolor="white", alpha=0.82)
        ax.set_title(FEATURE_DISPLAY_NAMES.get(col, col), fontsize=10, fontweight="bold", color="#0F172A")
        ax.set_xlabel("")
        ax.set_ylabel("Count" if idx % 4 == 0 else "", fontsize=9)
        ax.tick_params(labelsize=8)

    plt.suptitle(f"Feature & Target (NoveltyScore) Distributions ({len(df)} Patent Records)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


def create_correlation_heatmap(corr_matrix: pd.DataFrame):
    """Generates a Seaborn correlation heatmap."""
    renamed = corr_matrix.rename(index=FEATURE_DISPLAY_NAMES, columns=FEATURE_DISPLAY_NAMES)
    plt.style.use("seaborn-v0_8-white" if "seaborn-v0_8-white" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=120)
    sns.heatmap(
        renamed,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.6,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Patent Features vs Novelty Score", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    return fig


def create_target_correlation_bar(target_corr: pd.Series):
    """Generates a horizontal bar chart ranking correlations with NoveltyScore."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=120)
    labels = [FEATURE_DISPLAY_NAMES.get(idx, idx) for idx in target_corr.index]
    colors = ["#EF4444" if v < 0 else "#10B981" for v in target_corr.values]
    bars = ax.barh(labels, target_corr.values, color=colors, edgecolor="black", linewidth=0.6, height=0.6)
    ax.axvline(0, color="#64748B", linestyle="--", linewidth=1.0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_title("Feature Correlation with Target (NoveltyScore 0-100)", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Correlation Coefficient", fontsize=10, fontweight="600")
    for bar, val in zip(bars, target_corr.values):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=9, fontweight="bold")
    plt.tight_layout()
    return fig


def create_prediction_diagnostic_chart(y_test: np.ndarray, y_pred_linear: np.ndarray, y_pred_ridge: np.ndarray):
    """Generates Actual vs Predicted scatter plot and Residuals distribution."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=120)

    # Left: Actual vs Predicted
    ax1.scatter(y_test, y_pred_linear, alpha=0.65, color="#3B82F6", label="Linear Regression", edgecolor="white", s=45)
    ax1.scatter(y_test, y_pred_ridge, alpha=0.65, color="#10B981", marker="^", label="Ridge Regression", edgecolor="white", s=48)
    min_val = min(float(np.min(y_test)), float(np.min(y_pred_linear))) - 3
    max_val = max(float(np.max(y_test)), float(np.max(y_pred_linear))) + 3
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax1.set_title("Actual vs Predicted Novelty Score (Test Set)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Actual NoveltyScore", fontsize=10)
    ax1.set_ylabel("Predicted NoveltyScore", fontsize=10)
    ax1.legend(frameon=True, fontsize=9)

    # Right: Residual distribution
    res_lin = y_test - y_pred_linear
    res_rd = y_test - y_pred_ridge
    sns.kdeplot(res_lin, ax=ax2, color="#3B82F6", label="Linear Residuals", fill=True, alpha=0.2)
    sns.kdeplot(res_rd, ax=ax2, color="#10B981", label="Ridge Residuals", fill=True, alpha=0.2)
    ax2.axvline(0, color="#EF4444", linestyle="--", linewidth=1.2)
    ax2.set_title("Test Residual Error Distribution (y - y_hat)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Prediction Error (NoveltyScore Points)", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    return fig


def create_coefficients_comparison_chart(coef_df: pd.DataFrame):
    """Compares standardized coefficients between Linear Regression and Ridge Regression."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=120)

    df_melt = coef_df.melt(
        id_vars=["Display Name"],
        value_vars=["Linear Coef (Std)", "Ridge Coef (Std)"],
        var_name="Model",
        value_name="Standardized Coefficient",
    )
    sns.barplot(
        data=df_melt,
        x="Standardized Coefficient",
        y="Display Name",
        hue="Model",
        palette={"Linear Coef (Std)": "#3B82F6", "Ridge Coef (Std)": "#10B981"},
        ax=ax,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axvline(0, color="#64748B", linestyle="--", linewidth=1.0)
    ax.set_title("Standardized Coefficient Comparison: Linear vs Ridge (L2 Shrinkage)", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_ylabel("")
    ax.legend(title="", frameon=True)
    plt.tight_layout()
    return fig


def create_ridge_alpha_curve(alpha_sweep_df: pd.DataFrame):
    """Plots Train vs Test RMSE across Ridge alpha regularization values."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=120)

    ax.plot(alpha_sweep_df["alpha"], alpha_sweep_df["Train RMSE"], marker="o", color="#3B82F6", linewidth=2, label="Train RMSE")
    ax.plot(alpha_sweep_df["alpha"], alpha_sweep_df["Test RMSE"], marker="s", color="#10B981", linewidth=2, label="Test RMSE")
    ax.set_xscale("log")
    ax.set_title("Ridge Regression Regularization Sensitivity (Alpha vs RMSE)", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Regularization Parameter Alpha (log scale)", fontsize=10, fontweight="600")
    ax.set_ylabel("RMSE (Lower is Better)", fontsize=10, fontweight="600")
    ax.legend(frameon=True)
    plt.tight_layout()
    return fig


def create_regression_comparison_charts(comparison_df: pd.DataFrame):
    """Creates side-by-side comparison charts for Test SSE, Test RMSE, and Test R2."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=120)

    palette = ["#3B82F6", "#10B981", "#7C3AED"][:len(comparison_df)]
    metrics = [("Test SSE", "Test SSE (Lower = Better)"), ("Test RMSE", "Test RMSE (Lower = Better)"), ("Test R²", "Test R² (Higher = Better)")]

    for ax, (col, title) in zip(axes, metrics):
        bars = sns.barplot(
            data=comparison_df,
            x="Model",
            y=col,
            hue="Model",
            palette=palette,
            legend=False,
            ax=ax,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_xlabel("")
        ax.set_ylabel(col, fontsize=9.5)
        ax.tick_params(axis="x", rotation=15, labelsize=8.5)
        max_h = float(comparison_df[col].max())
        ax.set_ylim(0, max_h * 1.18 if max_h > 0 else 1.0)
        for bar in bars.patches:
            h = bar.get_height()
            fmt = f"{h:.1f}" if col == "Test SSE" else f"{h:.4f}"
            ax.annotate(fmt, (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    res = run_regression_workflow()
    print("=== Model Comparison (Test Set) ===")
    print(res["comparison_df"].to_string(index=False))

