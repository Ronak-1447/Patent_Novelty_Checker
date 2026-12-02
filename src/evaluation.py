"""
ML Model Evaluation and Comparison Module for Patent Novelty Checker.
Provides comparative metric tables and publication-ready charts comparing
Logistic Regression, Random Forest, and XGBoost.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model_training import METRICS_PATH, train_and_evaluate_all_models

def get_evaluation_metrics():
    """Loads saved model metrics or trains models if not yet saved."""
    if not os.path.exists(METRICS_PATH):
        metrics, best_name = train_and_evaluate_all_models()
    
    data = joblib.load(METRICS_PATH)
    return data

def get_comparison_dataframe():
    """Returns a pandas DataFrame comparing all models across standard metrics."""
    data = get_evaluation_metrics()
    metrics = data["metrics"]
    
    df_comp = pd.DataFrame(metrics).T
    df_comp.index.name = "Model"
    df_comp = df_comp.reset_index()
    return df_comp

def create_metrics_comparison_chart(metric_to_plot="F1 Score"):
    """
    Generates a polished Seaborn bar chart comparing models on a specific metric or all metrics.
    Returns the matplotlib Figure.
    """
    df_comp = get_comparison_dataframe()
    
    # Modern styling
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    
    palette = ["#1E3A8A", "#7C3AED", "#10B981"]
    
    bars = sns.barplot(
        data=df_comp,
        x="Model",
        y=metric_to_plot,
        hue="Model",
        palette=palette[:len(df_comp)],
        legend=False,
        ax=ax,
        edgecolor="black",
        linewidth=0.8,
        alpha=0.9
    )
    
    ax.set_ylim(0.0, 1.08)
    ax.set_title(f"Model Comparison: {metric_to_plot} (Held-out Test Set, 20%)", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Machine Learning Algorithm", fontsize=11, fontweight="600", labelpad=8, color="#334155")
    ax.set_ylabel(metric_to_plot, fontsize=11, fontweight="600", labelpad=8, color="#334155")
    
    # Value annotations on top of each bar
    for bar in bars.patches:
        height = bar.get_height()
        ax.annotate(
            f"{height:.4f}",
            (bar.get_x() + bar.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="#1E293B"
        )
        
    plt.tight_layout()
    return fig

def create_multi_metric_radar_or_grouped_chart():
    """Generates a grouped bar chart comparing all 5 metrics across the 3 models."""
    df_comp = get_comparison_dataframe()
    df_melted = pd.melt(df_comp, id_vars=["Model"], var_name="Metric", value_name="Score")
    
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
    
    palette = {"Logistic Regression": "#3B82F6", "Random Forest": "#8B5CF6", "XGBoost": "#10B981"}
    
    sns.barplot(
        data=df_melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=palette,
        ax=ax,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.92
    )
    
    ax.set_ylim(0.0, 1.15)
    ax.set_title("Comprehensive Multi-Metric Model Benchmark", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Evaluation Metric", fontsize=11, fontweight="600", labelpad=8, color="#334155")
    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="600", labelpad=8, color="#334155")
    ax.legend(title="Algorithm", loc="upper right", frameon=True)
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    df_comp = get_comparison_dataframe()
    print("Comparison DataFrame:")
    print(df_comp.to_string(index=False))
