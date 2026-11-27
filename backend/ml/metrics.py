"""
Evaluation Metrics for Predictive Maintenance and NASA C-MAPSS Benchmark
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import numpy as np
from typing import Dict, Any
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
)


def nasa_scoring_function(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes the official NASA C-MAPSS asymmetric scoring function.
    Penalizes late predictions (d >= 0, catastrophic equipment failure)
    much more heavily than early predictions (d < 0, premature maintenance).

    d_i = y_pred_i - y_true_i
    S = sum(exp(-d_i / 13) - 1) for d_i < 0
      + sum(exp(d_i / 10) - 1)  for d_i >= 0
    """
    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(score))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes comprehensive regression metrics for RUL forecasting."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nasa_score = float(nasa_scoring_function(y_true, y_pred))
    
    return {
        'rmse': round(rmse, 3),
        'mae': round(mae, 3),
        'r2': round(r2, 4),
        'nasa_score': round(nasa_score, 2)
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Computes comprehensive classification metrics for failure early warning."""
    y_pred_binary = (y_pred_prob >= threshold).astype(int)
    
    try:
        roc_auc = float(roc_auc_score(y_true, y_pred_prob))
    except Exception:
        roc_auc = 0.0

    acc = float(accuracy_score(y_true, y_pred_binary))
    prec = float(precision_score(y_true, y_pred_binary, zero_division=0))
    rec = float(recall_score(y_true, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_true, y_pred_binary, zero_division=0))
    
    return {
        'roc_auc': round(roc_auc, 4),
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4)
    }
