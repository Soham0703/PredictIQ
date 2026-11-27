"""
Industrial Sensor Anomaly Detection Module
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
import joblib
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.ensemble import IsolationForest

from backend.ml.data_loader import load_raw_data, compute_target_labels, compute_test_target_labels
from backend.ml.feature_engineering import CMAPSSPreprocessor


class SensorAnomalyDetector:
    """
    Unsupervised Isolation Forest Anomaly Detector calibrated on nominal healthy engine telemetry.
    Detects sensor drift, outlier excursions, and early degradation onset.
    """
    def __init__(self, contamination: float = 0.03, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=120,
            contamination=contamination,
            max_samples='auto',
            random_state=random_state,
            n_jobs=-1
        )
        self.threshold = 0.60
        self.min_score = -0.5
        self.max_score = 0.2

    def fit(self, X_healthy: np.ndarray):
        """Fit detector on nominal early-life sensor cycles."""
        self.model.fit(X_healthy)
        raw_scores = self.model.decision_function(X_healthy)
        self.min_score = float(np.min(raw_scores))
        self.max_score = float(np.max(raw_scores))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Computes normalized anomaly score in range [0.0, 1.0],
        where 0.0 = completely nominal and 1.0 = severe anomaly.
        """
        raw_scores = self.model.decision_function(X) # higher = normal, lower = anomaly
        # Invert and normalize so higher = more anomalous
        normalized = (self.max_score - raw_scores) / (self.max_score - self.min_score + 1e-6)
        return np.clip(normalized, 0.0, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary anomaly prediction: 1 for anomaly, 0 for normal."""
        scores = self.score(X)
        return (scores >= self.threshold).astype(int)

    def save(self, filepath: str = 'backend/saved_models/anomaly_detector.joblib'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str = 'backend/saved_models/anomaly_detector.joblib') -> 'SensorAnomalyDetector':
        return joblib.load(filepath)


def train_anomaly_detector(output_dir: str = 'backend/saved_models'):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("STAGE: Training Sensor Anomaly Detector on Nominal Telemetry")
    print("=" * 60)

    df_train, df_test, df_rul = load_raw_data()
    df_train = compute_target_labels(df_train)
    df_test = compute_test_target_labels(df_test, df_rul)

    # Train preprocessor if not already saved
    prep_path = os.path.join(output_dir, 'preprocessor.joblib')
    if os.path.exists(prep_path):
        preprocessor = CMAPSSPreprocessor.load(prep_path)
        X_train, y_train_dict, df_tr_feat = preprocessor.transform(df_train[df_train['unit_nr'] <= 80])
    else:
        preprocessor = CMAPSSPreprocessor(scaler_type='robust')
        X_train, y_train_dict, df_tr_feat = preprocessor.fit_transform(df_train[df_train['unit_nr'] <= 80])
        preprocessor.save(prep_path)

    # Extract healthy baseline: cycles <= 25 where machines have zero wear
    healthy_mask = df_tr_feat['time_cycles'] <= 25
    X_healthy = X_train[healthy_mask]
    print(f"Calibrating on {len(X_healthy)} nominal operating cycles...")

    detector = SensorAnomalyDetector()
    detector.fit(X_healthy)
    detector.save(os.path.join(output_dir, 'anomaly_detector.joblib'))

    # Evaluate on healthy vs near-failure cycles
    X_val, y_val_dict, df_val_feat = preprocessor.transform(df_train[df_train['unit_nr'] > 80])
    
    val_healthy_mask = df_val_feat['time_cycles'] <= 25
    val_failing_mask = df_val_feat['RUL'] <= 20

    healthy_scores = detector.score(X_val[val_healthy_mask])
    failing_scores = detector.score(X_val[val_failing_mask])

    metrics = {
        'nominal_cycles_mean_anomaly_score': round(float(np.mean(healthy_scores)), 4),
        'failing_cycles_mean_anomaly_score': round(float(np.mean(failing_scores)), 4),
        'anomaly_detection_rate_at_failure': round(float(np.mean(failing_scores >= detector.threshold)), 4),
        'false_alarm_rate_on_nominal': round(float(np.mean(healthy_scores >= detector.threshold)), 4)
    }
    print("Anomaly Detection Evaluation Metrics:", metrics)

    with open(os.path.join(output_dir, 'anomaly_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == '__main__':
    train_anomaly_detector()
