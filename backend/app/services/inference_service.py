"""
Real-Time Inference Service
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import joblib
import numpy as np
import torch
from typing import Dict, Any, List, Optional

from backend.app.core.config import settings
from backend.ml.data_loader import SENSOR_METADATA, ACTIVE_SENSORS
from backend.ml.feature_engineering import CMAPSSPreprocessor
from backend.ml.anomaly_detector import SensorAnomalyDetector
from backend.ml.explainability import PredictIQExplainer
from backend.ml.train_lstm import PredictiveMaintenanceLSTM


class InferenceService:
    """Production inference engine encapsulating all trained AI assets."""
    _instance = None

    def __init__(self, models_dir: str = settings.MODELS_DIR):
        self.models_dir = models_dir
        self._load_models()

    @classmethod
    def get_instance(cls) -> 'InferenceService':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_models(self):
        print(f"[InferenceService] Loading models from {self.models_dir}...")
        self.preprocessor = CMAPSSPreprocessor.load(os.path.join(self.models_dir, 'preprocessor.joblib'))
        self.xgb_reg = joblib.load(os.path.join(self.models_dir, 'xgboost_regressor.joblib'))
        self.xgb_clf = joblib.load(os.path.join(self.models_dir, 'xgboost_classifier.joblib'))
        self.anomaly_detector = SensorAnomalyDetector.load(os.path.join(self.models_dir, 'anomaly_detector.joblib'))
        
        # Load PyTorch LSTM
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        lstm_path = os.path.join(self.models_dir, 'lstm_model.pt')
        if os.path.exists(lstm_path):
            ckpt = torch.load(lstm_path, map_location=device)
            self.lstm = PredictiveMaintenanceLSTM(
                input_dim=ckpt['input_dim'],
                hidden_dim=ckpt.get('hidden_dim', 64),
                num_layers=ckpt.get('num_layers', 2)
            ).to(device)
            self.lstm.load_state_dict(ckpt['model_state_dict'])
            self.lstm.eval()
            self.device = device
        else:
            self.lstm = None

        # Load Explainer
        self.explainer = PredictIQExplainer(self.models_dir)
        # Benchmark RMSE for uncertainty estimation (~16.0 cycles)
        self.rul_rmse = 16.0
        print("[InferenceService] All models successfully loaded.")

    def predict_reading(
        self,
        reading: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Executes unified inference for a single engine cycle.
        reading dict expects: unit_nr, time_cycles, setting_1, setting_2, setting_3, sensors (dict).
        """
        unit_nr = reading.get('unit_nr', 1)
        time_cycle = reading.get('time_cycles', 1)

        # Flatten reading dict for feature engineering
        flat_reading = {
            'unit_nr': unit_nr,
            'time_cycles': time_cycle,
            'setting_1': reading.get('setting_1', 0.0),
            'setting_2': reading.get('setting_2', 0.0),
            'setting_3': reading.get('setting_3', 100.0)
        }
        sensors = reading.get('sensors', {})
        for k, v in sensors.items():
            flat_reading[k] = v

        flat_history = []
        if history:
            for h in history:
                f_h = {
                    'unit_nr': h.get('unit_nr', unit_nr),
                    'time_cycles': h.get('time_cycles', 1),
                    'setting_1': h.get('setting_1', 0.0),
                    'setting_2': h.get('setting_2', 0.0),
                    'setting_3': h.get('setting_3', 100.0)
                }
                for sk, sv in h.get('sensors', {}).items():
                    f_h[sk] = sv
                flat_history.append(f_h)

        # Scale features
        X_scaled_row = self.preprocessor.transform_single_reading(flat_reading, flat_history)

        # 1. RUL Prediction (XGBoost)
        xgb_rul = float(np.clip(self.xgb_reg.predict(X_scaled_row)[0], 0, 125))

        # 2. Failure Probability (XGBoost)
        fail_prob = float(self.xgb_clf.predict_proba(X_scaled_row)[0, 1])

        # 3. Anomaly Detection (Isolation Forest)
        anomaly_score = float(self.anomaly_detector.score(X_scaled_row)[0])
        is_anomaly = bool(anomaly_score >= self.anomaly_detector.threshold)

        # 4. Synthesized Health Score (0 - 100%)
        # Decreases as RUL drops, failure prob increases, or anomaly spikes
        rul_factor = (xgb_rul / 125.0) * 100.0
        risk_penalty = fail_prob * 40.0
        anomaly_penalty = max(0.0, (anomaly_score - 0.40) * 50.0) if anomaly_score > 0.40 else 0.0
        health_score = float(np.clip(rul_factor - risk_penalty - anomaly_penalty, 0.0, 100.0))

        # 5. Status Classification
        if health_score < 40.0 or fail_prob >= settings.FAILURE_PROB_THRESHOLD or xgb_rul <= settings.CRITICAL_RUL_THRESHOLD:
            status = "CRITICAL"
        elif health_score < 70.0 or fail_prob >= 0.25 or xgb_rul <= settings.CAUTION_RUL_THRESHOLD or is_anomaly:
            status = "CAUTION"
        else:
            status = "HEALTHY"

        # 6. Confidence Interval (95%)
        lower_bound = float(np.clip(xgb_rul - 1.96 * self.rul_rmse, 0, 125))
        upper_bound = float(np.clip(xgb_rul + 1.96 * self.rul_rmse, 0, 125))

        return {
            'unit_nr': unit_nr,
            'time_cycle': time_cycle,
            'predicted_rul': round(xgb_rul, 1),
            'failure_probability': round(fail_prob, 4),
            'health_score': round(health_score, 1),
            'anomaly_score': round(anomaly_score, 4),
            'is_anomaly': is_anomaly,
            'status': status,
            'confidence_interval': {
                'lower_bound': round(lower_bound, 1),
                'upper_bound': round(upper_bound, 1)
            },
            '_scaled_row': X_scaled_row # for SHAP explainability
        }

    def explain(self, scaled_row: np.ndarray, top_k: int = 8) -> Dict[str, Any]:
        """Generates SHAP feature attributions and maintenance advisory."""
        return self.explainer.explain_instance(scaled_row, top_k=top_k)
