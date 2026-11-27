"""
Unit Tests for Machine Learning & Deep Learning Models
"""
import os
import pytest
import numpy as np
import torch
import joblib

from backend.ml.metrics import nasa_scoring_function, compute_regression_metrics, compute_classification_metrics
from backend.ml.train_lstm import PredictiveMaintenanceLSTM
from backend.ml.anomaly_detector import SensorAnomalyDetector
from backend.ml.explainability import PredictIQExplainer


def test_nasa_scoring_function():
    # When predicted == true, score should be 0
    y_true = np.array([50.0, 30.0, 20.0])
    y_pred = np.array([50.0, 30.0, 20.0])
    score = nasa_scoring_function(y_true, y_pred)
    assert abs(score) < 1e-4

    # Late prediction (dangerous) should be penalized more than early prediction (conservative)
    y_late = np.array([60.0]) # d = +10 -> exp(10/10) - 1 = exp(1) - 1 = 1.718
    y_early = np.array([40.0]) # d = -10 -> exp(10/13) - 1 = exp(0.769) - 1 = 1.158
    assert nasa_scoring_function(np.array([50.0]), y_late) > nasa_scoring_function(np.array([50.0]), y_early)


def test_pytorch_lstm_forward_pass():
    batch_size = 4
    seq_len = 30
    input_dim = 239
    
    model = PredictiveMaintenanceLSTM(input_dim=input_dim, hidden_dim=32, num_layers=1)
    dummy_input = torch.randn(batch_size, seq_len, input_dim)
    
    rul_pred, fail_prob = model(dummy_input)
    assert rul_pred.shape == (batch_size,)
    assert fail_prob.shape == (batch_size,)
    # Probabilities should be strictly in [0, 1]
    assert (fail_prob >= 0.0).all() and (fail_prob <= 1.0).all()


def test_anomaly_detector_scoring():
    detector = SensorAnomalyDetector.load('backend/saved_models/anomaly_detector.joblib')
    dummy_input = np.random.randn(5, 239)
    scores = detector.score(dummy_input)
    
    assert scores.shape == (5,)
    assert (scores >= 0.0).all() and (scores <= 1.0).all()


def test_shap_explainer():
    explainer = PredictIQExplainer('backend/saved_models')
    dummy_input = np.random.randn(239)
    res = explainer.explain_instance(dummy_input, top_k=5)
    
    assert 'top_features' in res
    assert len(res['top_features']) == 5
    assert 'diagnostic_advisory' in res
    assert 'severity' in res['diagnostic_advisory']
    assert 'recommended_actions' in res['diagnostic_advisory']
