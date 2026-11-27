"""
Comprehensive Model Benchmark and Evaluation Script
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import torch

from backend.ml.data_loader import load_raw_data, compute_target_labels, compute_test_target_labels
from backend.ml.feature_engineering import CMAPSSPreprocessor
from backend.ml.metrics import compute_regression_metrics, compute_classification_metrics
from backend.ml.train_lstm import PredictiveMaintenanceLSTM
from backend.ml.anomaly_detector import SensorAnomalyDetector


def run_full_evaluation(models_dir: str = 'backend/saved_models') -> dict:
    print("=" * 70)
    print("PREDICTIQ BENCHMARK EVALUATION (NASA C-MAPSS FD001)")
    print("=" * 70)

    # 1. Load data
    df_train, df_test, df_rul = load_raw_data()
    df_train = compute_target_labels(df_train)
    df_test = compute_test_target_labels(df_test, df_rul)

    preprocessor = CMAPSSPreprocessor.load(os.path.join(models_dir, 'preprocessor.joblib'))
    X_test, y_test_dict, df_te_feat = preprocessor.transform(df_test)

    # Final cycle benchmark (100 test engines)
    test_last_indices = df_te_feat.groupby('unit_nr')['time_cycles'].idxmax().values
    X_test_last = X_test[test_last_indices]
    y_test_last_rul = df_te_feat.loc[test_last_indices, 'RUL_clipped'].values
    y_test_last_fail = df_te_feat.loc[test_last_indices, 'failure_label'].values

    # Full trajectory benchmark (all 13,096 test cycles)
    y_test_all_rul = df_te_feat['RUL_clipped'].values
    y_test_all_fail = df_te_feat['failure_label'].values

    # 2. Evaluate Baseline Models
    baseline_metrics = {}
    if os.path.exists(os.path.join(models_dir, 'baseline_metrics.json')):
        with open(os.path.join(models_dir, 'baseline_metrics.json'), 'r') as f:
            baseline_metrics = json.load(f)

    # 3. Evaluate XGBoost
    xgb_reg = joblib.load(os.path.join(models_dir, 'xgboost_regressor.joblib'))
    xgb_clf = joblib.load(os.path.join(models_dir, 'xgboost_classifier.joblib'))

    xgb_preds_last_rul = np.clip(xgb_reg.predict(X_test_last), 0, 125)
    xgb_preds_last_fail = xgb_clf.predict_proba(X_test_last)[:, 1]

    xgb_preds_all_rul = np.clip(xgb_reg.predict(X_test), 0, 125)
    xgb_preds_all_fail = xgb_clf.predict_proba(X_test)[:, 1]

    xgb_eval_last = {
        'regression': compute_regression_metrics(y_test_last_rul, xgb_preds_last_rul),
        'classification': compute_classification_metrics(y_test_last_fail, xgb_preds_last_fail)
    }
    xgb_eval_all = {
        'regression': compute_regression_metrics(y_test_all_rul, xgb_preds_all_rul),
        'classification': compute_classification_metrics(y_test_all_fail, xgb_preds_all_fail)
    }

    # 4. Evaluate PyTorch LSTM
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lstm_ckpt = torch.load(os.path.join(models_dir, 'lstm_model.pt'), map_location=device)
    lstm = PredictiveMaintenanceLSTM(
        input_dim=lstm_ckpt['input_dim'],
        hidden_dim=lstm_ckpt.get('hidden_dim', 64),
        num_layers=lstm_ckpt.get('num_layers', 2)
    ).to(device)
    lstm.load_state_dict(lstm_ckpt['model_state_dict'])
    lstm.eval()

    seq_test_last, _, _ = preprocessor.create_sequences(df_te_feat, X_test, is_test_last_cycle_only=True)
    with torch.no_grad():
        test_x_t = torch.tensor(seq_test_last, dtype=torch.float32).to(device)
        lstm_rul_last, lstm_fail_last = lstm(test_x_t)
        lstm_rul_last = np.clip(lstm_rul_last.cpu().numpy(), 0, 125)
        lstm_fail_last = lstm_fail_last.cpu().numpy()

    lstm_eval_last = {
        'regression': compute_regression_metrics(y_test_last_rul, lstm_rul_last),
        'classification': compute_classification_metrics(y_test_last_fail, lstm_fail_last)
    }

    # 5. Evaluate Anomaly Detector
    anomaly_detector = SensorAnomalyDetector.load(os.path.join(models_dir, 'anomaly_detector.joblib'))
    anomaly_scores = anomaly_detector.score(X_test)
    anomaly_alerts = int(np.sum(anomaly_scores >= anomaly_detector.threshold))

    # Compile Benchmark Matrix
    benchmark = {
        'dataset': 'NASA C-MAPSS FD001 (Turbofan Engine Degradation)',
        'test_units_count': 100,
        'total_test_cycles': len(df_test),
        'comparison': {
            'linear_baseline': {
                'name': 'Linear Baseline (Ridge + Logistic)',
                'rul_rmse': baseline_metrics.get('ridge_regressor', {}).get('test_last_cycle', {}).get('rmse', 0),
                'rul_mae': baseline_metrics.get('ridge_regressor', {}).get('test_last_cycle', {}).get('mae', 0),
                'nasa_score': baseline_metrics.get('ridge_regressor', {}).get('test_last_cycle', {}).get('nasa_score', 0),
                'failure_roc_auc': baseline_metrics.get('logistic_regression', {}).get('test_last_cycle', {}).get('roc_auc', 0),
                'failure_f1': baseline_metrics.get('logistic_regression', {}).get('test_last_cycle', {}).get('f1_score', 0)
            },
            'random_forest': {
                'name': 'Random Forest Ensemble',
                'rul_rmse': baseline_metrics.get('rf_regressor', {}).get('test_last_cycle', {}).get('rmse', 0),
                'rul_mae': baseline_metrics.get('rf_regressor', {}).get('test_last_cycle', {}).get('mae', 0),
                'nasa_score': baseline_metrics.get('rf_regressor', {}).get('test_last_cycle', {}).get('nasa_score', 0),
                'failure_roc_auc': baseline_metrics.get('rf_classifier', {}).get('test_last_cycle', {}).get('roc_auc', 0),
                'failure_f1': baseline_metrics.get('rf_classifier', {}).get('test_last_cycle', {}).get('f1_score', 0)
            },
            'xgboost': {
                'name': 'XGBoost Gradient Boosting',
                'rul_rmse': xgb_eval_last['regression']['rmse'],
                'rul_mae': xgb_eval_last['regression']['mae'],
                'nasa_score': xgb_eval_last['regression']['nasa_score'],
                'failure_roc_auc': xgb_eval_last['classification']['roc_auc'],
                'failure_f1': xgb_eval_last['classification']['f1_score'],
                'full_trajectory_rmse': xgb_eval_all['regression']['rmse']
            },
            'lstm': {
                'name': 'PyTorch Deep Time-Series LSTM',
                'rul_rmse': lstm_eval_last['regression']['rmse'],
                'rul_mae': lstm_eval_last['regression']['mae'],
                'nasa_score': lstm_eval_last['regression']['nasa_score'],
                'failure_roc_auc': lstm_eval_last['classification']['roc_auc'],
                'failure_f1': lstm_eval_last['classification']['f1_score']
            }
        },
        'anomaly_detection': {
            'model': 'Unsupervised Isolation Forest',
            'threshold': anomaly_detector.threshold,
            'total_test_anomalies_detected': anomaly_alerts
        }
    }

    summary_path = os.path.join(models_dir, 'benchmark_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(benchmark, f, indent=2)

    print("\nBENCHMARK RESULTS SUMMARY:")
    for model_key, stats in benchmark['comparison'].items():
        print(f"\n[{stats['name']}]")
        print(f"  RUL RMSE:    {stats['rul_rmse']} cycles")
        print(f"  RUL MAE:     {stats['rul_mae']} cycles")
        print(f"  NASA Score:  {stats['nasa_score']}")
        print(f"  ROC-AUC:     {stats['failure_roc_auc']}")
        print(f"  F1 Score:    {stats['failure_f1']}")

    print("\nBenchmark saved to", summary_path)
    return benchmark


if __name__ == '__main__':
    run_full_evaluation()
