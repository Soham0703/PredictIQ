"""
Baseline Models Training Script (Random Forest & Linear / Logistic Baselines)
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
import joblib
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from backend.ml.data_loader import load_raw_data, compute_target_labels, compute_test_target_labels
from backend.ml.feature_engineering import CMAPSSPreprocessor
from backend.ml.metrics import compute_regression_metrics, compute_classification_metrics


def train_baselines(output_dir: str = 'backend/saved_models'):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("STAGE: Loading data for Baseline Models")
    print("=" * 60)
    
    df_train, df_test, df_rul = load_raw_data()
    df_train = compute_target_labels(df_train)
    df_test = compute_test_target_labels(df_test, df_rul)

    # Unit-aware chronological splitting
    train_mask = df_train['unit_nr'] <= 80
    val_mask = df_train['unit_nr'] > 80

    preprocessor = CMAPSSPreprocessor(scaler_type='robust')
    X_train, y_train_dict, df_tr_feat = preprocessor.fit_transform(df_train[train_mask])
    X_val, y_val_dict, df_val_feat = preprocessor.transform(df_train[val_mask])
    X_test, y_test_dict, df_te_feat = preprocessor.transform(df_test)
    
    preprocessor.save(os.path.join(output_dir, 'preprocessor.joblib'))

    y_train_rul = y_train_dict['rul']
    y_val_rul = y_val_dict['rul']
    y_train_fail = y_train_dict['failure']
    y_val_fail = y_val_dict['failure']

    # For standard test evaluation: use the final recorded cycle of each test engine
    test_last_indices = df_te_feat.groupby('unit_nr')['time_cycles'].idxmax().values
    X_test_last = X_test[test_last_indices]
    y_test_last_rul = df_te_feat.loc[test_last_indices, 'RUL_clipped'].values
    y_test_last_fail = df_te_feat.loc[test_last_indices, 'failure_label'].values

    # 1. Linear Baseline (Ridge Regression)
    print("\n--- Training Ridge Regression (Linear Baseline) ---")
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train, y_train_rul)
    ridge_val_preds = np.clip(ridge.predict(X_val), 0, 125)
    ridge_test_preds = np.clip(ridge.predict(X_test_last), 0, 125)
    ridge_metrics = {
        'val': compute_regression_metrics(y_val_rul, ridge_val_preds),
        'test_last_cycle': compute_regression_metrics(y_test_last_rul, ridge_test_preds)
    }
    print("Ridge Val Metrics:", ridge_metrics['val'])
    print("Ridge Test Metrics (Final Cycle):", ridge_metrics['test_last_cycle'])

    # 2. Random Forest Regressor (Non-linear Baseline)
    print("\n--- Training Random Forest Regressor ---")
    rf_reg = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=5, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train, y_train_rul)
    rf_val_preds = np.clip(rf_reg.predict(X_val), 0, 125)
    rf_test_preds = np.clip(rf_reg.predict(X_test_last), 0, 125)
    rf_reg_metrics = {
        'val': compute_regression_metrics(y_val_rul, rf_val_preds),
        'test_last_cycle': compute_regression_metrics(y_test_last_rul, rf_test_preds)
    }
    print("RF Regressor Val Metrics:", rf_reg_metrics['val'])
    print("RF Regressor Test Metrics (Final Cycle):", rf_reg_metrics['test_last_cycle'])
    joblib.dump(rf_reg, os.path.join(output_dir, 'baseline_rf_regressor.joblib'))

    # 3. Logistic Regression Classifier Baseline
    print("\n--- Training Logistic Regression Classifier ---")
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train_fail)
    log_val_probs = log_reg.predict_proba(X_val)[:, 1]
    log_test_probs = log_reg.predict_proba(X_test_last)[:, 1]
    log_metrics = {
        'val': compute_classification_metrics(y_val_fail, log_val_probs),
        'test_last_cycle': compute_classification_metrics(y_test_last_fail, log_test_probs)
    }
    print("Logistic Regression Val Metrics:", log_metrics['val'])
    print("Logistic Regression Test Metrics (Final Cycle):", log_metrics['test_last_cycle'])

    # 4. Random Forest Classifier
    print("\n--- Training Random Forest Classifier ---")
    rf_clf = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42, n_jobs=-1)
    rf_clf.fit(X_train, y_train_fail)
    rf_clf_val_probs = rf_clf.predict_proba(X_val)[:, 1]
    rf_clf_test_probs = rf_clf.predict_proba(X_test_last)[:, 1]
    rf_clf_metrics = {
        'val': compute_classification_metrics(y_val_fail, rf_clf_val_probs),
        'test_last_cycle': compute_classification_metrics(y_test_last_fail, rf_clf_test_probs)
    }
    print("RF Classifier Val Metrics:", rf_clf_metrics['val'])
    print("RF Classifier Test Metrics (Final Cycle):", rf_clf_metrics['test_last_cycle'])
    joblib.dump(rf_clf, os.path.join(output_dir, 'baseline_rf_classifier.joblib'))

    results = {
        'ridge_regressor': ridge_metrics,
        'rf_regressor': rf_reg_metrics,
        'logistic_regression': log_metrics,
        'rf_classifier': rf_clf_metrics
    }
    with open(os.path.join(output_dir, 'baseline_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print("\nBaseline training complete! Saved to", output_dir)
    return results


if __name__ == '__main__':
    train_baselines()
