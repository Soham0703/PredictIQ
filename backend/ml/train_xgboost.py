"""
XGBoost Training Script for RUL Regression & Failure Probability Classification
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
import joblib
import numpy as np
import xgboost as xgb

from backend.ml.data_loader import load_raw_data, compute_target_labels, compute_test_target_labels
from backend.ml.feature_engineering import CMAPSSPreprocessor
from backend.ml.metrics import compute_regression_metrics, compute_classification_metrics


def train_xgboost(output_dir: str = 'backend/saved_models'):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("STAGE: Loading data for XGBoost Models")
    print("=" * 60)

    df_train, df_test, df_rul = load_raw_data()
    df_train = compute_target_labels(df_train)
    df_test = compute_test_target_labels(df_test, df_rul)

    train_mask = df_train['unit_nr'] <= 80
    val_mask = df_train['unit_nr'] > 80

    preprocessor = CMAPSSPreprocessor(scaler_type='robust')
    X_train, y_train_dict, df_tr_feat = preprocessor.fit_transform(df_train[train_mask])
    X_val, y_val_dict, df_val_feat = preprocessor.transform(df_train[val_mask])
    X_test, y_test_dict, df_te_feat = preprocessor.transform(df_test)

    # Make sure preprocessor is saved
    preprocessor.save(os.path.join(output_dir, 'preprocessor.joblib'))

    y_train_rul = y_train_dict['rul']
    y_val_rul = y_val_dict['rul']
    y_train_fail = y_train_dict['failure']
    y_val_fail = y_val_dict['failure']

    # Final recorded cycle for test fleet
    test_last_indices = df_te_feat.groupby('unit_nr')['time_cycles'].idxmax().values
    X_test_last = X_test[test_last_indices]
    y_test_last_rul = df_te_feat.loc[test_last_indices, 'RUL_clipped'].values
    y_test_last_fail = df_te_feat.loc[test_last_indices, 'failure_label'].values

    # 1. XGBoost Regressor (Remaining Useful Life)
    print("\n--- Training XGBoost Regressor (RUL Prediction) ---")
    xgb_reg = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    )
    xgb_reg.fit(
        X_train, y_train_rul,
        eval_set=[(X_val, y_val_rul)],
        verbose=False
    )
    xgb_val_rul_preds = np.clip(xgb_reg.predict(X_val), 0, 125)
    xgb_test_rul_preds = np.clip(xgb_reg.predict(X_test_last), 0, 125)
    
    xgb_reg_metrics = {
        'val': compute_regression_metrics(y_val_rul, xgb_val_rul_preds),
        'test_last_cycle': compute_regression_metrics(y_test_last_rul, xgb_test_rul_preds)
    }
    print("XGBoost Regressor Val Metrics:", xgb_reg_metrics['val'])
    print("XGBoost Regressor Test Metrics (Final Cycle):", xgb_reg_metrics['test_last_cycle'])
    joblib.dump(xgb_reg, os.path.join(output_dir, 'xgboost_regressor.joblib'))

    # 2. XGBoost Classifier (Failure Probability in next 30 cycles)
    print("\n--- Training XGBoost Classifier (Failure Risk Probability) ---")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    xgb_clf.fit(
        X_train, y_train_fail,
        eval_set=[(X_val, y_val_fail)],
        verbose=False
    )
    xgb_val_fail_probs = xgb_clf.predict_proba(X_val)[:, 1]
    xgb_test_fail_probs = xgb_clf.predict_proba(X_test_last)[:, 1]

    xgb_clf_metrics = {
        'val': compute_classification_metrics(y_val_fail, xgb_val_fail_probs),
        'test_last_cycle': compute_classification_metrics(y_test_last_fail, xgb_test_fail_probs)
    }
    print("XGBoost Classifier Val Metrics:", xgb_clf_metrics['val'])
    print("XGBoost Classifier Test Metrics (Final Cycle):", xgb_clf_metrics['test_last_cycle'])
    joblib.dump(xgb_clf, os.path.join(output_dir, 'xgboost_classifier.joblib'))

    # Feature importances (Top 20)
    feature_names = preprocessor.feature_columns
    importances = xgb_reg.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:20]
    top_features = [{
        'feature': feature_names[i],
        'importance': round(float(importances[i]), 5)
    } for i in sorted_idx]

    results = {
        'xgboost_regressor': xgb_reg_metrics,
        'xgboost_classifier': xgb_clf_metrics,
        'top_features': top_features
    }
    with open(os.path.join(output_dir, 'xgboost_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print("\nXGBoost training complete! Saved to", output_dir)
    return results


if __name__ == '__main__':
    train_xgboost()
