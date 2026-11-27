"""
Unit Tests for Data Loading and Feature Preprocessing
"""
import pytest
import numpy as np
import pandas as pd

from backend.ml.data_loader import (
    load_raw_data, compute_target_labels, compute_test_target_labels,
    RUL_CLIP_MAX, EARLY_WARNING_WINDOW
)
from backend.ml.feature_engineering import CMAPSSPreprocessor


def test_data_loader():
    df_train, df_test, df_rul = load_raw_data()
    assert not df_train.empty
    assert not df_test.empty
    assert len(df_rul) == 100
    assert df_train['unit_nr'].nunique() == 100
    assert df_test['unit_nr'].nunique() == 100


def test_target_label_computation():
    df_train, _, _ = load_raw_data()
    df_labeled = compute_target_labels(df_train)
    
    assert 'RUL' in df_labeled.columns
    assert 'RUL_clipped' in df_labeled.columns
    assert 'failure_label' in df_labeled.columns
    assert 'health_score' in df_labeled.columns
    
    # RUL clipped should never exceed RUL_CLIP_MAX (125)
    assert df_labeled['RUL_clipped'].max() <= RUL_CLIP_MAX
    # Failure label should be 1 when RUL <= early warning window
    failing_rows = df_labeled[df_labeled['RUL'] <= EARLY_WARNING_WINDOW]
    assert (failing_rows['failure_label'] == 1).all()


def test_preprocessor_fit_transform():
    df_train, _, _ = load_raw_data()
    df_labeled = compute_target_labels(df_train)
    
    # Subsample 2 units for fast test
    df_sub = df_labeled[df_labeled['unit_nr'] <= 2].copy()
    preprocessor = CMAPSSPreprocessor(scaler_type='robust', sequence_length=15)
    
    X_scaled, targets, df_feat = preprocessor.fit_transform(df_sub)
    assert preprocessor.is_fitted
    assert X_scaled.shape[0] == len(df_sub)
    assert len(preprocessor.feature_columns) > 50
    assert 'rul' in targets
    assert 'failure' in targets
    
    # Test sequence generation
    seqs, ruls, fails = preprocessor.create_sequences(df_feat, X_scaled)
    assert seqs.shape == (len(df_sub), 15, len(preprocessor.feature_columns))
    assert len(ruls) == len(df_sub)
    assert len(fails) == len(df_sub)
