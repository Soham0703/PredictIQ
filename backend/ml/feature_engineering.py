"""
Feature Engineering and Preprocessing Pipeline
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import joblib
from typing import Tuple, List, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler

from backend.ml.data_loader import (
    INDEX_COLS, SETTING_COLS, ACTIVE_SENSORS, RUL_CLIP_MAX, EARLY_WARNING_WINDOW
)

DEFAULT_WINDOWS = [5, 15, 30]
LAG_STEPS = [5, 15]


def extract_features_for_unit(df_unit: pd.DataFrame, windows: List[int] = DEFAULT_WINDOWS, lags: List[int] = LAG_STEPS) -> pd.DataFrame:
    """
    Computes rolling statistics and lag differences per engine unit.
    Ensures zero future-data leakage by using only backward rolling windows.
    """
    df_u = df_unit.sort_values('time_cycles').copy()
    
    # Base active sensors to compute temporal features for
    features_to_roll = ['setting_1', 'setting_2'] + ACTIVE_SENSORS
    
    for w in windows:
        # Rolling Mean
        rolled_mean = df_u[features_to_roll].rolling(window=w, min_periods=1).mean()
        rolled_mean.columns = [f"{col}_mean_{w}" for col in features_to_roll]
        
        # Rolling Std
        rolled_std = df_u[features_to_roll].rolling(window=w, min_periods=1).std().fillna(0.0)
        rolled_std.columns = [f"{col}_std_{w}" for col in features_to_roll]
        
        # Rolling Min and Max for key sensors
        rolled_min = df_u[ACTIVE_SENSORS].rolling(window=w, min_periods=1).min()
        rolled_min.columns = [f"{col}_min_{w}" for col in ACTIVE_SENSORS]
        
        rolled_max = df_u[ACTIVE_SENSORS].rolling(window=w, min_periods=1).max()
        rolled_max.columns = [f"{col}_max_{w}" for col in ACTIVE_SENSORS]
        
        df_u = pd.concat([df_u, rolled_mean, rolled_std, rolled_min, rolled_max], axis=1)

    # Lag differences (velocity/drift)
    for lag in lags:
        diff = df_u[ACTIVE_SENSORS].diff(periods=lag).fillna(0.0)
        diff.columns = [f"{col}_diff_{lag}" for col in ACTIVE_SENSORS]
        df_u = pd.concat([df_u, diff], axis=1)

    return df_u


def engineer_features(df: pd.DataFrame, windows: List[int] = DEFAULT_WINDOWS, lags: List[int] = LAG_STEPS) -> pd.DataFrame:
    """Apply feature extraction engine-by-engine to prevent boundary contamination."""
    dfs = []
    for unit_nr, group in df.groupby('unit_nr'):
        processed_unit = extract_features_for_unit(group, windows=windows, lags=lags)
        dfs.append(processed_unit)
    return pd.concat(dfs, ignore_index=True)


class CMAPSSPreprocessor:
    """
    Production Preprocessor for NASA C-MAPSS dataset.
    Handles feature engineering, scaling, sequence generation for LSTMs,
    and persistent artifact management.
    """
    def __init__(self, scaler_type: str = 'robust', sequence_length: int = 30):
        self.scaler_type = scaler_type
        self.sequence_length = sequence_length
        self.scaler = RobustScaler() if scaler_type == 'robust' else StandardScaler()
        self.feature_columns: List[str] = []
        self.is_fitted = False

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Identifies feature columns excluding identifiers and targets."""
        exclude = set(INDEX_COLS + ['max_cycle', 'test_cutoff_cycle', 'RUL_final', 'total_life',
                                     'RUL', 'RUL_clipped', 'failure_label', 'health_score',
                                     'setting_3', 's_1', 's_5', 's_10', 's_16', 's_18', 's_19'])
        return [c for c in df.columns if c not in exclude]

    def fit_transform(self, df_train: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray], pd.DataFrame]:
        """
        Fits scaler on train features and returns scaled matrix, targets, and enriched dataframe.
        """
        df_feat = engineer_features(df_train)
        self.feature_columns = self.get_feature_columns(df_feat)
        
        X_train_raw = df_feat[self.feature_columns].values
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        self.is_fitted = True
        
        targets = {
            'rul': df_feat['RUL_clipped'].values,
            'rul_raw': df_feat['RUL'].values,
            'failure': df_feat['failure_label'].values,
            'health': df_feat['health_score'].values
        }
        return X_train_scaled, targets, df_feat

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray], pd.DataFrame]:
        """
        Transforms unseen data (validation or test) using fitted parameters.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before calling transform!")
            
        df_feat = engineer_features(df)
        X_raw = df_feat[self.feature_columns].values
        X_scaled = self.scaler.transform(X_raw)
        
        targets = {}
        if 'RUL_clipped' in df_feat.columns:
            targets['rul'] = df_feat['RUL_clipped'].values
            targets['rul_raw'] = df_feat['RUL'].values
            targets['failure'] = df_feat['failure_label'].values
            targets['health'] = df_feat['health_score'].values
            
        return X_scaled, targets, df_feat

    def transform_single_reading(self, reading_dict: Dict[str, float], history_readings: Optional[List[Dict[str, float]]] = None) -> np.ndarray:
        """
        Transforms a single real-time sensor reading using recent historical buffer.
        """
        if history_readings is None or len(history_readings) == 0:
            df_hist = pd.DataFrame([reading_dict])
        else:
            all_readings = history_readings + [reading_dict]
            df_hist = pd.DataFrame(all_readings)
            
        df_hist['unit_nr'] = reading_dict.get('unit_nr', 1)
        if 'time_cycles' not in df_hist.columns:
            df_hist['time_cycles'] = np.arange(1, len(df_hist) + 1)
            
        df_feat = extract_features_for_unit(df_hist)
        last_row = df_feat.iloc[[-1]][self.feature_columns].values
        return self.scaler.transform(last_row)

    def create_sequences(self, df_featured: pd.DataFrame, X_scaled: np.ndarray, is_test_last_cycle_only: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generates 3D sliding sequence arrays (samples, sequence_length, features) for LSTM.
        For test evaluation, is_test_last_cycle_only extracts the final cycle window per unit.
        """
        seq_list = []
        rul_list = []
        fail_list = []
        
        # Add scaled features to dataframe to slice by unit
        scaled_df = df_featured[['unit_nr', 'time_cycles']].copy()
        if 'RUL_clipped' in df_featured.columns:
            scaled_df['RUL_clipped'] = df_featured['RUL_clipped'].values
            scaled_df['failure_label'] = df_featured['failure_label'].values
        else:
            scaled_df['RUL_clipped'] = 0.0
            scaled_df['failure_label'] = 0
            
        unit_indices = df_featured.groupby('unit_nr').indices
        
        for unit_nr, indices in unit_indices.items():
            unit_X = X_scaled[indices]
            unit_rul = scaled_df.loc[indices, 'RUL_clipped'].values
            unit_fail = scaled_df.loc[indices, 'failure_label'].values
            n_cycles = len(indices)
            
            if is_test_last_cycle_only:
                # Get the last sequence_length window for this test unit
                if n_cycles >= self.sequence_length:
                    seq = unit_X[-self.sequence_length:]
                else:
                    # Pad front with first reading
                    pad_len = self.sequence_length - n_cycles
                    pad = np.repeat(unit_X[[0]], pad_len, axis=0)
                    seq = np.vstack([pad, unit_X])
                seq_list.append(seq)
                rul_list.append(unit_rul[-1])
                fail_list.append(unit_fail[-1])
            else:
                # Full sliding windows for training/validation
                for end_idx in range(1, n_cycles + 1):
                    start_idx = max(0, end_idx - self.sequence_length)
                    sub_seq = unit_X[start_idx:end_idx]
                    if len(sub_seq) < self.sequence_length:
                        pad_len = self.sequence_length - len(sub_seq)
                        pad = np.repeat(sub_seq[[0]], pad_len, axis=0)
                        sub_seq = np.vstack([pad, sub_seq])
                    seq_list.append(sub_seq)
                    rul_list.append(unit_rul[end_idx - 1])
                    fail_list.append(unit_fail[end_idx - 1])
                    
        return np.array(seq_list, dtype=np.float32), np.array(rul_list, dtype=np.float32), np.array(fail_list, dtype=np.float32)

    def save(self, filepath: str = 'backend/saved_models/preprocessor.joblib'):
        """Serializes preprocessor artifact."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str = 'backend/saved_models/preprocessor.joblib') -> 'CMAPSSPreprocessor':
        """Deserializes preprocessor artifact."""
        return joblib.load(filepath)
