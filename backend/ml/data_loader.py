"""
NASA C-MAPSS Dataset Loader
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
from typing import Tuple, Dict, List
import pandas as pd
import numpy as np

# Column definitions
INDEX_COLS = ['unit_nr', 'time_cycles']
SETTING_COLS = ['setting_1', 'setting_2', 'setting_3']
SENSOR_COLS = [f's_{i}' for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Non-informative / zero-variance columns in FD001
CONSTANT_COLS = ['setting_3', 's_1', 's_5', 's_10', 's_16', 's_18', 's_19']

# 14 primary informative sensors with significant degradation trends
ACTIVE_SENSORS = [
    's_2', 's_3', 's_4', 's_6', 's_7', 's_8', 's_9',
    's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21'
]

# Physical sensor descriptors for industrial explainability
SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    's_2': {'name': 'LPC Outlet Temp (T24)', 'unit': '°R', 'component': 'Low Pressure Compressor'},
    's_3': {'name': 'HPC Outlet Temp (T30)', 'unit': '°R', 'component': 'High Pressure Compressor'},
    's_4': {'name': 'LPT Outlet Temp (T50)', 'unit': '°R', 'component': 'Low Pressure Turbine'},
    's_6': {'name': 'Bypass Duct Pressure (P15)', 'unit': 'psia', 'component': 'Bypass Duct'},
    's_7': {'name': 'HPC Outlet Pressure (P30)', 'unit': 'psia', 'component': 'High Pressure Compressor'},
    's_8': {'name': 'Physical Fan Speed (Nf)', 'unit': 'rpm', 'component': 'Fan Module'},
    's_9': {'name': 'Physical Core Speed (Nc)', 'unit': 'rpm', 'component': 'Core Module'},
    's_11': {'name': 'HPC Static Pressure (Ps30)', 'unit': 'psia', 'component': 'High Pressure Compressor'},
    's_12': {'name': 'Fuel Ratio to Ps30 (phi)', 'unit': 'pps/psi', 'component': 'Combustor'},
    's_13': {'name': 'Corrected Fan Speed (NRf)', 'unit': 'rpm', 'component': 'Fan Module'},
    's_14': {'name': 'Corrected Core Speed (NRc)', 'unit': 'rpm', 'component': 'Core Module'},
    's_15': {'name': 'Bypass Ratio (BPR)', 'unit': 'ratio', 'component': 'Turbofan Bypass'},
    's_17': {'name': 'Bleed Enthalpy (htBleed)', 'unit': 'BTU/lbm', 'component': 'Bleed System'},
    's_20': {'name': 'HPT Coolant Bleed (W31)', 'unit': 'lbm/s', 'component': 'High Pressure Turbine'},
    's_21': {'name': 'LPT Coolant Bleed (W32)', 'unit': 'lbm/s', 'component': 'Low Pressure Turbine'}
}

# Maximum RUL clipping limit (standard piecewise degradation model)
RUL_CLIP_MAX = 125
# Failure prediction early-warning horizon (cycles)
EARLY_WARNING_WINDOW = 30


def load_raw_data(data_dir: str = 'backend/data/raw') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and true test RUL files from the data directory."""
    train_path = os.path.join(data_dir, 'train_FD001.txt')
    test_path = os.path.join(data_dir, 'test_FD001.txt')
    rul_path = os.path.join(data_dir, 'RUL_FD001.txt')

    if not (os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(rul_path)):
        raise FileNotFoundError(f"Missing one or more required data files in {data_dir}")

    df_train = pd.read_csv(train_path, sep=r'\s+', header=None, names=ALL_COLS)
    df_test = pd.read_csv(test_path, sep=r'\s+', header=None, names=ALL_COLS)
    df_rul = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL_final'])
    df_rul['unit_nr'] = np.arange(1, len(df_rul) + 1)

    return df_train, df_test, df_rul


def compute_target_labels(df_train: pd.DataFrame, clip_rul: int = RUL_CLIP_MAX, early_warning_w: int = EARLY_WARNING_WINDOW) -> pd.DataFrame:
    """
    Computes true continuous RUL, clipped piecewise RUL, and binary failure label (within early warning window).
    """
    df = df_train.copy()
    
    # Compute max cycle for each engine unit
    max_cycles = df.groupby('unit_nr')['time_cycles'].max().reset_index()
    max_cycles.rename(columns={'time_cycles': 'max_cycle'}, inplace=True)
    
    df = df.merge(max_cycles, on='unit_nr', how='left')
    df['RUL'] = df['max_cycle'] - df['time_cycles']
    df['RUL_clipped'] = df['RUL'].clip(upper=clip_rul)
    df['failure_label'] = (df['RUL'] <= early_warning_w).astype(int)
    
    # Health score from 0% (failure) to 100% (brand new)
    df['health_score'] = np.clip((df['RUL_clipped'] / clip_rul) * 100.0, 0.0, 100.0)
    
    return df


def compute_test_target_labels(df_test: pd.DataFrame, df_rul: pd.DataFrame, clip_rul: int = RUL_CLIP_MAX, early_warning_w: int = EARLY_WARNING_WINDOW) -> pd.DataFrame:
    """
    Computes true continuous RUL for all cycles in the test set using known ground truth final RUL.
    """
    df = df_test.copy()
    
    # Get last cycle for each test unit
    test_max = df.groupby('unit_nr')['time_cycles'].max().reset_index()
    test_max.rename(columns={'time_cycles': 'test_cutoff_cycle'}, inplace=True)
    test_max = test_max.merge(df_rul, on='unit_nr', how='left')
    test_max['total_life'] = test_max['test_cutoff_cycle'] + test_max['RUL_final']
    
    df = df.merge(test_max[['unit_nr', 'test_cutoff_cycle', 'RUL_final', 'total_life']], on='unit_nr', how='left')
    df['RUL'] = df['total_life'] - df['time_cycles']
    df['RUL_clipped'] = df['RUL'].clip(upper=clip_rul)
    df['failure_label'] = (df['RUL'] <= early_warning_w).astype(int)
    df['health_score'] = np.clip((df['RUL_clipped'] / clip_rul) * 100.0, 0.0, 100.0)
    
    return df
