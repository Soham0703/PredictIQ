"""
Model Architecture and Benchmark Info Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings
from backend.ml.data_loader import SENSOR_METADATA, ACTIVE_SENSORS

router = APIRouter()


@router.get("/benchmark")
def get_benchmark_summary():
    """Returns actual benchmark evaluation metrics computed across all models on NASA C-MAPSS."""
    path = os.path.join(settings.MODELS_DIR, 'benchmark_summary.json')
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Benchmark summary file not found")
        
    with open(path, 'r') as f:
        data = json.load(f)
    return data


@router.get("/sensors")
def get_sensor_metadata():
    """Returns physical specifications and component mappings for turbofan sensors."""
    return {
        'active_sensors': ACTIVE_SENSORS,
        'metadata': SENSOR_METADATA
    }


@router.get("/feature-importances")
def get_feature_importances():
    """Returns top global feature importances extracted from the trained XGBoost model."""
    path = os.path.join(settings.MODELS_DIR, 'xgboost_metrics.json')
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="XGBoost metrics not found")

    with open(path, 'r') as f:
        data = json.load(f)
        
    return {
        'top_features': data.get('top_features', [])
    }
