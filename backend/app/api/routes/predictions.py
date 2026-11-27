"""
Predictions and Batch Inference API Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.schemas import SensorReadingIn, PredictionOut, BatchPredictionIn, BatchPredictionOut
from backend.app.services.inference_service import InferenceService

router = APIRouter()


@router.post("", response_model=PredictionOut)
def predict_single(reading: SensorReadingIn):
    """
    Real-time inference endpoint: evaluates incoming telemetry reading
    and computes RUL, Failure Probability, Anomaly Score, and Health Score.
    """
    service = InferenceService.get_instance()
    reading_dict = reading.model_dump()
    result = service.predict_reading(reading_dict)
    
    # Remove private artifact key
    result.pop('_scaled_row', None)
    return result


@router.post("/batch", response_model=BatchPredictionOut)
def predict_batch(batch: BatchPredictionIn):
    """Batch prediction endpoint for multi-sensor or multi-cycle datasets."""
    service = InferenceService.get_instance()
    predictions = []
    
    for reading in batch.readings:
        r_dict = reading.model_dump()
        res = service.predict_reading(r_dict)
        res.pop('_scaled_row', None)
        predictions.append(res)
        
    return BatchPredictionOut(predictions=predictions)
