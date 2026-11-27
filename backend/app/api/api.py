"""
FastAPI Main API Router
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from fastapi import APIRouter

from backend.app.api.routes import fleet, telemetry, predictions, explainability, alerts, models_info

api_router = APIRouter()

api_router.include_router(fleet.router, prefix="/fleet", tags=["Fleet & Assets"])
api_router.include_router(telemetry.router, prefix="/telemetry", tags=["Telemetry & Simulation"])
api_router.include_router(predictions.router, prefix="/predict", tags=["Predictions"])
api_router.include_router(explainability.router, prefix="/explain", tags=["Explainable AI (SHAP)"])
api_router.include_router(alerts.router, prefix="/alerts", tags=["Maintenance Alerts"])
api_router.include_router(models_info.router, prefix="/models", tags=["Model Benchmarks & Info"])
