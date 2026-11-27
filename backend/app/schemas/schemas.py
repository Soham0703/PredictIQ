"""
Pydantic Schemas for Request / Response Serialization
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import datetime
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class SensorReadingIn(BaseModel):
    """Raw single-cycle reading payload."""
    unit_nr: int = Field(..., example=1)
    time_cycles: int = Field(..., example=50)
    setting_1: float = Field(default=0.0023, example=0.0023)
    setting_2: float = Field(default=0.0003, example=0.0003)
    setting_3: float = Field(default=100.0, example=100.0)
    sensors: Dict[str, float] = Field(..., description="Dict mapping s_1..s_21 to float sensor values")


class PredictionOut(BaseModel):
    """Prediction output containing RUL, failure prob, health score and anomaly status."""
    unit_nr: int
    time_cycle: int
    predicted_rul: float
    failure_probability: float
    health_score: float
    anomaly_score: float
    is_anomaly: bool
    status: str # HEALTHY, CAUTION, CRITICAL
    confidence_interval: Dict[str, float]


class BatchPredictionIn(BaseModel):
    readings: List[SensorReadingIn]


class BatchPredictionOut(BaseModel):
    predictions: List[PredictionOut]


class EquipmentOut(BaseModel):
    unit_nr: int
    name: str
    subsystem: str
    status: str
    current_cycle: int
    max_known_cycle: int
    current_rul: float
    failure_probability: float
    health_score: float
    anomaly_score: float
    last_updated: Optional[datetime.datetime]

    class Config:
        from_attributes = True


class FleetKPIsOut(BaseModel):
    total_assets: int
    healthy_assets: int
    caution_assets: int
    critical_assets: int
    average_fleet_rul: float
    active_anomalies: int


class TelemetryPoint(BaseModel):
    time_cycle: int
    setting_1: float
    setting_2: float
    sensors: Dict[str, float]
    predicted_rul: Optional[float] = None
    health_score: Optional[float] = None


class MaintenanceAlertOut(BaseModel):
    id: int
    unit_nr: int
    time_cycle: int
    severity: str
    primary_subsystem: str
    urgency: str
    findings: List[str]
    recommended_actions: List[str]
    status: str
    created_at: datetime.datetime

    class Config:
        from_attributes = True


class ModelBenchmarkInfo(BaseModel):
    dataset: str
    test_units_count: int
    comparison: Dict[str, Any]
    anomaly_detection: Dict[str, Any]
