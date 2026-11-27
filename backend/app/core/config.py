"""
PredictIQ System Configuration
"""
import os
from typing import List
from pydantic import BaseModel, Field


class Settings(BaseModel):
    PROJECT_NAME: str = "PredictIQ – Intelligent Predictive Maintenance & Failure Forecasting System"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"
    
    # Database Configuration (Defaults to local SQLite, can switch to PostgreSQL via env)
    DATABASE_URL: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./predictiq.db"))
    
    # Model Artifacts Path
    MODELS_DIR: str = Field(default_factory=lambda: os.getenv("MODELS_DIR", "backend/saved_models"))
    DATA_DIR: str = Field(default_factory=lambda: os.getenv("DATA_DIR", "backend/data/raw"))
    
    # Inference Thresholds
    CRITICAL_RUL_THRESHOLD: int = 20
    CAUTION_RUL_THRESHOLD: int = 50
    FAILURE_PROB_THRESHOLD: float = 0.60
    ANOMALY_SCORE_THRESHOLD: float = 0.60
    
    # CORS
    CORS_ORIGINS: List[str] = ["*"]


settings = Settings()
