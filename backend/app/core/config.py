"""
PredictIQ System Configuration
Loads settings from environment variables and .env file.
"""
import os
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env if present in root or backend folder
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../../../.env"), override=False)
load_dotenv(override=False)


class Settings(BaseModel):
    PROJECT_NAME: str = Field(
        default_factory=lambda: os.getenv(
            "PROJECT_NAME", "PredictIQ – Intelligent Predictive Maintenance & Failure Forecasting System"
        )
    )
    VERSION: str = Field(default_factory=lambda: os.getenv("VERSION", "1.0.0"))
    API_V1_STR: str = "/api"
    ENVIRONMENT: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    DEBUG: bool = Field(default_factory=lambda: os.getenv("DEBUG", "true").lower() in ("true", "1", "yes"))
    
    # Server Host & Port
    HOST: str = Field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    PORT: int = Field(default_factory=lambda: int(os.getenv("PORT", "8000")))

    # Database Configuration (Defaults to local SQLite, can switch to PostgreSQL via env)
    DATABASE_URL: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./predictiq.db"))
    
    # Model Artifacts Path
    MODELS_DIR: str = Field(default_factory=lambda: os.getenv("MODELS_DIR", "backend/saved_models"))
    DATA_DIR: str = Field(default_factory=lambda: os.getenv("DATA_DIR", "backend/data/raw"))
    
    # Inference Thresholds
    CRITICAL_RUL_THRESHOLD: int = Field(
        default_factory=lambda: int(os.getenv("CRITICAL_RUL_THRESHOLD", "20"))
    )
    CAUTION_RUL_THRESHOLD: int = Field(
        default_factory=lambda: int(os.getenv("CAUTION_RUL_THRESHOLD", "50"))
    )
    FAILURE_PROB_THRESHOLD: float = Field(
        default_factory=lambda: float(os.getenv("FAILURE_PROB_THRESHOLD", "0.60"))
    )
    ANOMALY_SCORE_THRESHOLD: float = Field(
        default_factory=lambda: float(os.getenv("ANOMALY_SCORE_THRESHOLD", "0.60"))
    )
    
    # CORS
    CORS_ORIGINS: List[str] = ["*"]


settings = Settings()
