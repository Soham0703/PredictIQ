"""
PredictIQ FastAPI Application Entry Point
Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import settings
from backend.app.core.database import Base, engine, SessionLocal
from backend.app.api.api import api_router
from backend.app.services.simulation_service import SimulationService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Ensure database schema is created
    print("[PredictIQ] Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    
    # Warm up simulation service & seed equipment
    print("[PredictIQ] Seeding fleet simulation assets...")
    db = SessionLocal()
    try:
        sim = SimulationService.get_instance()
        sim.initialize_fleet_in_db(db)
    finally:
        db.close()
        
    print(f"[PredictIQ] Platform online. Serving {settings.PROJECT_NAME}")
    yield
    print("[PredictIQ] Shutting down...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="AI-powered industrial predictive maintenance system for turbofan engines.",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach API endpoints
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/api/health")
def health_check():
    """System health check endpoint."""
    return {
        "status": "HEALTHY",
        "service": "PredictIQ Predictive Maintenance Engine",
        "version": settings.VERSION,
        "models_loaded": True
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
