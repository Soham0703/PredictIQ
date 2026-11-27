"""
Fleet and Asset API Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.core.database import get_db
from backend.app.models.db_models import Equipment
from backend.app.schemas.schemas import EquipmentOut, FleetKPIsOut
from backend.app.services.simulation_service import SimulationService

router = APIRouter()


@router.get("", response_model=List[EquipmentOut])
def list_fleet(
    status: Optional[str] = Query(None, description="Filter by status: HEALTHY, CAUTION, CRITICAL"),
    limit: int = Query(100, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """Retrieves all equipment units in the fleet with optional status filter."""
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    query = db.query(Equipment)
    if status:
        query = query.filter(Equipment.status == status.upper())
    
    return query.order_by(Equipment.unit_nr).limit(limit).all()


@router.get("/kpis", response_model=FleetKPIsOut)
def get_fleet_kpis(db: Session = Depends(get_db)):
    """Computes high-level Fleet Health KPIs."""
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    total = db.query(Equipment).count()
    healthy = db.query(Equipment).filter(Equipment.status == "HEALTHY").count()
    caution = db.query(Equipment).filter(Equipment.status == "CAUTION").count()
    critical = db.query(Equipment).filter(Equipment.status == "CRITICAL").count()
    
    avg_rul = db.query(func.avg(Equipment.current_rul)).scalar() or 0.0
    active_anomalies = db.query(Equipment).filter(Equipment.anomaly_score >= 0.60).count()

    return FleetKPIsOut(
        total_assets=total,
        healthy_assets=healthy,
        caution_assets=caution,
        critical_assets=critical,
        average_fleet_rul=round(float(avg_rul), 1),
        active_anomalies=active_anomalies
    )


@router.get("/{unit_nr}", response_model=EquipmentOut)
def get_equipment_detail(unit_nr: int, db: Session = Depends(get_db)):
    """Retrieves current health profile of a single turbofan engine."""
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    eq = db.query(Equipment).filter(Equipment.unit_nr == unit_nr).first()
    if not eq:
        raise HTTPException(status_code=404, detail=f"Equipment unit #{unit_nr} not found")
    return eq
