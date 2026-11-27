"""
Maintenance Alerts API Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.db_models import MaintenanceAlert
from backend.app.schemas.schemas import MaintenanceAlertOut

router = APIRouter()


@router.get("", response_model=List[MaintenanceAlertOut])
def list_alerts(
    unit_nr: Optional[int] = Query(None, description="Filter by unit number"),
    status: Optional[str] = Query(None, description="Filter by status: OPEN, ACKNOWLEDGED, RESOLVED"),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):
    """Retrieves prescriptive maintenance alerts with optional status/unit filters."""
    query = db.query(MaintenanceAlert)
    if unit_nr is not None:
        query = query.filter(MaintenanceAlert.unit_nr == unit_nr)
    if status is not None:
        query = query.filter(MaintenanceAlert.status == status.upper())

    return query.order_by(MaintenanceAlert.created_at.desc()).limit(limit).all()


@router.post("/{alert_id}/acknowledge", response_model=MaintenanceAlertOut)
def acknowledge_alert(alert_id: int, db: Session = Depends(get_db)):
    """Marks a maintenance alert as ACKNOWLEDGED by maintenance crew."""
    alert = db.query(MaintenanceAlert).filter(MaintenanceAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert #{alert_id} not found")

    alert.status = "ACKNOWLEDGED"
    db.commit()
    db.refresh(alert)
    return alert


@router.post("/{alert_id}/resolve", response_model=MaintenanceAlertOut)
def resolve_alert(alert_id: int, db: Session = Depends(get_db)):
    """Marks a maintenance alert as RESOLVED following maintenance action."""
    alert = db.query(MaintenanceAlert).filter(MaintenanceAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert #{alert_id} not found")

    alert.status = "RESOLVED"
    db.commit()
    db.refresh(alert)
    return alert
