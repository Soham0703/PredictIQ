"""
Telemetry and Simulation Playback Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from typing import Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.db_models import Equipment
from backend.app.services.simulation_service import SimulationService
from backend.ml.data_loader import SENSOR_COLS, SENSOR_METADATA

router = APIRouter()


@router.get("/{unit_nr}/history")
def get_unit_history(unit_nr: int, db: Session = Depends(get_db)):
    """
    Returns time-series sensor telemetry and RUL trajectory from cycle 1
    up to the current simulation cycle for the requested turbofan unit.
    """
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    eq = db.query(Equipment).filter(Equipment.unit_nr == unit_nr).first()
    if not eq:
        raise HTTPException(status_code=404, detail=f"Unit #{unit_nr} not found")

    if unit_nr not in sim.unit_groups:
        raise HTTPException(status_code=404, detail="Unit telemetry data not found in C-MAPSS dataset")

    group = sim.unit_groups[unit_nr]
    history_df = group[group['time_cycles'] <= eq.current_cycle]

    records = []
    for _, row in history_df.iterrows():
        records.append({
            'time_cycle': int(row['time_cycles']),
            'setting_1': round(float(row['setting_1']), 4),
            'setting_2': round(float(row['setting_2']), 4),
            'ground_truth_rul': round(float(row.get('RUL', 0.0)), 1),
            'ground_truth_health': round(float(row.get('health_score', 100.0)), 1),
            'sensors': {s: round(float(row[s]), 4) for s in SENSOR_COLS}
        })

    return {
        'unit_nr': unit_nr,
        'current_cycle': eq.current_cycle,
        'max_available_cycle': int(group['time_cycles'].max()),
        'history': records,
        'sensor_metadata': SENSOR_METADATA
    }


@router.post("/{unit_nr}/simulate-step")
def advance_simulation(
    unit_nr: int,
    steps: int = Query(1, ge=1, le=50, description="Cycles to advance"),
    db: Session = Depends(get_db)
):
    """Advances simulation playback by N flight cycles, invoking live ML inference."""
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    try:
        result = sim.advance_unit_simulation(db, unit_nr, steps=steps)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/{unit_nr}/simulate-reset")
def reset_simulation(unit_nr: int, db: Session = Depends(get_db)):
    """Resets unit simulation back to initial nominal cycle."""
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    try:
        return sim.reset_unit_simulation(db, unit_nr)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
