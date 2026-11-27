"""
Explainable AI (SHAP) Routes
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.db_models import Equipment
from backend.app.services.simulation_service import SimulationService
from backend.app.services.inference_service import InferenceService
from backend.ml.data_loader import SENSOR_COLS

router = APIRouter()


@router.get("/{unit_nr}")
def explain_unit_state(unit_nr: int, db: Session = Depends(get_db)):
    """
    Computes SHAP feature attributions and domain-informed maintenance recommendations
    for the current state of the requested engine unit.
    """
    sim = SimulationService.get_instance()
    sim.initialize_fleet_in_db(db)

    eq = db.query(Equipment).filter(Equipment.unit_nr == unit_nr).first()
    if not eq:
        raise HTTPException(status_code=404, detail=f"Equipment unit #{unit_nr} not found")

    if unit_nr not in sim.unit_groups:
        raise HTTPException(status_code=404, detail="Unit telemetry data not found in C-MAPSS dataset")

    # Get history up to current cycle
    group = sim.unit_groups[unit_nr]
    history_df = group[group['time_cycles'] <= eq.current_cycle]

    history_readings = []
    for _, r in history_df.tail(30).iterrows():
        history_readings.append({
            'unit_nr': unit_nr,
            'time_cycles': int(r['time_cycles']),
            'setting_1': float(r['setting_1']),
            'setting_2': float(r['setting_2']),
            'setting_3': float(r['setting_3']),
            'sensors': {s: float(r[s]) for s in SENSOR_COLS}
        })

    latest_reading = history_readings[-1]
    history_buffer = history_readings[:-1]

    inference = InferenceService.get_instance()
    pred = inference.predict_reading(latest_reading, history_buffer)
    scaled_row = pred['_scaled_row']

    explanation = inference.explain(scaled_row, top_k=8)
    explanation['unit_nr'] = unit_nr
    explanation['current_cycle'] = eq.current_cycle
    explanation['health_score'] = pred['health_score']
    explanation['status'] = pred['status']

    return explanation
