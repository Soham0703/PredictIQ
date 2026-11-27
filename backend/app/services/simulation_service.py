"""
Fleet Telemetry Simulation Service
Streams real flight cycle telemetry from NASA C-MAPSS dataset.
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import pandas as pd
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.models.db_models import Equipment, SensorTelemetry, PredictionRecord, MaintenanceAlert
from backend.app.services.inference_service import InferenceService
from backend.ml.data_loader import load_raw_data, compute_test_target_labels, SENSOR_COLS


class SimulationService:
    """Manages playback, live telemetry streaming, and database synchronization."""
    _instance = None

    def __init__(self):
        print("[SimulationService] Loading NASA C-MAPSS test dataset for simulation...")
        _, df_test, df_rul = load_raw_data(settings.DATA_DIR)
        self.df_test = compute_test_target_labels(df_test, df_rul)
        self.inference_service = InferenceService.get_instance()
        # Pre-group test data by unit_nr for high-speed indexing
        self.unit_groups = {
            unit: group.sort_values('time_cycles').reset_index(drop=True)
            for unit, group in self.df_test.groupby('unit_nr')
        }
        print(f"[SimulationService] Ready with {len(self.unit_groups)} test turbofans.")

    @classmethod
    def get_instance(cls) -> 'SimulationService':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize_fleet_in_db(self, db: Session):
        """Seeds equipment table with 100 turbofan units if not already present."""
        existing_count = db.query(Equipment).count()
        if existing_count >= 100:
            return

        print(f"[SimulationService] Seeding database with {len(self.unit_groups)} equipment assets...")
        for unit_nr, group in self.unit_groups.items():
            first_row = group.iloc[0]
            max_cycle = int(group['time_cycles'].max())
            
            # Initial baseline reading
            reading_dict = {
                'unit_nr': unit_nr,
                'time_cycles': int(first_row['time_cycles']),
                'setting_1': float(first_row['setting_1']),
                'setting_2': float(first_row['setting_2']),
                'setting_3': float(first_row['setting_3']),
                'sensors': {s: float(first_row[s]) for s in SENSOR_COLS}
            }
            pred = self.inference_service.predict_reading(reading_dict)

            eq = Equipment(
                unit_nr=unit_nr,
                name=f"Turbofan Unit #{unit_nr:03d}",
                subsystem="CFM-Class High-Bypass Turbofan Engine",
                status=pred['status'],
                current_cycle=int(first_row['time_cycles']),
                max_known_cycle=max_cycle,
                current_rul=pred['predicted_rul'],
                failure_probability=pred['failure_probability'],
                health_score=pred['health_score'],
                anomaly_score=pred['anomaly_score']
            )
            db.add(eq)
        db.commit()
        print("[SimulationService] Fleet seeded successfully.")

    def get_unit_telemetry_at_cycle(self, unit_nr: int, cycle: int) -> Optional[Dict[str, Any]]:
        """Retrieves raw telemetry snapshot for given unit at requested flight cycle."""
        if unit_nr not in self.unit_groups:
            return None
        group = self.unit_groups[unit_nr]
        rows = group[group['time_cycles'] == cycle]
        if rows.empty:
            return None
        row = rows.iloc[0]
        return {
            'unit_nr': unit_nr,
            'time_cycles': cycle,
            'setting_1': float(row['setting_1']),
            'setting_2': float(row['setting_2']),
            'setting_3': float(row['setting_3']),
            'sensors': {s: float(row[s]) for s in SENSOR_COLS}
        }

    def advance_unit_simulation(self, db: Session, unit_nr: int, steps: int = 1) -> Dict[str, Any]:
        """
        Advances the simulation of an engine unit by `steps` cycles.
        Performs ML inference, logs telemetry and predictions, updates status,
        and generates maintenance alerts if threshold crossed.
        """
        eq = db.query(Equipment).filter(Equipment.unit_nr == unit_nr).first()
        if not eq:
            raise ValueError(f"Equipment unit {unit_nr} not found in database.")

        group = self.unit_groups[unit_nr]
        max_available_cycle = int(group['time_cycles'].max())
        
        target_cycle = min(eq.current_cycle + steps, max_available_cycle)
        
        # Build history buffer up to target_cycle
        history_df = group[group['time_cycles'] <= target_cycle]
        history_readings = []
        for _, r in history_df.tail(30).iterrows(): # up to last 30 for rolling features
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

        # Execute unified inference
        pred = self.inference_service.predict_reading(latest_reading, history_buffer)

        # Update Equipment in DB
        eq.current_cycle = target_cycle
        eq.current_rul = pred['predicted_rul']
        eq.failure_probability = pred['failure_probability']
        eq.health_score = pred['health_score']
        eq.anomaly_score = pred['anomaly_score']
        eq.status = pred['status']

        # Persist Telemetry
        telem = SensorTelemetry(
            unit_nr=unit_nr,
            time_cycle=target_cycle,
            setting_1=latest_reading['setting_1'],
            setting_2=latest_reading['setting_2'],
            setting_3=latest_reading['setting_3'],
            sensor_data=latest_reading['sensors']
        )
        db.add(telem)

        # Persist Prediction
        pred_rec = PredictionRecord(
            unit_nr=unit_nr,
            time_cycle=target_cycle,
            predicted_rul=pred['predicted_rul'],
            failure_probability=pred['failure_probability'],
            health_score=pred['health_score'],
            anomaly_score=pred['anomaly_score'],
            model_version="XGBoost+LSTM-v1"
        )
        db.add(pred_rec)

        # If Critical or Warning, trigger explanation and create Maintenance Alert
        created_alert = None
        if pred['status'] in ['CAUTION', 'CRITICAL']:
            explanation = self.inference_service.explain(pred['_scaled_row'])
            advisory = explanation['diagnostic_advisory']
            
            # Check if active alert already exists for this cycle to avoid duplicate spam
            existing_alert = db.query(MaintenanceAlert).filter(
                MaintenanceAlert.unit_nr == unit_nr,
                MaintenanceAlert.time_cycle == target_cycle
            ).first()

            if not existing_alert:
                alert = MaintenanceAlert(
                    unit_nr=unit_nr,
                    time_cycle=target_cycle,
                    severity=advisory['severity'],
                    primary_subsystem=advisory['primary_subsystem'],
                    urgency=advisory['urgency'],
                    findings=advisory['findings'],
                    recommended_actions=advisory['recommended_actions'],
                    status="OPEN"
                )
                db.add(alert)
                db.flush()
                created_alert = {
                    'id': alert.id,
                    'severity': alert.severity,
                    'primary_subsystem': alert.primary_subsystem,
                    'urgency': alert.urgency,
                    'findings': alert.findings,
                    'recommended_actions': alert.recommended_actions
                }

        db.commit()

        # Remove internal scaled row before returning
        pred.pop('_scaled_row', None)

        return {
            'unit_nr': unit_nr,
            'current_cycle': target_cycle,
            'max_available_cycle': max_available_cycle,
            'is_at_end_of_trajectory': target_cycle >= max_available_cycle,
            'prediction': pred,
            'telemetry': latest_reading,
            'alert_triggered': created_alert
        }

    def reset_unit_simulation(self, db: Session, unit_nr: int) -> Dict[str, Any]:
        """Resets engine unit back to cycle 1."""
        eq = db.query(Equipment).filter(Equipment.unit_nr == unit_nr).first()
        if not eq:
            raise ValueError(f"Equipment unit {unit_nr} not found in database.")

        group = self.unit_groups[unit_nr]
        first_row = group.iloc[0]
        
        initial_reading = {
            'unit_nr': unit_nr,
            'time_cycles': 1,
            'setting_1': float(first_row['setting_1']),
            'setting_2': float(first_row['setting_2']),
            'setting_3': float(first_row['setting_3']),
            'sensors': {s: float(first_row[s]) for s in SENSOR_COLS}
        }
        pred = self.inference_service.predict_reading(initial_reading)
        
        eq.current_cycle = 1
        eq.current_rul = pred['predicted_rul']
        eq.failure_probability = pred['failure_probability']
        eq.health_score = pred['health_score']
        eq.anomaly_score = pred['anomaly_score']
        eq.status = pred['status']
        
        db.commit()
        pred.pop('_scaled_row', None)
        return {
            'unit_nr': unit_nr,
            'current_cycle': 1,
            'prediction': pred
        }
