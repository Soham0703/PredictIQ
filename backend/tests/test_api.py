"""
Integration Tests for FastAPI Endpoints
"""
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_check_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "HEALTHY"
    assert data["models_loaded"] is True


def test_fleet_and_kpis_endpoints():
    kpi_resp = client.get("/api/fleet/kpis")
    assert kpi_resp.status_code == 200
    kpis = kpi_resp.json()
    assert kpis["total_assets"] == 100
    assert "average_fleet_rul" in kpis
    
    fleet_resp = client.get("/api/fleet?limit=10")
    assert fleet_resp.status_code == 200
    fleet = fleet_resp.json()
    assert len(fleet) == 10
    assert fleet[0]["unit_nr"] == 1


def test_telemetry_history_and_simulation_step():
    hist_resp = client.get("/api/telemetry/1/history")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert "history" in hist
    assert len(hist["history"]) > 0

    step_resp = client.post("/api/telemetry/1/simulate-step?steps=1")
    assert step_resp.status_code == 200
    step_data = step_resp.json()
    assert "prediction" in step_data
    assert "current_cycle" in step_data


def test_custom_prediction_endpoint():
    payload = {
        "unit_nr": 1,
        "time_cycles": 100,
        "setting_1": 0.0023,
        "setting_2": 0.0003,
        "setting_3": 100.0,
        "sensors": {
            "s_2": 642.5,
            "s_3": 1585.0,
            "s_4": 1400.0,
            "s_6": 21.6,
            "s_7": 554.0,
            "s_8": 2388.0,
            "s_9": 9050.0,
            "s_11": 47.3,
            "s_12": 521.8,
            "s_13": 2388.0,
            "s_14": 8130.0,
            "s_15": 8.4,
            "s_17": 392.0,
            "s_20": 38.8,
            "s_21": 23.3
        }
    }
    pred_resp = client.post("/api/predict", json=payload)
    assert pred_resp.status_code == 200
    pred = pred_resp.json()
    assert "predicted_rul" in pred
    assert "failure_probability" in pred
    assert "health_score" in pred
    assert "status" in pred


def test_explainability_endpoint():
    exp_resp = client.get("/api/explain/1")
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert "top_features" in exp
    assert "diagnostic_advisory" in exp
    assert exp["diagnostic_advisory"]["severity"] in ["NORMAL", "CAUTION", "WARNING", "CRITICAL"]


def test_benchmark_endpoint():
    bench_resp = client.get("/api/models/benchmark")
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    assert "comparison" in bench
    assert "xgboost" in bench["comparison"]
    assert "lstm" in bench["comparison"]
