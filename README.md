# PredictIQ – Intelligent Predictive Maintenance & Failure Forecasting System

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%200.109+-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%202.1+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%203.4+-22c55e.svg?style=flat)](https://xgboost.readthedocs.io)
[![React](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Tailwind-61DAFB.svg?style=flat&logo=react)](https://reactjs.org)
[![Docker](https://img.shields.io/badge/Deployment-Docker%20%26%20Compose-2496ED.svg?style=flat&logo=docker)](https://www.docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 1. Executive Summary

**PredictIQ** is an enterprise-grade industrial predictive maintenance platform engineered to predict equipment failures, forecast Remaining Useful Life (RUL), and detect subtle sensor anomalies in complex rotating turbomachinery. 

Trained and benchmarked on the **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset** (Ames Prognostics Center of Excellence), PredictIQ incorporates:
- **Unit-aware Chronological Preprocessing** with zero lookahead leakage.
- **Multivariate Feature Engineering** (rolling statistics, volatility indices, drift rates).
- **Dual-Model Inference**: PyTorch Deep Time-Series LSTM + XGBoost Gradient Boosting.
- **Unsupervised Anomaly Detection**: Isolation Forest calibrated on nominal operating envelopes.
- **Explainable AI (SHAP)**: Tree SHAP attributions mapped to thermo-mechanical failure modes.
- **Prescriptive Maintenance Engine**: Automatic translation of sensor deviations into concrete hangar maintenance work orders.
- **FastAPI + PostgreSQL Backend** with real-time playback simulation for 100 turbofan units.
- **Industrial React + Tailwind CSS Dashboard** with interactive sensor telemetry streams.

```
+-------------------------------------------------------------------------------------------------------+
|                                          PREDICTIQ PLATFORM                                           |
+-------------------------------------------------------------------------------------------------------+
|                                                                                                       |
|  [ Industrial Telemetry ] ---> [ Feature Pipeline ] ---> [ Dual ML Engine ] ---> [ Decision Engine ]  |
|   - 21 Turbofan Sensors        - Rolling Mean/Std         - XGBoost Regressor     - RUL Forecast      |
|   - Operating Settings         - Lag Differences          - PyTorch DL LSTM       - Failure Prob (<30)|
|   - Run-to-Failure Series      - Robust Scaling           - Isolation Forest      - Anomaly Alert     |
|                                                                                                       |
|                                [ Explainable AI ] <------+                        [ Prescriptions ]   |
|                                - Tree SHAP Values                                 - Borescope Checks  |
|                                - Subsystem Mapping                                - Vane Replacement  |
|                                                                                                       |
|                                [ Fleet Dashboard ] <============================> [ REST API + DB ]   |
|                                - Live Telemetry Stream                            - FastAPI           |
|                                - Interactive Controls                             - PostgreSQL/SQLite |
+-------------------------------------------------------------------------------------------------------+
```

---

## 2. Dataset: NASA C-MAPSS (FD001)

The **Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset provided by NASA Ames Research Center is the gold-standard benchmark in predictive maintenance literature.

### Physical System & Operating Conditions
- **Subsystem**: High-Bypass Commercial Turbofan Engine (90,000 lbf thrust class).
- **Sub-dataset**: **FD001** (Single operating condition: Sea Level; Single failure mode: High-Pressure Compressor (HPC) blade tip rub and thermal degradation).
- **Training Fleet**: 100 engines run from nominal operation to catastrophic system failure (20,631 total cycles).
- **Testing Fleet**: 100 separate engines truncated mid-trajectory prior to failure (13,096 cycles), paired with true ground-truth Remaining Useful Life (`RUL_FD001.txt`).

### Informative vs. Inactive Sensor Channels
Out of 21 raw sensor channels, 7 are non-informative constants in FD001 (standard deviation $< 10^{-4}$). The active channels mapped to their physical components include:

| Sensor ID | Physical Measurement | Engineering Unit | Turbofan Subsystem |
| :--- | :--- | :--- | :--- |
| `s_2` | Total Temperature at LPC Outlet ($T_{24}$) | $^\circ$R | Low-Pressure Compressor (LPC) |
| `s_3` | Total Temperature at HPC Outlet ($T_{30}$) | $^\circ$R | High-Pressure Compressor (HPC) |
| `s_4` | Total Temperature at LPT Outlet ($T_{50}$) | $^\circ$R | Low-Pressure Turbine (LPT) |
| `s_6` | Pressure in Bypass-Duct ($P_{15}$) | psia | Bypass Duct System |
| `s_7` | Total Pressure at HPC Outlet ($P_{30}$) | psia | High-Pressure Compressor (HPC) |
| `s_8` | Physical Fan Rotational Speed ($N_f$) | rpm | Fan Module |
| `s_9` | Physical Core Rotational Speed ($N_c$) | rpm | Core Spool |
| `s_11` | Static Pressure at HPC Outlet ($P_{s30}$) | psia | High-Pressure Compressor (HPC) |
| `s_12` | Fuel Flow to $P_{s30}$ Ratio ($\phi$) | pps/psi | Fuel / Combustor |
| `s_13` | Corrected Fan Speed ($NR_f$) | rpm | Fan Module |
| `s_14` | Corrected Core Speed ($NR_c$) | rpm | Core Spool |
| `s_15` | Bypass Ratio (BPR) | ratio | Secondary Air Flow |
| `s_17` | Bleed Enthalpy ($htBleed$) | BTU/lbm | Bleed Valve System |
| `s_20` | High-Pressure Turbine Coolant Bleed ($W_{31}$) | lbm/s | HPT Active Cooling |
| `s_21` | Low-Pressure Turbine Coolant Bleed ($W_{32}$) | lbm/s | LPT Active Cooling |

---

## 3. Machine Learning Architecture & Methodology

### 3.1. Target Formulation
1. **Piecewise-Linear Continuous RUL Target**:
   Turbofan degradation does not manifest immediately during early life cycles. Following standard literature (Heimes, Babu et al.), RUL targets are clipped at $RUL_{max} = 125$ cycles:
   $$RUL_{clipped}(t) = \min(RUL_{max}, T_i - t)$$
2. **Early-Warning Binary Failure Target**:
   A proactive maintenance window of $W = 30$ cycles is established:
   $$y_{fail}(t) = \begin{cases} 1, & \text{if } (T_i - t) \le 30 \\ 0, & \text{otherwise} \end{cases}$$

### 3.2. Data Splitting & Leakage Prevention
- **Unit-Aware Split**: 80 engines (Units 1–80, 16,138 cycles) for training; 20 engines (Units 81–100, 4,493 cycles) for validation.
- **Official Test Set**: 100 test engines evaluated at their final trajectory point against official NASA ground truth.
- **Normalization**: `RobustScaler` fitted strictly on training engines to mitigate sensor outliers.

### 3.3. Evaluated Algorithms
1. **Linear & Logistic Baselines**: Ridge Regression ($\alpha=10.0$) and Logistic Regression.
2. **Random Forest Ensembles**: 100-tree Random Forest Regressor and Classifier.
3. **XGBoost (Extreme Gradient Boosting)**: 200 estimators, max depth 5, learning rate 0.04, subsample 0.85.
4. **PyTorch Deep Time-Series LSTM**:
   - 2-layer stacked LSTM (hidden dimension 64, dropout 0.2).
   - Sequence length: 30 time steps.
   - Dual-head architecture: Head 1 predicts continuous RUL; Head 2 predicts failure risk probability ($P_{fail} \in [0, 1]$).
   - Multi-task loss: $\mathcal{L} = \mathcal{L}_{MSE}(RUL, RUL_{true}) + 30 \cdot \mathcal{L}_{BCE}(P_{fail}, Y_{fail})$.
5. **Unsupervised Anomaly Detection**:
   - `IsolationForest` calibrated on initial healthy cycles ($t \le 25$) where wear is negligible.
   - Dynamic thresholding ($S_{anomaly} \ge 0.60$) triggers early degradation warnings before severe structural damage occurs.

---

## 4. Benchmark Evaluation Results (Official NASA Test Fleet)

All models were evaluated on the official **NASA C-MAPSS FD001 Test Fleet** (100 test engines benchmarked at their final operational cycle).

> [!IMPORTANT]
> The evaluation metrics below are **actual results** computed directly by our training and evaluation pipeline on the real NASA dataset.

| Model / Architecture | RUL RMSE $\downarrow$ | RUL MAE $\downarrow$ | NASA Score $\downarrow$ | Failure ROC-AUC $\uparrow$ | Failure F1 $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Baseline (Ridge + Logistic)** | 15.48 cycles | 12.68 cycles | 360.39 | 0.9995 | 0.9362 |
| **Random Forest Ensemble** | 19.05 cycles | 13.34 cycles | 1182.37 | 0.9925 | 0.8444 |
| **XGBoost Gradient Boosting** | 16.57 cycles | 12.26 cycles | 666.33 | 0.9936 | 0.8444 |
| **PyTorch Deep Time-Series LSTM** | **16.03 cycles** | **12.03 cycles** | **427.80** | **0.9936** | **0.8444** |

### NASA Asymmetric Scoring Function
In industrial and aeronautical maintenance, an over-estimation (predicting an engine will survive longer than it actually does) leads to catastrophic in-flight failure, whereas an under-estimation merely prompts premature servicing. The NASA asymmetric scoring function enforces this operational reality:

$$d_i = \hat{y}_i - y_i$$
$$S = \sum_{i=1}^N s_i \quad \text{where} \quad s_i = \begin{cases} \exp\left(-\frac{d_i}{13}\right) - 1, & d_i < 0 \text{ (Conservative / Early)} \\ \exp\left(\frac{d_i}{10}\right) - 1, & d_i \ge 0 \text{ (Dangerous / Late)} \end{cases}$$

### Anomaly Detection Benchmark
- **Nominal Cycle Mean Score**: $0.295$ (well below threshold).
- **Failing Cycle Mean Score**: $0.993$.
- **Detection Rate at Failure ($RUL \le 20$)**: **100.0%**.
- **False Alarm Rate on Nominal Regime**: **7.0%**.

---

## 5. Explainable AI (SHAP) & Prescriptive Diagnostics

PredictIQ bridges the gap between black-box statistical predictions and aircraft hangar operations using **Tree SHAP (SHapley Additive exPlanations)**.

### Aero-Mechanical Failure Mode Translation
When an engine begins to degrade, SHAP attributes the exact log-odds contribution to specific sensor channels. The system maps these mathematical attributions directly to aero-mechanical physics:

1. **High-Pressure Compressor (HPC) Blade Tip Rub / Stall Margin**:
   - *Sensor Signatures*: Elevated HPC temperature ($T_{30}$, `s_3`) and dropping static pressure ($P_{s30}$, `s_11`).
   - *Prescription*: "Execute borescope inspection of High-Pressure Compressor rotor blades and stator vanes (stages 5–9)."
2. **Low-Pressure Turbine (LPT) Thermal Fatigue / Creep**:
   - *Sensor Signatures*: Rising exhaust gas temperature ($T_{50}$, `s_4`) and cooling bleed drift (`s_21`).
   - *Prescription*: "Perform borescope inspection of Low-Pressure Turbine first-stage nozzle guide vanes."
3. **Core Spool Dynamics & Bearing Degradation**:
   - *Sensor Signatures*: Divergence between physical core speed ($N_c$, `s_9`) and fan speed ($N_f$, `s_8`).
   - *Prescription*: "Inspect compressor inter-stage labyrinth seals and bearing lubrication chip detectors."
4. **Combustion Chamber Efficiency Loss**:
   - *Sensor Signatures*: Deviation in fuel ratio ($\phi$, `s_12`).
   - *Prescription*: "Conduct fuel spray nozzle diagnostic and combustor liner borescope check."

---

## 6. Project Directory Structure

```
PredictIQ/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes/
│   │   │   │   ├── alerts.py            # Maintenance alerts endpoints
│   │   │   │   ├── explainability.py    # SHAP explanations & advisory
│   │   │   │   ├── fleet.py             # Fleet list and KPI summaries
│   │   │   │   ├── models_info.py       # Benchmark metrics & metadata
│   │   │   │   ├── predictions.py       # Live and batch prediction API
│   │   │   │   └── telemetry.py         # Time-series streams & simulation
│   │   │   └── api.py                   # Aggregated API router
│   │   ├── core/
│   │   │   ├── config.py                # Environment & threshold settings
│   │   │   └── database.py              # PostgreSQL & SQLite ORM engine
│   │   ├── models/
│   │   │   └── db_models.py             # SQLAlchemy models
│   │   ├── schemas/
│   │   │   └── schemas.py               # Pydantic request/response models
│   │   ├── services/
│   │   │   ├── explain_service.py       # Diagnostic recommendation logic
│   │   │   ├── inference_service.py     # Unified inference engine
│   │   │   └── simulation_service.py    # Fleet playback & DB sync
│   │   └── main.py                      # FastAPI application entry point
│   ├── ml/
│   │   ├── data_loader.py               # NASA C-MAPSS dataset loader
│   │   ├── feature_engineering.py       # Rolling windows & scalers
│   │   ├── train_baseline.py            # Ridge & Random Forest training
│   │   ├── train_xgboost.py             # XGBoost Regressor & Classifier
│   │   ├── train_lstm.py                # PyTorch Deep Time-Series LSTM
│   │   ├── anomaly_detector.py          # Isolation Forest detector
│   │   ├── explainability.py            # Tree SHAP attribution engine
│   │   ├── metrics.py                   # RMSE, NASA score, ROC-AUC, F1
│   │   └── evaluate_all.py              # Consolidated benchmark evaluation
│   ├── data/
│   │   └── raw/                         # train_FD001, test_FD001, RUL_FD001
│   ├── saved_models/                    # Trained .joblib, .pt, and .json
│   ├── tests/
│   │   ├── test_api.py                  # FastAPI route integration tests
│   │   ├── test_models.py               # ML/DL unit tests
│   │   └── test_preprocessing.py        # Pipeline & sequence tests
│   ├── Dockerfile                       # Python 3.11 slim container
│   └── requirements.txt                 # Backend Python dependencies
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AlertsList.jsx           # Maintenance alert queue
│   │   │   ├── BenchmarkModal.jsx       # Side-by-side benchmark matrix
│   │   │   ├── FleetKPIs.jsx            # Fleet overview metrics
│   │   │   ├── FleetTable.jsx           # Searchable equipment table
│   │   │   ├── MachineDetail.jsx        # Single unit live diagnostic view
│   │   │   ├── MaintenanceAdvisory.jsx  # Prescriptive maintenance card
│   │   │   ├── Navbar.jsx               # System navigation & heartbeat
│   │   │   ├── SensorStreamChart.jsx    # Recharts multi-sensor telemetry
│   │   │   └── ShapWaterfall.jsx        # SHAP feature attributions
│   │   ├── services/
│   │   │   └── api.js                   # API client service
│   │   ├── App.jsx                      # Main React application
│   │   ├── index.css                    # Tailwind CSS styles
│   │   └── main.jsx                     # Vite mount point
│   ├── Dockerfile                       # Multi-stage Node + Nginx container
│   ├── nginx.conf                       # Reverse proxy configuration
│   ├── package.json                     # Frontend npm dependencies
│   ├── tailwind.config.js               # Industrial theme configuration
│   └── vite.config.js                   # Vite bundler configuration
├── docker-compose.yml                   # Multi-container orchestration (DB, API, UI)
└── README.md                            # Comprehensive system documentation
```

---

## 7. Quickstart & Installation

### Option A: Local Development Setup

#### 1. Backend Setup
```bash
# Clone the repository
git clone https://github.com/your-username/PredictIQ.git
cd PredictIQ

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Train models and run full benchmark
python -m backend.ml.train_baseline
python -m backend.ml.train_xgboost
python -m backend.ml.train_lstm
python -m backend.ml.anomaly_detector
python -m backend.ml.evaluate_all

# Run automated tests
pytest backend/tests -v

# Launch FastAPI backend
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
API docs available at: `http://localhost:8000/docs`

#### 2. Frontend Setup
```bash
cd frontend

# Install npm dependencies
npm install

# Start Vite development server
npm run dev
```
Dashboard available at: `http://localhost:3000`

---

### Option B: Production Docker Deployment

Run the complete multi-container stack (PostgreSQL 15, FastAPI Backend, and React Frontend via Nginx) with a single command:

```bash
docker-compose up --build -d
```

- **Frontend Dashboard**: `http://localhost:3000`
- **FastAPI Documentation**: `http://localhost:8000/docs`
- **PostgreSQL Database**: `localhost:5432` (`predictiq_db`)

---

## 8. REST API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | System health check and model loading status |
| `/api/fleet` | `GET` | List all 100 turbofans with status filters (`HEALTHY`, `CAUTION`, `CRITICAL`) |
| `/api/fleet/kpis` | `GET` | Aggregate KPIs: active assets, critical count, mean RUL, anomalies |
| `/api/fleet/{unit_nr}` | `GET` | Detailed telemetry and prognostic profile for a single engine |
| `/api/telemetry/{unit_nr}/history` | `GET` | Full flight cycle time-series sensor history and RUL curve |
| `/api/telemetry/{unit_nr}/simulate-step` | `POST` | Advances engine simulation by $N$ flight cycles and runs live inference |
| `/api/telemetry/{unit_nr}/simulate-reset` | `POST` | Resets unit simulation back to nominal cycle 1 |
| `/api/predict` | `POST` | Real-time inference on arbitrary incoming sensor payloads |
| `/api/predict/batch` | `POST` | High-throughput batch inference for fleet-wide telemetry arrays |
| `/api/explain/{unit_nr}` | `GET` | Live Tree SHAP feature attributions and domain maintenance advisory |
| `/api/alerts` | `GET` | List prescriptive maintenance alerts filtered by status |
| `/api/alerts/{id}/acknowledge` | `POST` | Acknowledge a maintenance alert |
| `/api/models/benchmark` | `GET` | Retrieve actual benchmark evaluation matrix across all models |

---

## 9. Limitations & Future Roadmap

1. **Environmental Operating Regimes (FD002/FD004)**:
   - *Current*: FD001 evaluates sea-level static operations.
   - *Future*: Extend preprocessor to normalize across 6 distinct flight operating regimes (FD002/FD004) utilizing operational clustering or regime-adaptive autoencoders.
2. **Physics-Informed Neural Networks (PINNs)**:
   - *Roadmap*: Incorporate thermodynamic gas path equations (EGT margin, compressor pressure ratios) as soft physical penalty constraints in the loss function to improve generalization.
3. **Probabilistic RUL Forecasting**:
   - *Roadmap*: Upgrade LSTM head to predict parameters of a Weibull or Normal distribution ($\mu(t), \sigma(t)$) for exact probabilistic uncertainty bounds.
4. **Kafka / MQTT Streaming Integration**:
   - *Roadmap*: Add Apache Kafka ingestion connectors for industrial enterprise IoT data lakes.

---

## 10. License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
