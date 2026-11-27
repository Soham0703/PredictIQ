"""
Explainable AI (SHAP) and Industrial Maintenance Diagnostic Engine
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import joblib
import numpy as np
import shap
from typing import Dict, List, Any, Optional

from backend.ml.data_loader import SENSOR_METADATA, ACTIVE_SENSORS
from backend.ml.feature_engineering import CMAPSSPreprocessor


class PredictIQExplainer:
    """
    SHAP-based Explainer utilizing TreeExplainer on trained XGBoost models.
    Maps high-dimensional mathematical SHAP attributions into domain-specific
    aero-mechanical diagnostic insights.
    """
    def __init__(self, models_dir: str = 'backend/saved_models'):
        self.models_dir = models_dir
        self.preprocessor = CMAPSSPreprocessor.load(os.path.join(models_dir, 'preprocessor.joblib'))
        self.xgb_clf = joblib.load(os.path.join(models_dir, 'xgboost_classifier.joblib'))
        self.xgb_reg = joblib.load(os.path.join(models_dir, 'xgboost_regressor.joblib'))
        
        # Initialize Fast TreeExplainer for Failure Classifier
        self.clf_explainer = shap.TreeExplainer(self.xgb_clf)
        self.reg_explainer = shap.TreeExplainer(self.xgb_reg)
        self.feature_names = self.preprocessor.feature_columns

    def _get_sensor_display_name(self, feature_name: str) -> str:
        """Translates raw engineered feature strings into human-readable engineering names."""
        for s_id in ACTIVE_SENSORS:
            if feature_name.startswith(s_id):
                meta = SENSOR_METADATA.get(s_id, {})
                base_name = meta.get('name', s_id)
                suffix = feature_name[len(s_id):]
                if 'mean' in suffix:
                    return f"{base_name} (Smoothed)"
                elif 'std' in suffix:
                    return f"{base_name} (Jitter/Variance)"
                elif 'diff' in suffix:
                    return f"{base_name} (Rate of Drift)"
                elif 'min' in suffix:
                    return f"{base_name} (Min Excursion)"
                elif 'max' in suffix:
                    return f"{base_name} (Peak Excursion)"
                return base_name

        if 'setting_1' in feature_name:
            return "Operating Altitude/Mach (Setting 1)"
        if 'setting_2' in feature_name:
            return "Throttle Resolver Angle (Setting 2)"
        return feature_name

    def explain_instance(self, X_scaled_row: np.ndarray, top_k: int = 8) -> Dict[str, Any]:
        """
        Computes SHAP values for a single engine state reading vector (1D array of shape [n_features]).
        Returns top drivers, directional impacts, aggregated sensor contributions,
        and diagnostic recommendations.
        """
        if X_scaled_row.ndim == 1:
            X_scaled_row = X_scaled_row.reshape(1, -1)

        # Failure Risk Explanations (Log-odds scale)
        clf_shap_vals = self.clf_explainer.shap_values(X_scaled_row)[0]
        base_risk = float(self.clf_explainer.expected_value)
        predicted_risk = float(self.xgb_clf.predict_proba(X_scaled_row)[0, 1])

        # RUL Explanations (Cycles scale)
        reg_shap_vals = self.reg_explainer.shap_values(X_scaled_row)[0]
        base_rul = float(self.reg_explainer.expected_value)
        predicted_rul = float(np.clip(self.xgb_reg.predict(X_scaled_row)[0], 0, 125))

        # Sort features by absolute contribution to failure risk
        abs_shap = np.abs(clf_shap_vals)
        top_indices = np.argsort(abs_shap)[::-1][:top_k]

        feature_explanations = []
        sensor_agg: Dict[str, float] = {}

        for idx in top_indices:
            feat_name = self.feature_names[idx]
            shap_val = float(clf_shap_vals[idx])
            feat_val = float(X_scaled_row[0, idx])
            
            # Direction: positive SHAP increases failure probability
            direction = "RISK_INCREASING" if shap_val > 0 else "RISK_DECREASING"
            display_name = self._get_sensor_display_name(feat_name)

            feature_explanations.append({
                'feature_id': feat_name,
                'display_name': display_name,
                'shap_value': round(shap_val, 4),
                'normalized_value': round(feat_val, 3),
                'impact': direction
            })

            # Identify sensor root id for aggregation
            root_sensor = None
            for s_id in ACTIVE_SENSORS:
                if feat_name.startswith(s_id):
                    root_sensor = s_id
                    break
            if root_sensor:
                meta = SENSOR_METADATA.get(root_sensor, {})
                s_name = meta.get('name', root_sensor)
                sensor_agg[s_name] = round(sensor_agg.get(s_name, 0.0) + abs(shap_val), 4)

        # Sort aggregated sensors
        sorted_sensor_agg = [
            {'sensor': k, 'total_impact': v}
            for k, v in sorted(sensor_agg.items(), key=lambda x: x[1], reverse=True)
        ]

        # Generate Maintenance Advisory
        advisory = self._generate_advisory(predicted_rul, predicted_risk, feature_explanations)

        return {
            'predicted_rul': round(predicted_rul, 1),
            'base_rul': round(base_rul, 1),
            'predicted_failure_probability': round(predicted_risk, 4),
            'base_failure_probability': round(1.0 / (1.0 + np.exp(-base_risk)), 4),
            'top_features': feature_explanations,
            'sensor_subsystem_impacts': sorted_sensor_agg,
            'diagnostic_advisory': advisory
        }

    def _generate_advisory(self, rul: float, fail_prob: float, top_features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Translates top SHAP drivers and risk levels into aeronautical maintenance actions."""
        # Risk level determination
        if fail_prob >= 0.70 or rul <= 15:
            severity = "CRITICAL"
            urgency = "IMMEDIATE GROUNDING & SHOP VISIT (Next 1-5 Cycles)"
        elif fail_prob >= 0.40 or rul <= 35:
            severity = "WARNING"
            urgency = "SCHEDULED HANGAR INSPECTION (Within 10-15 Cycles)"
        elif fail_prob >= 0.20 or rul <= 65:
            severity = "CAUTION"
            urgency = "ENHANCED MONITORING (Line Maintenance A-Check)"
        else:
            severity = "NORMAL"
            urgency = "STANDARD FLIGHT CYCLE SCHEDULE"

        # Diagnostic findings based on dominant features
        findings = []
        actions = []
        primary_subsystem = "Nominal System"

        for feat in top_features[:3]:
            f_id = feat['feature_id']
            if 's_4' in f_id:
                findings.append("Elevated LPT exhaust gas temperature (T50) indicates thermal stress and turbine vane erosion.")
                actions.append("Perform borescope inspection of Low-Pressure Turbine first-stage nozzle guide vanes.")
                primary_subsystem = "Low-Pressure Turbine (LPT)"
            elif 's_11' in f_id or 's_3' in f_id or 's_7' in f_id:
                findings.append("Compressor static pressure (Ps30) drop and elevated HPC exit temperature (T30) indicate aerodynamic stall margin degradation.")
                actions.append("Execute borescope inspection of High-Pressure Compressor rotor blades and stator vanes (stages 5-9).")
                primary_subsystem = "High-Pressure Compressor (HPC)"
            elif 's_9' in f_id or 's_14' in f_id:
                findings.append("Core spool physical/corrected speed drift suggests increased parasitic drag or seal wear.")
                actions.append("Inspect compressor inter-stage labyrinth seals and bearing lubrication chip detectors.")
                primary_subsystem = "Core Spool & Bearings"
            elif 's_12' in f_id:
                findings.append("Fuel-flow-to-static-pressure ratio (phi) deviation indicates combustion efficiency loss.")
                actions.append("Conduct fuel spray nozzle diagnostic and combustor liner borescope check.")
                primary_subsystem = "Combustion System"
            elif 's_15' in f_id or 's_8' in f_id:
                findings.append("Bypass ratio (BPR) and fan speed variation indicate secondary air pathway mismatch.")
                actions.append("Inspect fan blade leading edges and bypass duct acoustic panels.")
                primary_subsystem = "Fan & Bypass Duct"

        if severity == "NORMAL" or len(findings) == 0:
            findings = ["All measured engine telemetry parameters are tracking within nominal operating bounds."]
            actions = ["Maintain standard flight cycle operation. Continue automated telemetry streaming."]
            primary_subsystem = "Propulsion Fleet Nominal"

        return {
            'severity': severity,
            'urgency': urgency,
            'primary_subsystem': primary_subsystem,
            'findings': findings,
            'recommended_actions': actions
        }
