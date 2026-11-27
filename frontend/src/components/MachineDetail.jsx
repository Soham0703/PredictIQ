import React, { useState, useEffect, useRef } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  FastForward,
  Clock,
  ShieldAlert,
  Heart,
  Radar,
  AlertTriangle,
  ChevronLeft
} from 'lucide-react';
import SensorStreamChart from './SensorStreamChart';
import ShapWaterfall from './ShapWaterfall';
import MaintenanceAdvisory from './MaintenanceAdvisory';
import { advanceSimulation, resetSimulation, fetchExplanation, fetchUnitHistory } from '../services/api';

export default function MachineDetail({ unit, onBack, onUpdateUnit }) {
  const [isPlaying, setIsPlaying] = useState(false);
  const [playSpeed, setPlaySpeed] = useState(1500); // ms per step
  const [historyData, setHistoryData] = useState([]);
  const [explanation, setExplanation] = useState(null);
  const [loadingExplanation, setLoadingExplanation] = useState(false);
  const [isAdvancing, setIsAdvancing] = useState(false);

  const timerRef = useRef(null);

  // Load initial unit history & explanation
  useEffect(() => {
    if (!unit) return;
    loadHistoryAndExplanation(unit.unit_nr);

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [unit?.unit_nr]);

  // Simulation Play/Pause Loop
  useEffect(() => {
    if (isPlaying) {
      timerRef.current = setInterval(() => {
        handleStep(1);
      }, playSpeed);
    } else {
      if (timerRef.current) clearInterval(timerRef.current);
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, playSpeed, unit?.unit_nr, unit?.current_cycle]);

  const loadHistoryAndExplanation = async (unitNr) => {
    try {
      const hist = await fetchUnitHistory(unitNr);
      setHistoryData(hist.history || []);

      setLoadingExplanation(true);
      const expl = await fetchExplanation(unitNr);
      setExplanation(expl);
    } catch (e) {
      console.error('Error loading history or explanation:', e);
    } finally {
      setLoadingExplanation(false);
    }
  };

  const handleStep = async (steps = 1) => {
    if (!unit || isAdvancing) return;
    setIsAdvancing(true);
    try {
      const res = await advanceSimulation(unit.unit_nr, steps);
      
      // Update local history
      const newHistoryItem = {
        time_cycle: res.current_cycle,
        setting_1: res.telemetry.setting_1,
        setting_2: res.telemetry.setting_2,
        ground_truth_rul: res.prediction.predicted_rul,
        ground_truth_health: res.prediction.health_score,
        sensors: res.telemetry.sensors
      };
      setHistoryData((prev) => [...prev, newHistoryItem]);

      // Inform parent fleet
      if (onUpdateUnit) {
        onUpdateUnit(unit.unit_nr, {
          current_cycle: res.current_cycle,
          current_rul: res.prediction.predicted_rul,
          failure_probability: res.prediction.failure_probability,
          health_score: res.prediction.health_score,
          anomaly_score: res.prediction.anomaly_score,
          status: res.prediction.status
        });
      }

      // If at end of trajectory, stop playback
      if (res.is_at_end_of_trajectory) {
        setIsPlaying(false);
      }

      // Update SHAP explanation every 2 cycles or if critical
      if (res.current_cycle % 2 === 0 || res.prediction.status === 'CRITICAL') {
        const expl = await fetchExplanation(unit.unit_nr);
        setExplanation(expl);
      }
    } catch (e) {
      console.error('Error advancing simulation:', e);
      setIsPlaying(false);
    } finally {
      setIsAdvancing(false);
    }
  };

  const handleReset = async () => {
    if (!unit) return;
    setIsPlaying(false);
    try {
      const res = await resetSimulation(unit.unit_nr);
      await loadHistoryAndExplanation(unit.unit_nr);
      if (onUpdateUnit) {
        onUpdateUnit(unit.unit_nr, {
          current_cycle: 1,
          current_rul: res.prediction.predicted_rul,
          failure_probability: res.prediction.failure_probability,
          health_score: res.prediction.health_score,
          anomaly_score: res.prediction.anomaly_score,
          status: res.prediction.status
        });
      }
    } catch (e) {
      console.error('Error resetting simulation:', e);
    }
  };

  if (!unit) return null;

  return (
    <div className="space-y-5">
      {/* Back button & Engine Detail Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-2 border-b border-slate-800 gap-3">
        <div className="flex items-center space-x-3">
          <button
            onClick={onBack}
            className="p-2 bg-slate-800/80 hover:bg-slate-700 text-slate-300 rounded-lg transition"
            title="Return to fleet overview"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <div>
            <div className="flex items-center space-x-2">
              <h2 className="text-xl font-bold font-mono text-white">
                Turbofan #{unit.unit_nr.toString().padStart(3, '0')}
              </h2>
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                  unit.status === 'CRITICAL'
                    ? 'bg-rose-950/80 text-rose-300 border border-rose-800'
                    : unit.status === 'CAUTION'
                    ? 'bg-amber-950/80 text-amber-300 border border-amber-800'
                    : 'bg-emerald-950/80 text-emerald-300 border border-emerald-800'
                }`}
              >
                {unit.status}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              {unit.subsystem} | Flight Cycle <span className="font-mono text-cyan-300 font-bold">{unit.current_cycle}</span> of {unit.max_known_cycle}
            </p>
          </div>
        </div>

        {/* Live Simulation Controls Bar */}
        <div className="flex items-center space-x-2 bg-slate-900/90 border border-slate-800 p-1.5 rounded-xl">
          <button
            onClick={() => setIsPlaying(!isPlaying)}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
              isPlaying
                ? 'bg-amber-600 hover:bg-amber-500 text-white'
                : 'bg-cyan-600 hover:bg-cyan-500 text-white'
            }`}
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'Pause Stream' : 'Live Stream'}</span>
          </button>

          <button
            onClick={() => handleStep(1)}
            disabled={isPlaying || isAdvancing}
            className="flex items-center space-x-1 px-2.5 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-medium rounded-lg transition"
          >
            <span>+1c</span>
          </button>

          <button
            onClick={() => handleStep(5)}
            disabled={isPlaying || isAdvancing}
            className="flex items-center space-x-1 px-2.5 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-medium rounded-lg transition"
          >
            <FastForward className="w-3.5 h-3.5" />
            <span>+5c</span>
          </button>

          <button
            onClick={handleReset}
            disabled={isPlaying}
            className="p-1.5 bg-slate-800/80 hover:bg-slate-700 text-slate-400 hover:text-slate-200 rounded-lg transition"
            title="Reset to cycle 1"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          <select
            value={playSpeed}
            onChange={(e) => setPlaySpeed(Number(e.target.value))}
            className="bg-slate-800 text-slate-300 text-xs rounded-lg px-2 py-1.5 border border-slate-700 focus:outline-none"
          >
            <option value={2000}>0.5x</option>
            <option value={1200}>1x</option>
            <option value={600}>2x</option>
          </select>
        </div>
      </div>

      {/* 4 Prognostics Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Remaining Useful Life (RUL) Card */}
        <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
              Remaining Useful Life
            </span>
            <Clock className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="flex items-baseline space-x-2">
            <span
              className={`text-3xl font-bold font-mono tracking-tight ${
                unit.current_rul <= 25
                  ? 'text-rose-400'
                  : unit.current_rul <= 50
                  ? 'text-amber-400'
                  : 'text-cyan-300'
              }`}
            >
              {unit.current_rul}
            </span>
            <span className="text-sm text-slate-400 font-mono">cycles</span>
          </div>
          <p className="text-[11px] text-slate-500 font-mono mt-1">
            95% CI: [{Math.max(0, Math.round(unit.current_rul - 31.4))}, {Math.min(125, Math.round(unit.current_rul + 31.4))}] cycles
          </p>
        </div>

        {/* Failure Probability Card */}
        <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
              Failure Risk (&le;30c)
            </span>
            <ShieldAlert className="w-4 h-4 text-rose-400" />
          </div>
          <div className="flex items-baseline space-x-2">
            <span
              className={`text-3xl font-bold font-mono tracking-tight ${
                unit.failure_probability > 0.6
                  ? 'text-rose-400'
                  : unit.failure_probability > 0.25
                  ? 'text-amber-400'
                  : 'text-emerald-400'
              }`}
            >
              {(unit.failure_probability * 100).toFixed(1)}%
            </span>
            <span className="text-xs text-slate-400">risk</span>
          </div>
          <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mt-2">
            <div
              className={`h-full rounded-full ${
                unit.failure_probability > 0.6
                  ? 'bg-rose-500'
                  : unit.failure_probability > 0.25
                  ? 'bg-amber-500'
                  : 'bg-emerald-500'
              }`}
              style={{ width: `${Math.min(100, unit.failure_probability * 100)}%` }}
            ></div>
          </div>
        </div>

        {/* Machine Health Score Card */}
        <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
              Equipment Health Index
            </span>
            <Heart className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="flex items-baseline space-x-2">
            <span
              className={`text-3xl font-bold font-mono tracking-tight ${
                unit.health_score > 70
                  ? 'text-emerald-400'
                  : unit.health_score > 40
                  ? 'text-amber-400'
                  : 'text-rose-400'
              }`}
            >
              {Math.round(unit.health_score)}%
            </span>
            <span className="text-xs text-slate-400">vitality</span>
          </div>
          <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mt-2">
            <div
              className={`h-full rounded-full ${
                unit.health_score > 70
                  ? 'bg-emerald-500'
                  : unit.health_score > 40
                  ? 'bg-amber-500'
                  : 'bg-rose-500'
              }`}
              style={{ width: `${unit.health_score}%` }}
            ></div>
          </div>
        </div>

        {/* Anomaly Detection Card */}
        <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
              Telemetry Anomaly Score
            </span>
            <Radar className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="flex items-baseline space-x-2">
            <span
              className={`text-3xl font-bold font-mono tracking-tight ${
                unit.anomaly_score >= 0.60
                  ? 'text-rose-400'
                  : unit.anomaly_score >= 0.40
                  ? 'text-amber-400'
                  : 'text-cyan-300'
              }`}
            >
              {(unit.anomaly_score * 100).toFixed(0)}
            </span>
            <span className="text-xs text-slate-400 font-mono">/ 100</span>
          </div>
          <p className="text-[11px] font-mono mt-1">
            Status:{' '}
            <span
              className={
                unit.anomaly_score >= 0.60 ? 'text-rose-400 font-bold' : 'text-emerald-400 font-semibold'
              }
            >
              {unit.anomaly_score >= 0.60 ? 'OUTLIER DETECTED' : 'NOMINAL REGIME'}
            </span>
          </p>
        </div>
      </div>

      {/* Interactive Time Series Chart */}
      <SensorStreamChart historyData={historyData} currentCycle={unit.current_cycle} />

      {/* SHAP Waterfall Explainability View */}
      <ShapWaterfall explanation={explanation} isLoading={loadingExplanation} />

      {/* Prescriptive Maintenance Advisory */}
      <MaintenanceAdvisory advisory={explanation?.diagnostic_advisory} unitNr={unit.unit_nr} />
    </div>
  );
}
