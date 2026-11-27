import React from 'react';
import { HelpCircle, TrendingUp, TrendingDown, Layers } from 'lucide-react';

export default function ShapWaterfall({ explanation, isLoading }) {
  if (isLoading) {
    return (
      <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-5 shadow-md flex items-center justify-center h-72 text-slate-500 text-xs">
        Computing SHAP Shapley values and feature attributions...
      </div>
    );
  }

  if (!explanation) {
    return (
      <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-5 shadow-md text-slate-500 text-xs">
        Select a machine unit to inspect Explainable AI breakdown.
      </div>
    );
  }

  const { top_features = [], sensor_subsystem_impacts = [], base_failure_probability, predicted_failure_probability } = explanation;

  return (
    <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 sm:p-5 shadow-md space-y-4">
      {/* Component Header */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-800">
        <div className="flex items-center space-x-2">
          <Layers className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-bold text-white font-mono">Explainable AI (Tree SHAP Attributions)</h3>
        </div>
        <div className="text-xs text-slate-400 font-mono">
          Baseline Risk: <span className="text-slate-200">{(base_failure_probability * 100).toFixed(1)}%</span> &rarr; Model Output:{' '}
          <span className="text-cyan-400 font-bold">{(predicted_failure_probability * 100).toFixed(1)}%</span>
        </div>
      </div>

      {/* Grid: Top Features & Subsystem Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Top Contributing Features (SHAP values) */}
        <div className="lg:col-span-2 space-y-2.5">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
            Sensor Features Driving Failure Probability
          </p>

          <div className="space-y-2">
            {top_features.map((feat, idx) => {
              const isPositive = feat.impact === 'RISK_INCREASING';
              const maxVal = Math.max(...top_features.map((f) => Math.abs(f.shap_value)), 0.01);
              const barWidth = Math.min(100, Math.round((Math.abs(feat.shap_value) / maxVal) * 100));

              return (
                <div key={idx} className="bg-slate-900/60 p-2.5 rounded-lg border border-slate-800/80">
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <span className="font-medium text-slate-200 truncate pr-2" title={feat.display_name}>
                      {feat.display_name}
                    </span>
                    <div className="flex items-center space-x-2 font-mono shrink-0">
                      <span className="text-[11px] text-slate-400">val: {feat.normalized_value}</span>
                      <span
                        className={`font-bold flex items-center ${
                          isPositive ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {isPositive ? <TrendingUp className="w-3.5 h-3.5 mr-0.5" /> : <TrendingDown className="w-3.5 h-3.5 mr-0.5" />}
                        {isPositive ? `+${feat.shap_value}` : feat.shap_value}
                      </span>
                    </div>
                  </div>

                  {/* Horizontal Bar */}
                  <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden flex">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        isPositive ? 'bg-gradient-to-r from-rose-600 to-rose-400' : 'bg-gradient-to-r from-emerald-600 to-emerald-400'
                      }`}
                      style={{ width: `${barWidth}%` }}
                    ></div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Subsystem Impact Distribution */}
        <div className="space-y-3">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono">
            Subsystem Impact Share
          </p>

          <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800/80 space-y-3">
            {sensor_subsystem_impacts.map((sub, idx) => (
              <div key={idx} className="space-y-1">
                <div className="flex justify-between text-xs font-medium">
                  <span className="text-slate-300 truncate pr-1">{sub.sensor}</span>
                  <span className="font-mono text-cyan-300 shrink-0">{sub.total_impact}</span>
                </div>
                <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                  <div
                    className="bg-cyan-500 h-full rounded-full"
                    style={{
                      width: `${Math.min(
                        100,
                        (sub.total_impact / (sensor_subsystem_impacts[0]?.total_impact || 1)) * 100
                      )}%`
                    }}
                  ></div>
                </div>
              </div>
            ))}
          </div>

          <div className="p-3 bg-cyan-950/30 border border-cyan-800/40 rounded-lg text-xs text-cyan-200">
            <span className="font-semibold block mb-0.5">SHAP Interpretation:</span>
            Features with positive attribution (red) represent abnormal thermodynamic excursions accelerating turbine degradation.
          </div>
        </div>
      </div>
    </div>
  );
}
