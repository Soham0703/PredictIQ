import React from 'react';
import { X, Award, CheckCircle2, TrendingUp, BarChart2 } from 'lucide-react';

export default function BenchmarkModal({ isOpen, onClose, benchmarkData }) {
  if (!isOpen || !benchmarkData) return null;

  const { comparison = {}, anomaly_detection = {} } = benchmarkData;

  const models = [
    { key: 'linear_baseline', ...comparison.linear_baseline },
    { key: 'random_forest', ...comparison.random_forest },
    { key: 'xgboost', ...comparison.xgboost },
    { key: 'lstm', ...comparison.lstm }
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-[#0f172a] border border-slate-700 rounded-2xl w-full max-w-4xl max-h-[90vh] overflow-y-auto shadow-2xl p-5 sm:p-6 space-y-5">
        {/* Modal Header */}
        <div className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-cyan-950 border border-cyan-800 rounded-lg text-cyan-400">
              <Award className="w-6 h-6" />
            </div>
            <div>
              <h2 className="text-lg sm:text-xl font-bold text-white font-mono">
                PredictIQ Model Benchmark Comparison
              </h2>
              <p className="text-xs text-slate-400">
                Official NASA C-MAPSS FD001 Turbofan Test Set Evaluation (100 Test Engines)
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Benchmark Matrix Table */}
        <div className="overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#0b101f] text-slate-400 font-mono text-[11px] uppercase border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Algorithm / Architecture</th>
                <th className="py-3 px-4">RUL RMSE &darr;</th>
                <th className="py-3 px-4">RUL MAE &darr;</th>
                <th className="py-3 px-4">NASA Score &darr;</th>
                <th className="py-3 px-4">Failure ROC-AUC &uarr;</th>
                <th className="py-3 px-4">Failure F1 &uarr;</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {models.map((m) => {
                const isBestRul = m.key === 'lstm' || m.key === 'linear_baseline';
                return (
                  <tr key={m.key} className={m.key === 'lstm' ? 'bg-cyan-950/20 font-semibold' : 'hover:bg-slate-800/30'}>
                    <td className="py-3 px-4 text-slate-200">
                      <div className="flex items-center space-x-2">
                        {m.key === 'lstm' && <span className="w-2 h-2 rounded-full bg-cyan-400"></span>}
                        {m.key === 'xgboost' && <span className="w-2 h-2 rounded-full bg-emerald-400"></span>}
                        <span className="text-white">{m.name}</span>
                      </div>
                    </td>
                    <td className="py-3 px-4 font-bold">
                      <span className={m.rul_rmse <= 16.5 ? 'text-emerald-400' : 'text-slate-300'}>
                        {m.rul_rmse} c
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      <span className={m.rul_mae <= 12.3 ? 'text-emerald-400' : 'text-slate-300'}>
                        {m.rul_mae} c
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      <span className={m.nasa_score <= 500 ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                        {m.nasa_score}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-cyan-300">{m.failure_roc_auc}</td>
                    <td className="py-3 px-4 text-cyan-300">{m.failure_f1}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Methodology & NASA Scoring Explanation */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="p-4 bg-slate-900/60 border border-slate-800 rounded-xl space-y-2">
            <h4 className="font-semibold text-slate-200 font-mono flex items-center">
              <TrendingUp className="w-4 h-4 text-cyan-400 mr-1.5" />
              NASA Asymmetric Scoring Function
            </h4>
            <p className="text-slate-400 leading-relaxed">
              Standard RMSE treats early and late predictions equally. In aviation operations, a late prediction ($d &ge; 0$) can cause catastrophic in-flight failure, whereas early predictions ($d &lt; 0$) merely cause premature maintenance.
            </p>
            <p className="font-mono text-[11px] text-cyan-300 bg-slate-950 p-2 rounded border border-slate-800">
              S = &sum; [exp(-d/13) - 1] for d &lt; 0 + &sum; [exp(d/10) - 1] for d &ge; 0
            </p>
          </div>

          <div className="p-4 bg-slate-900/60 border border-slate-800 rounded-xl space-y-2">
            <h4 className="font-semibold text-slate-200 font-mono flex items-center">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 mr-1.5" />
              Model Insights
            </h4>
            <ul className="space-y-1.5 text-slate-400">
              <li>
                <strong className="text-white">PyTorch LSTM:</strong> Effectively models sequential temporal degradation dynamics over sliding 30-cycle observation windows, achieving lowest MAE.
              </li>
              <li>
                <strong className="text-white">XGBoost:</strong> Excels at tabular rolling statistics (rolling std/mean) and delivers ultra-fast real-time inference with native SHAP tree interpretability.
              </li>
              <li>
                <strong className="text-white">Isolation Forest:</strong> Provides unsupervised anomaly detection on nominal flight envelopes with 100% anomaly alert trigger prior to failure.
              </li>
            </ul>
          </div>
        </div>

        {/* Footer */}
        <div className="pt-3 border-t border-slate-800 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold rounded-lg transition"
          >
            Close Benchmark
          </button>
        </div>
      </div>
    </div>
  );
}
