import React, { useState } from 'react';
import { ShieldAlert, AlertTriangle, CheckCircle, Clock, Check } from 'lucide-react';
import { acknowledgeAlert } from '../services/api';

export default function AlertsList({ alerts = [], onAlertUpdated }) {
  const [filter, setFilter] = useState('ALL');
  const [actionLoading, setActionLoading] = useState(null);

  const filteredAlerts = alerts.filter((a) => {
    if (filter === 'ALL') return true;
    return a.status === filter;
  });

  const handleAcknowledge = async (alertId) => {
    setActionLoading(alertId);
    try {
      const updated = await acknowledgeAlert(alertId);
      if (onAlertUpdated) onAlertUpdated(updated);
    } catch (e) {
      console.error('Failed to acknowledge alert:', e);
    } finally {
      setActionLoading(null);
    }
  };

  return (
    <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-5 shadow-md space-y-4">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-slate-800 gap-3">
        <div className="flex items-center space-x-2">
          <ShieldAlert className="w-5 h-5 text-rose-400" />
          <h2 className="text-base sm:text-lg font-bold text-white font-mono">
            Industrial Maintenance Alerts & Anomalies
          </h2>
        </div>

        {/* Filter buttons */}
        <div className="flex space-x-1.5">
          {['ALL', 'OPEN', 'ACKNOWLEDGED'].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1 rounded-lg text-xs font-semibold uppercase tracking-wider transition ${
                filter === f
                  ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
                  : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {/* List */}
      <div className="space-y-3">
        {filteredAlerts.length === 0 ? (
          <div className="py-12 text-center text-slate-500 text-xs font-mono">
            No active maintenance alerts found under filter &quot;{filter}&quot;.
          </div>
        ) : (
          filteredAlerts.map((alt) => (
            <div
              key={alt.id}
              className={`p-4 rounded-xl border transition ${
                alt.severity === 'CRITICAL'
                  ? 'bg-rose-950/20 border-rose-900/60'
                  : 'bg-amber-950/20 border-amber-900/60'
              }`}
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-2 border-b border-slate-800/60 gap-2">
                <div className="flex items-center space-x-2.5">
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold tracking-wider uppercase ${
                      alt.severity === 'CRITICAL' ? 'bg-rose-600 text-white' : 'bg-amber-600 text-white'
                    }`}
                  >
                    {alt.severity}
                  </span>
                  <span className="font-mono text-sm font-bold text-white">
                    Unit #{alt.unit_nr.toString().padStart(3, '0')} (Cycle {alt.time_cycle})
                  </span>
                  <span className="text-xs text-slate-400">| {alt.primary_subsystem}</span>
                </div>

                <div className="flex items-center space-x-3">
                  <span className="text-xs font-mono text-slate-400">
                    Status: <span className="font-bold text-slate-200">{alt.status}</span>
                  </span>
                  {alt.status === 'OPEN' && (
                    <button
                      onClick={() => handleAcknowledge(alt.id)}
                      disabled={actionLoading === alt.id}
                      className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 text-cyan-400 text-xs font-semibold rounded-lg border border-slate-700 transition flex items-center space-x-1"
                    >
                      <Check className="w-3.5 h-3.5" />
                      <span>Acknowledge</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Details */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-3 text-xs text-slate-300">
                <div>
                  <span className="font-semibold text-slate-400 block mb-1">Key Diagnostic Findings:</span>
                  <ul className="list-disc list-inside space-y-0.5 text-slate-300">
                    {alt.findings?.map((f, i) => (
                      <li key={i}>{f}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <span className="font-semibold text-slate-400 block mb-1">Prescribed Action:</span>
                  <ul className="list-disc list-inside space-y-0.5 text-cyan-300">
                    {alt.recommended_actions?.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
