import React, { useState } from 'react';
import { Wrench, CheckCircle2, AlertTriangle, ShieldCheck, ArrowRight, ClipboardCheck } from 'lucide-react';

export default function MaintenanceAdvisory({ advisory, unitNr }) {
  const [ticketCreated, setTicketCreated] = useState(false);

  if (!advisory) return null;

  const { severity, urgency, primary_subsystem, findings = [], recommended_actions = [] } = advisory;

  const getSeverityStyle = (sev) => {
    switch (sev) {
      case 'CRITICAL':
        return {
          bg: 'bg-rose-950/40',
          border: 'border-rose-800',
          badge: 'bg-rose-600 text-white',
          icon: <AlertTriangle className="w-5 h-5 text-rose-400" />
        };
      case 'WARNING':
        return {
          bg: 'bg-amber-950/40',
          border: 'border-amber-800',
          badge: 'bg-amber-600 text-white',
          icon: <AlertTriangle className="w-5 h-5 text-amber-400" />
        };
      case 'CAUTION':
        return {
          bg: 'bg-yellow-950/40',
          border: 'border-yellow-800',
          badge: 'bg-yellow-600 text-white',
          icon: <Wrench className="w-5 h-5 text-yellow-400" />
        };
      default:
        return {
          bg: 'bg-emerald-950/30',
          border: 'border-emerald-800/60',
          badge: 'bg-emerald-600 text-white',
          icon: <ShieldCheck className="w-5 h-5 text-emerald-400" />
        };
    }
  };

  const style = getSeverityStyle(severity);

  return (
    <div className={`rounded-xl border p-4 sm:p-5 shadow-md ${style.bg} ${style.border}`}>
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-slate-800/80 gap-2">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded-lg bg-slate-900/80 border border-slate-700/60">{style.icon}</div>
          <div>
            <div className="flex items-center space-x-2">
              <span className={`px-2 py-0.5 rounded text-[10px] font-bold tracking-wider uppercase ${style.badge}`}>
                {severity}
              </span>
              <h3 className="text-base font-bold text-white font-mono">Prescriptive Maintenance Advisory</h3>
            </div>
            <p className="text-xs text-slate-300 mt-0.5">
              Target Subsystem: <span className="font-semibold text-white">{primary_subsystem}</span>
            </p>
          </div>
        </div>

        <div className="text-left sm:text-right">
          <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400 block">Recommended Action Window</span>
          <span className="text-xs sm:text-sm font-bold font-mono text-cyan-300">{urgency}</span>
        </div>
      </div>

      {/* Advisory Content */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-4">
        {/* Diagnostic Findings */}
        <div className="space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono flex items-center">
            <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 mr-2"></span>
            Aero-Mechanical Diagnostic Findings
          </h4>
          <ul className="space-y-1.5 text-xs text-slate-300">
            {findings.map((item, idx) => (
              <li key={idx} className="flex items-start space-x-2 bg-slate-900/50 p-2.5 rounded-lg border border-slate-800/50">
                <span className="text-cyan-400 mt-0.5">&bull;</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Recommended Actions */}
        <div className="space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 font-mono flex items-center">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 mr-2"></span>
            Prescribed Engineering Actions
          </h4>
          <ul className="space-y-1.5 text-xs text-slate-300">
            {recommended_actions.map((act, idx) => (
              <li key={idx} className="flex items-start space-x-2 bg-slate-900/50 p-2.5 rounded-lg border border-slate-800/50">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                <span>{act}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Action Footer */}
      <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between">
        <span className="text-[11px] text-slate-400 font-mono">
          Engine Unit #{unitNr?.toString().padStart(3, '0')} | Automatic Prognostics Dispatch
        </span>

        {ticketCreated ? (
          <div className="flex items-center space-x-1.5 text-xs font-semibold text-emerald-400 bg-emerald-950/60 border border-emerald-800/60 px-3 py-1.5 rounded-lg">
            <ClipboardCheck className="w-4 h-4" />
            <span>Work Order #WO-4921 Dispatched</span>
          </div>
        ) : (
          <button
            onClick={() => setTicketCreated(true)}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white text-xs font-semibold rounded-lg shadow-sm transition"
          >
            <span>Generate Work Order</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    </div>
  );
}
