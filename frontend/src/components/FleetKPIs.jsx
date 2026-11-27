import React from 'react';
import { Cpu, AlertTriangle, CheckCircle2, Clock, Zap } from 'lucide-react';

export default function FleetKPIs({ kpis }) {
  if (!kpis) return null;

  return (
    <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 sm:gap-4 mb-6">
      {/* Total Assets */}
      <div className="bg-[#0f172a]/90 border border-slate-800 p-4 rounded-xl flex items-center space-x-3.5 shadow-sm">
        <div className="p-2.5 bg-blue-950/60 border border-blue-800/50 rounded-lg text-blue-400">
          <Cpu className="w-5 h-5" />
        </div>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Total Turbofans</p>
          <p className="text-xl sm:text-2xl font-bold font-mono text-white">{kpis.total_assets}</p>
        </div>
      </div>

      {/* Healthy Assets */}
      <div className="bg-[#0f172a]/90 border border-slate-800 p-4 rounded-xl flex items-center space-x-3.5 shadow-sm">
        <div className="p-2.5 bg-emerald-950/60 border border-emerald-800/50 rounded-lg text-emerald-400">
          <CheckCircle2 className="w-5 h-5" />
        </div>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Healthy Assets</p>
          <div className="flex items-baseline space-x-1.5">
            <span className="text-xl sm:text-2xl font-bold font-mono text-emerald-400">{kpis.healthy_assets}</span>
            <span className="text-xs text-slate-400 font-mono">({Math.round((kpis.healthy_assets / (kpis.total_assets || 1)) * 100)}%)</span>
          </div>
        </div>
      </div>

      {/* Caution Assets */}
      <div className="bg-[#0f172a]/90 border border-slate-800 p-4 rounded-xl flex items-center space-x-3.5 shadow-sm">
        <div className="p-2.5 bg-amber-950/60 border border-amber-800/50 rounded-lg text-amber-400">
          <AlertTriangle className="w-5 h-5" />
        </div>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Caution / Wear</p>
          <p className="text-xl sm:text-2xl font-bold font-mono text-amber-400">{kpis.caution_assets}</p>
        </div>
      </div>

      {/* Critical Assets */}
      <div className="bg-[#0f172a]/90 border border-slate-800 p-4 rounded-xl flex items-center space-x-3.5 shadow-sm">
        <div className="p-2.5 bg-rose-950/60 border border-rose-800/50 rounded-lg text-rose-400">
          <Zap className="w-5 h-5" />
        </div>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Critical Failure Risk</p>
          <p className="text-xl sm:text-2xl font-bold font-mono text-rose-400">{kpis.critical_assets}</p>
        </div>
      </div>

      {/* Fleet Average RUL */}
      <div className="bg-[#0f172a]/90 border border-slate-800 p-4 rounded-xl flex items-center space-x-3.5 shadow-sm col-span-2 lg:col-span-1">
        <div className="p-2.5 bg-cyan-950/60 border border-cyan-800/50 rounded-lg text-cyan-400">
          <Clock className="w-5 h-5" />
        </div>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Fleet Mean RUL</p>
          <div className="flex items-baseline space-x-1">
            <span className="text-xl sm:text-2xl font-bold font-mono text-cyan-300">{kpis.average_fleet_rul}</span>
            <span className="text-xs text-slate-400">cycles</span>
          </div>
        </div>
      </div>
    </div>
  );
}
