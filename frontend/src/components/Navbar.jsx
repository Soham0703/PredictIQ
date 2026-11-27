import React from 'react';
import { Activity, ShieldAlert, Cpu, BarChart3, Bell, Play, Pause } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, onOpenBenchmark, alertsCount = 0 }) {
  return (
    <header className="bg-[#0b101d] border-b border-slate-800/80 sticky top-0 z-50 backdrop-blur-md bg-opacity-95">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & System Identity */}
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-to-tr from-cyan-600 via-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Activity className="w-6 h-6 text-white" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="text-xl font-bold tracking-tight text-white font-mono">Predict<span className="text-cyan-400">IQ</span></span>
                <span className="px-2 py-0.5 text-[10px] uppercase tracking-wider font-semibold bg-cyan-950/80 text-cyan-400 border border-cyan-800/60 rounded">
                  NASA C-MAPSS FD001
                </span>
              </div>
              <p className="text-xs text-slate-400 hidden sm:block">Intelligent Predictive Maintenance & Failure Forecasting</p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex space-x-1 sm:space-x-2">
            <button
              onClick={() => setActiveTab('fleet')}
              className={`flex items-center space-x-2 px-3 py-2 rounded-md text-xs sm:text-sm font-medium transition-colors ${
                activeTab === 'fleet'
                  ? 'bg-slate-800 text-cyan-400 border border-slate-700'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Cpu className="w-4 h-4" />
              <span>Fleet Console</span>
            </button>

            <button
              onClick={() => setActiveTab('detail')}
              className={`flex items-center space-x-2 px-3 py-2 rounded-md text-xs sm:text-sm font-medium transition-colors ${
                activeTab === 'detail'
                  ? 'bg-slate-800 text-cyan-400 border border-slate-700'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Activity className="w-4 h-4" />
              <span>Unit Diagnostics</span>
            </button>

            <button
              onClick={() => setActiveTab('alerts')}
              className={`flex items-center space-x-2 px-3 py-2 rounded-md text-xs sm:text-sm font-medium transition-colors relative ${
                activeTab === 'alerts'
                  ? 'bg-slate-800 text-amber-400 border border-slate-700'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <ShieldAlert className="w-4 h-4" />
              <span>Alerts</span>
              {alertsCount > 0 && (
                <span className="ml-1 px-1.5 py-0.2 text-[10px] font-bold bg-rose-500 text-white rounded-full">
                  {alertsCount}
                </span>
              )}
            </button>
          </nav>

          {/* Action Tools */}
          <div className="flex items-center space-x-3">
            <button
              onClick={onOpenBenchmark}
              className="flex items-center space-x-1.5 px-3 py-1.5 bg-gradient-to-r from-slate-800 to-slate-700 hover:from-slate-700 hover:to-slate-600 text-slate-200 text-xs font-semibold rounded-lg border border-slate-600/70 transition shadow-sm"
            >
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              <span className="hidden sm:inline">Model Benchmarks</span>
              <span className="sm:hidden">ML Models</span>
            </button>
            
            <div className="flex items-center space-x-1 px-2.5 py-1 bg-emerald-950/60 border border-emerald-800/60 rounded-full text-[11px] text-emerald-400 font-mono">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
              <span>LIVE INFERENCE</span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
