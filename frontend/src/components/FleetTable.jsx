import React, { useState } from 'react';
import { Search, ChevronRight, AlertOctagon, CheckCircle, AlertTriangle } from 'lucide-react';

export default function FleetTable({ fleet, selectedUnit, onSelectUnit }) {
  const [filter, setFilter] = useState('ALL');
  const [search, setSearch] = useState('');

  const filteredFleet = fleet.filter((item) => {
    const matchesFilter = filter === 'ALL' || item.status === filter;
    const matchesSearch =
      search === '' ||
      item.unit_nr.toString().includes(search) ||
      item.name.toLowerCase().includes(search.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  const getStatusBadge = (status) => {
    switch (status) {
      case 'CRITICAL':
        return (
          <span className="inline-flex items-center space-x-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-950/80 text-rose-300 border border-rose-800">
            <AlertOctagon className="w-3 h-3 text-rose-400" />
            <span>CRITICAL</span>
          </span>
        );
      case 'CAUTION':
        return (
          <span className="inline-flex items-center space-x-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-950/80 text-amber-300 border border-amber-800">
            <AlertTriangle className="w-3 h-3 text-amber-400" />
            <span>CAUTION</span>
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center space-x-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-950/80 text-emerald-300 border border-emerald-800">
            <CheckCircle className="w-3 h-3 text-emerald-400" />
            <span>HEALTHY</span>
          </span>
        );
    }
  };

  return (
    <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl overflow-hidden shadow-md">
      {/* Table Controls */}
      <div className="p-4 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        {/* Status Filter Buttons */}
        <div className="flex items-center space-x-1.5 overflow-x-auto pb-1 sm:pb-0">
          {['ALL', 'HEALTHY', 'CAUTION', 'CRITICAL'].map((s) => (
            <button
              key={s}
              onClick={() => setFilter(s)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition ${
                filter === s
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                  : 'bg-slate-800/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800 border border-transparent'
              }`}
            >
              {s}
            </button>
          ))}
        </div>

        {/* Search Input */}
        <div className="relative w-full sm:w-64">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search engine unit..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[#080d1a] border border-slate-700/80 rounded-lg pl-9 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500"
          />
        </div>
      </div>

      {/* Fleet Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#0b101f] text-slate-400 uppercase font-mono tracking-wider text-[11px] border-b border-slate-800">
            <tr>
              <th className="py-3 px-4">Turbofan Unit</th>
              <th className="py-3 px-4">Cycle</th>
              <th className="py-3 px-4">Health Score</th>
              <th className="py-3 px-4">Est. RUL</th>
              <th className="py-3 px-4">Failure Risk (&le;30c)</th>
              <th className="py-3 px-4">Anomaly State</th>
              <th className="py-3 px-4">Status</th>
              <th className="py-3 px-4 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {filteredFleet.length === 0 ? (
              <tr>
                <td colSpan="8" className="text-center py-8 text-slate-500">
                  No equipment units match the selected criteria.
                </td>
              </tr>
            ) : (
              filteredFleet.map((item) => {
                const isSelected = selectedUnit === item.unit_nr;
                return (
                  <tr
                    key={item.unit_nr}
                    onClick={() => onSelectUnit(item.unit_nr)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-cyan-950/40 border-l-2 border-cyan-400'
                        : 'hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="py-3 px-4 font-mono font-medium text-slate-200">
                      <div className="flex items-center space-x-2">
                        <span className="w-2 h-2 rounded-full bg-slate-600"></span>
                        <span className="text-white font-semibold">Unit #{item.unit_nr.toString().padStart(3, '0')}</span>
                      </div>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-300">
                      {item.current_cycle} <span className="text-slate-500">/ {item.max_known_cycle}</span>
                    </td>
                    <td className="py-3 px-4">
                      <div className="w-28 flex items-center space-x-2">
                        <div className="flex-1 bg-slate-800 h-2 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              item.health_score > 70
                                ? 'bg-emerald-500'
                                : item.health_score > 40
                                ? 'bg-amber-500'
                                : 'bg-rose-500'
                            }`}
                            style={{ width: `${item.health_score}%` }}
                          ></div>
                        </div>
                        <span className="font-mono text-[11px] text-slate-300">{Math.round(item.health_score)}%</span>
                      </div>
                    </td>
                    <td className="py-3 px-4 font-mono font-bold">
                      <span
                        className={
                          item.current_rul <= 25
                            ? 'text-rose-400'
                            : item.current_rul <= 50
                            ? 'text-amber-400'
                            : 'text-cyan-300'
                        }
                      >
                        {item.current_rul} cycles
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono">
                      <span
                        className={`font-semibold ${
                          item.failure_probability > 0.6
                            ? 'text-rose-400'
                            : item.failure_probability > 0.25
                            ? 'text-amber-400'
                            : 'text-slate-400'
                        }`}
                      >
                        {(item.failure_probability * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      {item.anomaly_score >= 0.6 ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-rose-950/70 text-rose-300 border border-rose-800">
                          ANOMALY
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono text-slate-400 bg-slate-800/40">
                          NOMINAL
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4">{getStatusBadge(item.status)}</td>
                    <td className="py-3 px-4 text-right">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectUnit(item.unit_nr);
                        }}
                        className="inline-flex items-center space-x-1 text-cyan-400 hover:text-cyan-300 font-semibold"
                      >
                        <span>Inspect</span>
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
