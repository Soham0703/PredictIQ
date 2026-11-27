import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ReferenceLine
} from 'recharts';
import { Sliders, Activity } from 'lucide-react';

const SENSOR_CHANNELS = [
  { id: 's_4', name: 'LPT Temp (T50)', unit: '°R', color: '#f43f5e', yAxis: 'left' },
  { id: 's_11', name: 'HPC Static Press (Ps30)', unit: 'psia', color: '#06b6d4', yAxis: 'left' },
  { id: 's_3', name: 'HPC Temp (T30)', unit: '°R', color: '#f59e0b', yAxis: 'left' },
  { id: 's_9', name: 'Core Speed (Nc)', unit: 'rpm', color: '#a855f7', yAxis: 'left' },
  { id: 's_12', name: 'Fuel Ratio (phi)', unit: 'ratio', color: '#10b981', yAxis: 'left' },
  { id: 's_15', name: 'Bypass Ratio (BPR)', unit: 'ratio', color: '#3b82f6', yAxis: 'left' }
];

export default function SensorStreamChart({ historyData = [], currentCycle }) {
  const [activeSensors, setActiveSensors] = useState(['s_4', 's_11']);
  const [showRulOverlay, setShowRulOverlay] = useState(true);

  const toggleSensor = (sId) => {
    if (activeSensors.includes(sId)) {
      if (activeSensors.length > 1) {
        setActiveSensors(activeSensors.filter((id) => id !== sId));
      }
    } else {
      setActiveSensors([...activeSensors, sId]);
    }
  };

  // Prepare flattened data for Recharts
  const chartData = historyData.map((d) => {
    const item = {
      time_cycle: d.time_cycle,
      ground_truth_rul: d.ground_truth_rul,
      ground_truth_health: d.ground_truth_health
    };
    if (d.sensors) {
      for (const [k, v] of Object.entries(d.sensors)) {
        item[k] = v;
      }
    }
    return item;
  });

  return (
    <div className="bg-[#0f172a]/90 border border-slate-800 rounded-xl p-4 sm:p-5 shadow-md">
      {/* Chart Header & Controls */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between pb-4 border-b border-slate-800 gap-3">
        <div className="flex items-center space-x-2">
          <Activity className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-bold text-white font-mono">Real-Time Sensor Telemetry & RUL Degradation</h3>
        </div>

        {/* Sensor Channel Toggles */}
        <div className="flex items-center flex-wrap gap-1.5">
          <span className="text-xs text-slate-400 mr-1 flex items-center">
            <Sliders className="w-3.5 h-3.5 mr-1" /> Channels:
          </span>
          {SENSOR_CHANNELS.map((ch) => {
            const isActive = activeSensors.includes(ch.id);
            return (
              <button
                key={ch.id}
                onClick={() => toggleSensor(ch.id)}
                className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition flex items-center space-x-1.5 ${
                  isActive
                    ? 'bg-slate-800 text-white border border-slate-600 shadow-sm'
                    : 'bg-slate-900/60 text-slate-500 hover:text-slate-300 border border-transparent'
                }`}
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ch.color }}></span>
                <span>{ch.name}</span>
              </button>
            );
          })}

          <button
            onClick={() => setShowRulOverlay(!showRulOverlay)}
            className={`px-2.5 py-1 rounded text-xs font-mono font-semibold transition flex items-center space-x-1.5 ml-2 ${
              showRulOverlay
                ? 'bg-cyan-950 text-cyan-300 border border-cyan-700'
                : 'bg-slate-900 text-slate-500'
            }`}
          >
            <span>RUL Overlay</span>
          </button>
        </div>
      </div>

      {/* Recharts Container */}
      <div className="h-72 sm:h-80 w-full pt-4">
        {chartData.length === 0 ? (
          <div className="h-full flex items-center justify-center text-slate-500 text-xs">
            Awaiting telemetry data stream...
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis
                dataKey="time_cycle"
                stroke="#64748b"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                domain={['dataMin', 'dataMax']}
                unit="c"
              />
              <YAxis
                yAxisId="left"
                stroke="#64748b"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                domain={['auto', 'auto']}
              />
              {showRulOverlay && (
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  stroke="#06b6d4"
                  tick={{ fill: '#06b6d4', fontSize: 11 }}
                  domain={[0, 140]}
                  unit="c"
                />
              )}
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0d1322',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px'
                }}
                labelFormatter={(val) => `Flight Cycle: ${val}`}
              />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />

              {/* Sensor Lines */}
              {SENSOR_CHANNELS.filter((ch) => activeSensors.includes(ch.id)).map((ch) => (
                <Line
                  key={ch.id}
                  yAxisId="left"
                  type="monotone"
                  dataKey={ch.id}
                  name={ch.name}
                  stroke={ch.color}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}

              {/* RUL Overlay Line */}
              {showRulOverlay && (
                <Line
                  yAxisId="right"
                  type="stepAfter"
                  dataKey="ground_truth_rul"
                  name="Remaining Useful Life (RUL)"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  strokeDasharray="4 2"
                  dot={false}
                  isAnimationActive={false}
                />
              )}

              {/* Critical Horizon Threshold */}
              {showRulOverlay && (
                <ReferenceLine
                  yAxisId="right"
                  y={30}
                  stroke="#f43f5e"
                  strokeDasharray="3 3"
                  label={{ value: 'Critical Warning (30c)', fill: '#f43f5e', fontSize: 10 }}
                />
              )}
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
