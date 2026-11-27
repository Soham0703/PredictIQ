import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import FleetKPIs from './components/FleetKPIs';
import FleetTable from './components/FleetTable';
import MachineDetail from './components/MachineDetail';
import AlertsList from './components/AlertsList';
import BenchmarkModal from './components/BenchmarkModal';
import { fetchFleet, fetchFleetKPIs, fetchAlerts, fetchBenchmarkSummary } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('fleet');
  const [fleet, setFleet] = useState([]);
  const [kpis, setKpis] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [selectedUnitNr, setSelectedUnitNr] = useState(1);
  const [isBenchmarkOpen, setIsBenchmarkOpen] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadInitialData();
  }, []);

  const loadInitialData = async () => {
    try {
      setLoading(true);
      const [fleetData, kpisData, alertsData, benchData] = await Promise.all([
        fetchFleet(null, 100),
        fetchFleetKPIs(),
        fetchAlerts(),
        fetchBenchmarkSummary()
      ]);
      setFleet(fleetData);
      setKpis(kpisData);
      setAlerts(alertsData);
      setBenchmarkData(benchData);
      if (fleetData.length > 0) {
        setSelectedUnitNr(fleetData[0].unit_nr);
      }
    } catch (e) {
      console.error('Error loading initial data:', e);
    } finally {
      setLoading(false);
    }
  };

  const handleSelectUnit = (unitNr) => {
    setSelectedUnitNr(unitNr);
    setActiveTab('detail');
  };

  const handleUpdateUnitInFleet = (unitNr, updatedFields) => {
    setFleet((prev) =>
      prev.map((item) => (item.unit_nr === unitNr ? { ...item, ...updatedFields } : item))
    );
    // Refresh KPIs dynamically
    fetchFleetKPIs().then(setKpis).catch(console.error);
    fetchAlerts().then(setAlerts).catch(console.error);
  };

  const handleAlertUpdated = (updatedAlert) => {
    setAlerts((prev) =>
      prev.map((a) => (a.id === updatedAlert.id ? updatedAlert : a))
    );
  };

  const selectedUnit = fleet.find((u) => u.unit_nr === selectedUnitNr) || fleet[0];

  return (
    <div className="min-h-screen bg-[#080c16] text-slate-100 flex flex-col font-sans">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onOpenBenchmark={() => setIsBenchmarkOpen(true)}
        alertsCount={alerts.filter((a) => a.status === 'OPEN').length}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {loading ? (
          <div className="h-96 flex flex-col items-center justify-center space-y-3">
            <div className="w-10 h-10 border-4 border-cyan-500 border-t-transparent rounded-full animate-spin"></div>
            <p className="text-xs font-mono text-slate-400">Loading PredictIQ Industrial Telemetry Fleet...</p>
          </div>
        ) : (
          <>
            {activeTab === 'fleet' && (
              <div className="space-y-6 animate-in fade-in duration-300">
                <FleetKPIs kpis={kpis} />
                <FleetTable
                  fleet={fleet}
                  selectedUnit={selectedUnitNr}
                  onSelectUnit={handleSelectUnit}
                />
              </div>
            )}

            {activeTab === 'detail' && (
              <div className="animate-in fade-in duration-300">
                <MachineDetail
                  unit={selectedUnit}
                  onBack={() => setActiveTab('fleet')}
                  onUpdateUnit={handleUpdateUnitInFleet}
                />
              </div>
            )}

            {activeTab === 'alerts' && (
              <div className="animate-in fade-in duration-300">
                <AlertsList alerts={alerts} onAlertUpdated={handleAlertUpdated} />
              </div>
            )}
          </>
        )}
      </main>

      {/* Benchmark Modal */}
      <BenchmarkModal
        isOpen={isBenchmarkOpen}
        onClose={() => setIsBenchmarkOpen(false)}
        benchmarkData={benchmarkData}
      />

      {/* Industrial Footer */}
      <footer className="border-t border-slate-800/80 bg-[#060912] py-4 text-center text-xs text-slate-500 font-mono">
        PredictIQ v1.0.0 &bull; Intelligent Predictive Maintenance & Failure Forecasting System &bull; NASA Ames Prognostics Center of Excellence Benchmark (FD001)
      </footer>
    </div>
  );
}
