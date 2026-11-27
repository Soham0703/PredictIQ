/**
 * PredictIQ API Client
 */
const BASE_URL = '/api';

export async function fetchFleetKPIs() {
  const res = await fetch(`${BASE_URL}/fleet/kpis`);
  if (!res.ok) throw new Error('Failed to fetch fleet KPIs');
  return res.json();
}

export async function fetchFleet(status = null, limit = 100) {
  let url = `${BASE_URL}/fleet?limit=${limit}`;
  if (status) url += `&status=${status}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch fleet list');
  return res.json();
}

export async function fetchUnitDetail(unitNr) {
  const res = await fetch(`${BASE_URL}/fleet/${unitNr}`);
  if (!res.ok) throw new Error(`Failed to fetch unit #${unitNr}`);
  return res.json();
}

export async function fetchUnitHistory(unitNr) {
  const res = await fetch(`${BASE_URL}/telemetry/${unitNr}/history`);
  if (!res.ok) throw new Error(`Failed to fetch history for unit #${unitNr}`);
  return res.json();
}

export async function advanceSimulation(unitNr, steps = 1) {
  const res = await fetch(`${BASE_URL}/telemetry/${unitNr}/simulate-step?steps=${steps}`, {
    method: 'POST'
  });
  if (!res.ok) throw new Error(`Failed to advance simulation for unit #${unitNr}`);
  return res.json();
}

export async function resetSimulation(unitNr) {
  const res = await fetch(`${BASE_URL}/telemetry/${unitNr}/simulate-reset`, {
    method: 'POST'
  });
  if (!res.ok) throw new Error(`Failed to reset simulation for unit #${unitNr}`);
  return res.json();
}

export async function fetchExplanation(unitNr) {
  const res = await fetch(`${BASE_URL}/explain/${unitNr}`);
  if (!res.ok) throw new Error(`Failed to fetch explanation for unit #${unitNr}`);
  return res.json();
}

export async function fetchBenchmarkSummary() {
  const res = await fetch(`${BASE_URL}/models/benchmark`);
  if (!res.ok) throw new Error('Failed to fetch benchmark summary');
  return res.json();
}

export async function fetchAlerts(status = null, limit = 50) {
  let url = `${BASE_URL}/alerts?limit=${limit}`;
  if (status) url += `&status=${status}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch alerts');
  return res.json();
}

export async function acknowledgeAlert(alertId) {
  const res = await fetch(`${BASE_URL}/alerts/${alertId}/acknowledge`, {
    method: 'POST'
  });
  if (!res.ok) throw new Error(`Failed to acknowledge alert #${alertId}`);
  return res.json();
}
