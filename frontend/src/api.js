const RAW_API_BASE = (import.meta.env.VITE_API_URL || '/api').trim();
const API_BASE = RAW_API_BASE.replace(/\/+$/, '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });

  const data = await res.json().catch(() => null);

  if (!res.ok) {
    const err = new Error(
      data?.detail || data?.error || `Request failed with status ${res.status}`
    );
    err.status = res.status;
    err.fields = data?.fields || [];
    throw err;
  }
  return data;
}

export const api = {
  getHealth: () => request('/health'),
  getMetadata: () => request('/metadata'),
  getMetrics: () => request('/metrics'),
  getDatasetStats: () => request('/dataset/stats'),
  getFeatureImportance: () => request('/feature-importance'),
  predict: (payload) =>
    request('/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
