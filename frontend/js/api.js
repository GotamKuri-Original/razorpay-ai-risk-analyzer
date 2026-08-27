/**
 * API Client — handles all fetch calls to the FastAPI backend.
 */

const API_BASE = '/api';

async function fetchJSON(url, options = {}) {
    try {
        const res = await fetch(`${API_BASE}${url}`, {
            headers: { 'Content-Type': 'application/json' },
            ...options,
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }
        return await res.json();
    } catch (e) {
        console.error(`API Error [${url}]:`, e);
        throw e;
    }
}

const api = {
    getHealth: () => fetchJSON('/health'),
    getDashboardStats: () => fetchJSON('/dashboard/stats'),
    getModelMetrics: () => fetchJSON('/dashboard/metrics'),
    getSampleTransactions: () => fetchJSON('/dashboard/sample-transactions'),

    predictTransaction: (transaction) =>
        fetchJSON('/predict', {
            method: 'POST',
            body: JSON.stringify(transaction),
        }),

    explainTransaction: (transaction) =>
        fetchJSON('/explain', {
            method: 'POST',
            body: JSON.stringify(transaction),
        }),
};
