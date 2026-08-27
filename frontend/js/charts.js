/**
 * Chart.js visualizations for the High-End Dashboard.
 */

let riskDistChart = null;
let fraudPieChart = null;

function initCharts() {
    // Set Chart.js defaults for dark cinematic theme
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.03)';
    Chart.defaults.font.family = "'Inter', sans-serif";
}

function renderRiskDistribution(transactions) {
    const ctx = document.getElementById('riskDistChart');
    if (!ctx) return;

    // Bucket risk scores into bins
    const bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    const counts = new Array(bins.length - 1).fill(0);

    transactions.forEach(tx => {
        const idx = Math.min(Math.floor(tx.risk_score * 10), 9);
        counts[idx]++;
    });

    const labels = bins.slice(0, -1).map((b, i) => `${b.toFixed(1)}-${bins[i+1].toFixed(1)}`);

    if (riskDistChart) riskDistChart.destroy();

    // Cinematic neon colors
    const colors = counts.map((_, i) => {
        const ratio = i / 9;
        if (ratio >= 0.5) return 'rgba(225, 29, 72, 0.6)'; // Critical/High Red
        return 'rgba(6, 182, 212, 0.6)'; // Cyan for safe
    });
    const borders = counts.map((_, i) => {
        const ratio = i / 9;
        if (ratio >= 0.5) return 'rgba(225, 29, 72, 1)';
        return 'rgba(6, 182, 212, 1)';
    });

    riskDistChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels,
            datasets: [{
                label: 'Transactions',
                data: counts,
                backgroundColor: colors,
                borderColor: borders,
                borderWidth: 1,
                borderRadius: 4,
                borderSkipped: false,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { display: false }, ticks: { font: { size: 9 } } },
                y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.02)' }, ticks: { font: { size: 9 }, stepSize: 5 } }
            }
        }
    });
}

function renderFraudPie(stats) {
    const ctx = document.getElementById('fraudPieChart');
    if (!ctx) return;

    if (fraudPieChart) fraudPieChart.destroy();

    fraudPieChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Cleared', 'Flagged'],
            datasets: [{
                data: [stats.total_legitimate, stats.total_fraud],
                backgroundColor: ['rgba(16, 185, 129, 0.3)', 'rgba(225, 29, 72, 0.3)'],
                borderColor: ['rgba(16, 185, 129, 1)', 'rgba(225, 29, 72, 1)'],
                borderWidth: 1,
                hoverOffset: 8,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '75%', // Thinner cinematic ring
            plugins: {
                legend: { position: 'bottom', labels: { padding: 15, usePointStyle: true, boxWidth: 6, font: { size: 10 } } }
            }
        }
    });
}
