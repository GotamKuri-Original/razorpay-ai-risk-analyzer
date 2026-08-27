/**
 * High-End Dashboard App Logic
 */

let selectedRow = null;

document.addEventListener('DOMContentLoaded', () => {
    initCharts();
    loadDashboard();
    setupManualChecker();
});

async function loadDashboard() {
    try {
        // Load stats
        const stats = await api.getDashboardStats();
        renderStats(stats);
        renderFraudPie(stats);

        // Load sample transactions
        const data = await api.getSampleTransactions();
        renderTransactionTable(data.transactions);
        renderRiskDistribution(data.transactions);

    } catch (e) {
        console.error('Dashboard load error:', e);
        document.getElementById('txnTableBody').innerHTML =
            '<tr><td colspan="5" style="color:var(--alert-red);text-align:center;padding:40px;">⚠️ API Node Offline. Please check server status.</td></tr>';
    }
}

function renderStats(stats) {
    document.getElementById('totalTxns').textContent = stats.total_transactions.toLocaleString();
    document.getElementById('fraudCount').textContent = stats.total_fraud.toLocaleString();
    document.getElementById('modelAuc').textContent = (stats.model_auc_roc * 100).toFixed(1) + '%';
}

function generateRandomID(index) {
    return `TX-${(8900 + index).toString()}`;
}

function renderTransactionTable(transactions) {
    const tbody = document.getElementById('txnTableBody');
    tbody.innerHTML = '';

    transactions.forEach((tx, i) => {
        const levelClass = tx.risk_level.toLowerCase();
        const score100 = (tx.risk_score * 100).toFixed(1);
        
        const row = document.createElement('tr');
        row.onclick = () => {
            if (selectedRow) selectedRow.classList.remove('selected');
            row.classList.add('selected');
            selectedRow = row;
            explainRow(tx, generateRandomID(i));
        };
        
        const flagType = tx.is_fraud ? 'Behavioral Anomaly' : 'Standard Profile';
        const status = tx.is_fraud ? 'Pending Review' : 'Auto-Cleared';

        row.innerHTML = `
            <td>
                <strong>${generateRandomID(i)}</strong><br>
                <span style="font-size:10px;color:var(--text-muted)">Terminal: ${Math.floor(Math.random() * 9000) + 1000}</span>
            </td>
            <td style="font-family:var(--font-heading);font-size:14px">$${tx.amount.toFixed(2)}</td>
            <td>
                <span style="color:${tx.risk_score >= 0.5 ? 'var(--alert-red)' : 'var(--text-primary)'}">${score100}</span> / 100
            </td>
            <td><span class="risk-badge ${levelClass}">${flagType}</span></td>
            <td>${status}</td>
        `;
        tbody.appendChild(row);
    });
}

async function explainRow(tx, txId) {
    document.getElementById('copilotEmptyState').style.display = 'none';
    const contentPanel = document.getElementById('copilotContent');
    contentPanel.style.display = 'flex';

    const content = document.getElementById('explainContent');
    const scoreEl = document.getElementById('explainScore');
    const meterFill = document.getElementById('riskMeterFill');
    const alertHeader = document.getElementById('copilotAlertHeader');

    // Show loading state
    content.innerHTML = '<div class="loading-state"><div class="spinner"></div> Synthesizing neural explanation...</div>';
    
    const scoreVal = (tx.risk_score * 100).toFixed(0);
    scoreEl.textContent = scoreVal;

    // Update aesthetic based on risk
    const isHighRisk = tx.risk_score >= 0.5;
    const color = isHighRisk ? 'var(--alert-red)' : 'var(--safe-green)';
    const glow = isHighRisk ? 'var(--alert-red-glow)' : 'rgba(16, 185, 129, 0.4)';
    
    meterFill.style.width = scoreVal + '%';
    meterFill.style.background = color;
    meterFill.style.boxShadow = `0 0 10px ${glow}`;
    
    if (isHighRisk) {
        alertHeader.style.borderColor = 'rgba(225, 29, 72, 0.3)';
        alertHeader.style.background = 'rgba(225, 29, 72, 0.05)';
        alertHeader.querySelector('.alert-title').style.color = 'var(--alert-red)';
    } else {
        alertHeader.style.borderColor = 'rgba(16, 185, 129, 0.3)';
        alertHeader.style.background = 'rgba(16, 185, 129, 0.05)';
        alertHeader.querySelector('.alert-title').style.color = 'var(--safe-green)';
    }

    try {
        const txInput = { Amount: tx.amount, Time: tx.time || 0 };
        const result = await api.explainTransaction(txInput);
        content.innerHTML = `
            <div style="margin-bottom: 16px; color: var(--text-primary);">
                <strong>Entity:</strong> ${txId}<br>
                <strong>Transaction Size:</strong> $${tx.amount.toFixed(2)}
            </div>
            ${result.explanation}
            <div style="margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--border-glass);">
                <div style="display:flex; justify-content: space-between; font-size: 11px;">
                    <span>RECOMMENDATION: <strong style="color:${isHighRisk?'var(--alert-red)':'var(--safe-green)'}">${result.recommended_action}</strong></span>
                    <span>CONFIDENCE: <strong>${result.confidence}</strong></span>
                </div>
            </div>
        `;
    } catch (e) {
        content.innerHTML = `<p style="color:var(--alert-red)">Error: ${e.message}</p>`;
    }
}

function setupManualChecker() {
    const form = document.getElementById('checkerForm');
    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const btn = form.querySelector('button');
        btn.disabled = true;
        btn.textContent = 'SCANNING...';

        const amount = parseFloat(document.getElementById('inputAmount').value) || 0;
        const time = parseFloat(document.getElementById('inputTime').value) || 0;
        const txInput = { Amount: amount, Time: time };

        try {
            const pred = await api.predictTransaction(txInput);
            const resultDiv = document.getElementById('checkerResult');
            resultDiv.style.display = 'block';

            const isHighRisk = pred.risk_score >= 0.5;
            const color = isHighRisk ? 'var(--alert-red)' : 'var(--safe-green)';

            resultDiv.innerHTML = `
                <div style="display:flex; justify-content: space-between; align-items:center;">
                    <div style="font-family:var(--font-heading); font-size:24px; color:${color}">
                        ${(pred.risk_score * 100).toFixed(1)}%
                    </div>
                    <span class="badge" style="color:${color}; border-color:${color}; background:transparent;">${pred.risk_level}</span>
                </div>
                <div class="risk-meter" style="margin-top:8px; height:2px;">
                    <div class="risk-meter-fill" style="width:${pred.risk_score * 100}%; background:${color}"></div>
                </div>
                <div style="font-size:10px; color:var(--text-muted); margin-top:8px; text-transform:uppercase;">
                    Top factor: ${pred.top_risk_factors[0]?.feature || 'N/A'}
                </div>
            `;
        } catch (e) {
            document.getElementById('checkerResult').style.display = 'block';
            document.getElementById('checkerResult').innerHTML = `<p style="color:var(--alert-red)">Error: ${e.message}</p>`;
        }

        btn.disabled = false;
        btn.textContent = 'RUN SCAN';
    });
}
