import yfinance as yf
import pandas as pd
import numpy as np
import os
from flask import Flask, render_template_string
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ================== CONFIGURATION ==================
ETF_DATA = {
    "BANKBEES.NS": "Nippon India Bank BeES", 
    "PSUBNKBEES.NS": "Nippon India PSU Bank BeES",
    "ITBEES.NS": "Nippon India IT BeES", 
    "PHARMABEES.NS": "Nippon India Pharma BeES", 
    "AUTOIETF.NS": "ICICI Prudential Nifty Auto ETF", 
    "FMCGIETF.NS": "ICICI Prudential Nifty FMCG ETF",
    "METALIETF.NS": "ICICI Prudential Nifty Metal ETF", 
    "CONSUMBEES.NS": "Nippon India ETF Consumption",
    "MOREALTY.NS": "Motilal Oswal Nifty Realty ETF", 
    "INFRABEES.NS": "Nippon India Infra BeES",
    "CPSEETF.NS": "CPSE ETF (Energy & PSUs)", 
    "OIL.NS": "Nippon India ETF Oil & Gas",
    "MODEFENCE.NS": "Motilal Oswal Nifty Defence Index ETF", 
    "EVINDIA.NS": "Mirae Asset Nifty EV ETF",
    "ALPHA.NS" : "Kotak Nifty Alpha 50 ETF", 
    "MOMENTUM.NS": "Motilal Oswal Momentum 30 ETF", 
    "MIDCAPETF.NS": "Mirae Asset Midcap 150 ETF", 
    "GOLDBEES.NS": "Nippon India ETF Gold BeES", 
}

TICKERS = list(ETF_DATA.keys())
BENCHMARK = "^CRSLDX" 
VIX_TICKER = "^INDIAVIX"

# ================== ANALYTICS ENGINE ==================

def calculate_curl(prices, benchmark):
    rs = prices.div(benchmark + 1e-9, axis=0) * 100
    rs_smooth = rs.ewm(span=3, adjust=False).mean()
    ratio = 100 + ((rs_smooth - rs_smooth.rolling(10).mean()) / (rs_smooth.rolling(10).std() + 1e-9))
    mom = 100 + ((ratio.diff() - ratio.diff().rolling(5).mean()) / (ratio.diff().rolling(5).std() + 1e-9))
    return mom.diff()

def get_engine_data():
    raw = yf.download(TICKERS + [BENCHMARK, VIX_TICKER], period="2y", interval="1d", progress=False)['Close'].ffill()
    vix = raw[VIX_TICKER].iloc[-1]
    m_data, w_data, d_data = raw.resample('ME').last(), raw.resample('W-FRI').last(), raw.dropna()
    
    m_curls = calculate_curl(m_data[TICKERS], m_data[BENCHMARK])
    w_curls = calculate_curl(w_data[TICKERS], w_data[BENCHMARK])
    d_curls = calculate_curl(d_data[TICKERS], d_data[BENCHMARK])

    results = []
    for t in TICKERS:
        mc, wc, dc = m_curls[t].iloc[-1], w_curls[t].iloc[-1], d_curls[t].iloc[-1]
        price, ema20 = d_data[t].iloc[-1], d_data[t].ewm(span=20).mean().iloc[-1]
        
        safe_l, safe_u = round(ema20, 2), round(ema20 * 1.03, 2)
        is_conv = (mc > 0 and wc > 0 and dc > 0)
        
        # --- ENHANCED EARLY WARNING LOGIC ---
        if vix > 21 and is_conv:
            logic, rec, color = "EARLY WARNING: Bull Trap Risk (High VIX)", "Wait/Caution", "warning"
        elif price > safe_u:
            logic, rec, color = "Overextended: High Pullback Risk", "Hold/Profit", "secondary"
        elif is_conv and safe_l <= price <= safe_u:
            logic, rec, color = "Optimal: Convergence + Safe Entry", "Strong Buy", "success"
        elif is_conv:
            logic, rec, color = "Momentum Active: Awaiting Pullback", "Accumulate", "info"
        else:
            logic, rec, color = "No Trend: Negative Momentum", "Avoid/Exit", "danger"

        results.append({
            "ticker": t, "name": ETF_DATA[t], "mc": round(mc, 2), "wc": round(wc, 2), "dc": round(dc, 2),
            "zone": f"{safe_l}-{safe_u}", "logic": logic, "rec": rec, "color": color, "is_conv": is_conv
        })
    return sorted(results, key=lambda x: x['mc'], reverse=True), round(vix, 2)

# ================== UI ==================

@app.route('/')
def index():
    data, vix = get_engine_data()
    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', sans-serif; }
            .container { max-width: 1500px; padding-top: 30px; }
            .table-container { background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }
            .table { color: #c9d1d9; margin-bottom: 0; border-color: #30363d; }
            th { background: #21262d !important; color: #8b949e !important; text-transform: uppercase; font-size: 0.7rem; }
            .ticker-tag { background: #30363d; color: #58a6ff; padding: 2px 8px; border-radius: 4px; font-family: monospace; font-weight: bold; }
            .filter-box { background: #0d1117; color: white; border: 1px solid #30363d; border-radius: 4px; padding: 5px; font-size: 0.85rem; }
        </style>
    </head>
    <body class="container">
        <div class="mb-4 d-flex justify-content-between align-items-center">
            <div>
                <h2 class="text-white fw-bold mb-0">RRG STRATEGY | ALPHA ENGINE</h2>
                <p class="text-muted small">VIX-Aware Momentum & Safe Entry Analytics</p>
            </div>
            <div class="d-flex align-items-center gap-3">
                <div class="text-end me-3">
                    <span class="badge {{ 'bg-danger' if vix > 20 else 'bg-success' }} p-2">INDIA VIX: {{ vix }}</span>
                </div>
                <select id="adviceFilter" class="filter-box" onchange="filterTable()">
                    <option value="all">🔍 All Advice</option>
                    <option value="Strong Buy">✅ Strong Buy</option>
                    <option value="Wait/Caution">⚠️ Wait/Caution</option>
                    <option value="Accumulate">🔹 Accumulate</option>
                    <option value="Hold/Profit">🟡 Overextended</option>
                    <option value="Avoid/Exit">❌ Avoid/Exit</option>
                </select>
            </div>
        </div>

        <div class="table-container">
            <table class="table table-hover align-middle text-center" id="rrgTable">
                <thead>
                    <tr>
                        <th class="text-start ps-3">ETF & SYMBOL</th>
                        <th>M-CURL</th><th>W-CURL</th><th>D-CURL</th>
                        <th>SAFE ZONE</th><th class="text-start">LOGIC & EARLY WARNING</th><th>ADVICE</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in data %}
                    <tr style="{{ 'background: rgba(56, 139, 253, 0.05);' if row.is_conv else '' }}">
                        <td class="text-start ps-3">
                            <span class="ticker-tag">{{ row.ticker }}</span><br>
                            <small class="text-muted">{{ row.name }}</small>
                        </td>
                        <td class="{{ 'text-success' if row.mc > 0 else 'text-danger' }} fw-bold">{{ row.mc }}</td>
                        <td class="{{ 'text-success' if row.wc > 0 else 'text-danger' }} fw-bold">{{ row.wc }}</td>
                        <td class="{{ 'text-success' if row.dc > 0 else 'text-danger' }} fw-bold">{{ row.dc }}</td>
                        <td style="color: #f2cc60; font-family: monospace;">{{ row.zone }}</td>
                        <td class="text-start small text-muted">{{ row.logic }}</td>
                        <td class="pe-3"><span class="badge bg-{{ row.color }} w-100 p-2 advice-text">{{ row.rec }}</span></td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>

        <script>
            function filterTable() {
                const filter = document.getElementById('adviceFilter').value.toUpperCase();
                const rows = document.getElementById('rrgTable').getElementsByTagName('tr');
                
                for (let i = 1; i < rows.length; i++) {
                    const adviceCell = rows[i].querySelector('.advice-text');
                    if (adviceCell) {
                        const text = adviceCell.textContent || adviceCell.innerText;
                        if (filter === "ALL" || text.toUpperCase().indexOf(filter) > -1) {
                            rows[i].style.display = "";
                        } else {
                            rows[i].style.display = "none";
                        }
                    }
                }
            }
        </script>
    </body>
    </html>
    """
    return render_template_string(html, data=data, vix=vix)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
