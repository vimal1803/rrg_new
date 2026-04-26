import yfinance as yf
import pandas as pd
import numpy as np
import os
from flask import Flask, render_template_string, jsonify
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
    vix = float(raw[VIX_TICKER].iloc[-1])
    m_data, w_data, d_data = raw.resample('ME').last(), raw.resample('W-FRI').last(), raw.dropna()
    
    m_curls = calculate_curl(m_data[TICKERS], m_data[BENCHMARK])
    w_curls = calculate_curl(w_data[TICKERS], w_data[BENCHMARK])
    d_curls = calculate_curl(d_data[TICKERS], d_data[BENCHMARK])

    results = []
    for t in TICKERS:
        mc, wc, dc = m_curls[t].iloc[-1], w_curls[t].iloc[-1], d_curls[t].iloc[-1]
        mc_p, wc_p, dc_p = m_curls[t].iloc[-2], w_curls[t].iloc[-2], d_curls[t].iloc[-2]
        
        m_trend = "↑" if mc > mc_p else "↓"
        w_trend = "↑" if wc > wc_p else "↓"
        d_trend = "↑" if dc > dc_p else "↓"

        price, ema20 = d_data[t].iloc[-1], d_data[t].ewm(span=20).mean().iloc[-1]
        safe_l, safe_u = round(ema20, 2), round(ema20 * 1.03, 2)
        
        is_conv = bool(mc > 0 and wc > 0 and dc > 0)
        
        # --- LOGIC HIERARCHY ---
        if vix > 22:
            logic, rec, color = "VIX RISK: High volatility. Protection mode.", "Wait/Caution", "warning"
        elif is_conv and safe_l <= price <= safe_u and dc > dc_p:
            logic, rec, color = "OPTIMAL: Triple Conv + Rising Trend + Safe Entry.", "Strong Buy", "success"
        elif is_conv and price > safe_u:
            logic, rec, color = "OVEREXTENDED: Price far from EMA.", "Hold/Profit", "secondary"
        elif is_conv:
            logic, rec, color = "MOMENTUM ACTIVE: Consolidation phase.", "Accumulate", "info"
        elif mc > 0 and wc > 0 and dc < 0:
            logic, rec, color = "DANGER: Momentum decaying.", "Avoid/Exit", "danger"
        else:
            logic, rec, color = "NO TREND: Negative momentum.", "Avoid/Exit", "danger"

        results.append({
            "ticker": t, 
            "name": ETF_DATA[t], 
            "mc": round(float(mc), 2), "mt": m_trend,
            "wc": round(float(wc), 2), "wt": w_trend,
            "dc": round(float(dc), 2), "dt": d_trend,
            "zone": f"{safe_l}-{safe_u}", 
            "logic": logic, 
            "rec": rec, 
            "color": color, 
            "is_conv": is_conv
        })
    return sorted(results, key=lambda x: x['mc'], reverse=True), round(vix, 2)

# ================== API: BEST BUY FILTER ONLY ==================

@app.route('/api/signals')
def api_signals():
    try:
        data, vix = get_engine_data()
        # FILTER: Only include "Strong Buy" signals
        best_buys = [row for row in data if row['rec'] == "Strong Buy"]
        
        return jsonify({
            "vix": vix,
            "best_buy_count": len(best_buys),
            "signals": best_buys,
            "timestamp": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
        })
    except Exception as e:
        return jsonify({"status": "Error", "message": str(e)}), 500

# ================== WEB UI (RETAINS ALL DATA) ==================

@app.route('/')
def index():
    data, vix = get_engine_data()
    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', sans-serif; }
            .container { max-width: 1400px; padding-top: 30px; }
            .table-container { background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }
            .table { color: #c9d1d9; border-color: #30363d; }
            th { background: #21262d !important; color: #8b949e !important; text-transform: uppercase; font-size: 0.75rem; }
            .ticker-tag { background: #30363d; color: #58a6ff; padding: 2px 8px; border-radius: 4px; font-family: monospace; font-weight: bold; }
            .trend-icon { font-size: 0.8rem; margin-left: 4px; opacity: 0.8; }
        </style>
        <title>Alpha Engine</title>
    </head>
    <body class="container">
        <div class="mb-4 d-flex justify-content-between align-items-center">
            <div>
                <h2 class="text-white fw-bold mb-0">ALPHA ENGINE | HYBRID</h2>
                <p class="text-muted small">Apple Shortcut API (Best Buys Only): <code>/api/signals</code></p>
            </div>
            <span class="badge {{ 'bg-danger' if vix > 22 else 'bg-success' }} p-2 fs-6">VIX: {{ vix }}</span>
        </div>

        <div class="table-container">
            <table class="table table-hover align-middle text-center">
                <thead>
                    <tr>
                        <th class="text-start ps-4">ETF</th>
                        <th>M-CURL</th><th>W-CURL</th><th>D-CURL</th>
                        <th>SAFE ZONE</th><th class="text-start">LOGIC & EARLY WARNING</th><th>ADVICE</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in data %}
                    <tr style="{{ 'background: rgba(56, 139, 253, 0.04);' if row.rec == 'Strong Buy' else '' }}">
                        <td class="text-start ps-4">
                            <span class="ticker-tag">{{ row.ticker }}</span><br>
                            <small class="text-muted">{{ row.name }}</small>
                        </td>
                        <td class="{{ 'text-success' if row.mc > 0 else 'text-danger' }}">{{ row.mc }} {{ row.mt }}</td>
                        <td class="{{ 'text-success' if row.wc > 0 else 'text-danger' }}">{{ row.wc }} {{ row.wt }}</td>
                        <td class="{{ 'text-success' if row.dc > 0 else 'text-danger' }}">{{ row.dc }} {{ row.dt }}</td>
                        <td style="color: #f2cc60;">{{ row.zone }}</td>
                        <td class="text-start small text-muted">{{ row.logic }}</td>
                        <td class="pe-4"><span class="badge bg-{{ row.color }} w-100 p-2">{{ row.rec }}</span></td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </body>
    </html>
    """
    return render_template_string(html, data=data, vix=vix)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
