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
    "ALPHA.NS" : "Kotak Nifty Alpha 50 ETF", 
    "MOMENTUM.NS": "Motilal Oswal Momentum 30 ETF", 
    "MIDCAPETF.NS": "Mirae Asset Midcap 150 ETF", 
    "EVINDIA.NS": "Mirae Asset Nifty EV & New Mobility ETF"
}

TICKERS = list(ETF_DATA.keys())
BENCHMARK = "^CRSLDX" 
VIX_TICKER = "^INDIAVIX"

# Aggressor Parameters
DECAY_THRESHOLD = -0.4
ENTRY_VELOCITY = 0.3
SAFE_UPPER_BOUND = 1.08  
PARABOLIC_CAP = 1.12     

# ================== ANALYTICS ENGINE ==================

def calculate_curl(prices, benchmark, span=3):
    rs = prices.div(benchmark + 1e-9, axis=0) * 100
    rs_smooth = rs.ewm(span=span, adjust=False).mean()
    ratio = 100 + ((rs_smooth - rs_smooth.rolling(10).mean()) / (rs_smooth.rolling(10).std() + 1e-9))
    mom = 100 + ((ratio.diff() - ratio.diff().rolling(5).mean()) / (ratio.diff().rolling(5).std() + 1e-9))
    return mom.diff()

def get_engine_data():
    raw_all = yf.download(TICKERS + [BENCHMARK, VIX_TICKER], period="2y", interval="1d", progress=False)
    raw_close = raw_all['Close'].ffill().dropna()
    raw_vol = raw_all['Volume'].ffill()
    
    vix = float(raw_close[VIX_TICKER].iloc[-1])
    
    q_curls = calculate_curl(raw_close[TICKERS], raw_close[BENCHMARK], span=65)
    m_curls = calculate_curl(raw_close[TICKERS], raw_close[BENCHMARK], span=20)
    w_curls = calculate_curl(raw_close[TICKERS], raw_close[BENCHMARK], span=5)  
    d_curls = calculate_curl(raw_close[TICKERS], raw_close[BENCHMARK], span=3)  
    
    results = []
    for t in TICKERS:
        qc, mc, wc, dc = float(q_curls[t].iloc[-1]), float(m_curls[t].iloc[-1]), float(w_curls[t].iloc[-1]), float(d_curls[t].iloc[-1])
        qc_p, mc_p, wc_p, dc_p = float(q_curls[t].iloc[-2]), float(m_curls[t].iloc[-2]), float(w_curls[t].iloc[-2]), float(d_curls[t].iloc[-2])
        
        qa, ma, wa, da = ("↑" if qc > qc_p else "↓"), ("↑" if mc > mc_p else "↓"), ("↑" if wc > wc_p else "↓"), ("↑" if dc > dc_p else "↓")
        
        curr_vol = raw_vol[t].iloc[-1]
        avg_vol = raw_vol[t].rolling(20).mean().iloc[-1]
        vol_ratio = round(float(curr_vol / (avg_vol + 1e-9)), 2) if not np.isnan(avg_vol) else 0.0
        
        price = float(raw_close[t].iloc[-1])
        ema20 = float(raw_close[t].ewm(span=20, adjust=False).mean().iloc[-1])
        
        r_min, r_max = round(ema20, 2), round(ema20 * SAFE_UPPER_BOUND, 2)
        exit_p = round(ema20 * PARABOLIC_CAP, 2)
        dist_from_ema = price / ema20
        upside = round(((exit_p / price) - 1) * 100, 2)
        
        base_prob = 52
        if dc > 0.4: base_prob += 10
        if vol_ratio > 1.3: base_prob += 10
        prob_val = min(max(base_prob, 8), 94)

        exit_triggered = False
        if dist_from_ema >= PARABOLIC_CAP:
            rec, color, exit_triggered = "PARABOLIC EXIT", "danger", True
        elif dc < DECAY_THRESHOLD and dist_from_ema > 1.05:
            rec, color, exit_triggered = "MOMENTUM DECAY", "warning", True
        elif (dc > ENTRY_VELOCITY and dc > dc_p) and (price <= r_max):
            rec, color = "STRONG BUY", "success"
        else:
            rec, color = "HOLD / NEUTRAL", "secondary"

        results.append({
            "ticker": t, "name": ETF_DATA[t], "price": f"₹{price:,.2f}",
            "qc": round(qc, 2), "qa": qa, "mc": round(mc, 2), "ma": ma,
            "wc": round(wc, 2), "wa": wa, "dc": round(dc, 2), "da": da,
            "vol": vol_ratio if vol_ratio > 0 else "N/A", 
            "entry_range": f"₹{r_min} - ₹{r_max}", "exit_target": f"₹{exit_p}",
            "exit_triggered": exit_triggered, "upside": upside, "prob": prob_val,
            "rec": rec, "color": color
        })
    
    return sorted(results, key=lambda x: x['mc'], reverse=True), round(vix, 2)

# ================== ROUTES ==================

@app.route('/api/signals')
def api_signals():
    data, vix = get_engine_data()
    return jsonify({"vix": vix, "timestamp": pd.Timestamp.now().isoformat(), "signals": data})

@app.route('/')
def index():
    try:
        data, vix = get_engine_data()
        html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                body { background-color: #ffffff; color: #1a1d2e; font-family: 'Inter', sans-serif; font-size: 0.85rem; }
                .container-fluid { max-width: 1500px; padding: 2rem; }
                .terminal-card { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }
                .vix-badge { background: #dc3545; color: white; padding: 8px 15px; border-radius: 50px; font-weight: bold; }
                .table { color: #1a1d2e; margin-bottom: 0; }
                .table thead th { background: #e9ecef; border-bottom: 2px solid #dee2e6; color: #495057; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px; padding: 15px; }
                .table tbody tr { border-bottom: 1px solid #dee2e6; transition: 0.2s; }
                .table tbody tr:hover { background: #f1f3f5; }
                
                .ticker-cell { font-family: 'JetBrains Mono', monospace; color: #0d6efd; font-weight: 700; font-size: 1.05rem; display: block; margin-bottom: 4px; }
                
                .price-tag { 
                    display: inline-block;
                    background: #212529; 
                    color: #20c997; 
                    padding: 2px 10px; 
                    border-radius: 4px; 
                    font-weight: 800; 
                    font-size: 0.9rem; 
                    margin-bottom: 4px;
                    font-family: 'JetBrains Mono', monospace;
                }

                .pill { padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: bold; margin: 0 2px; }
                .pill-up { background: #d1e7dd; color: #0f5132; }
                .pill-down { background: #f8d7da; color: #842029; }
                
                .vol-chip { background: #343a40; color: #ffffff; padding: 4px 10px; border-radius: 6px; font-weight: bold; font-size: 0.85rem; }
                .vol-na { background: #ffc107 !important; color: #000 !important; }
                
                .progress { background: #dee2e6; height: 8px; border-radius: 10px; margin-top: 5px; }
                .progress-bar-prob { background: #0d6efd; }
                .exit-row { background: rgba(220, 53, 69, 0.05) !important; }
                .btn-api { border: 1px solid #dee2e6; color: #6c757d; font-size: 0.75rem; text-decoration: none; padding: 5px 12px; border-radius: 6px; background: #fff; }
                .btn-api:hover { background: #e9ecef; color: #212529; }
                .text-range { color: #055160; font-weight: 700; }
                .text-target { color: #6c757d; font-weight: 600; }
            </style>
            <title>Alpha Aggressor v10.1 Light</title>
        </head>
        <body>
            <div class="container-fluid">
                <div class="d-flex justify-content-between align-items-center mb-4">
                    <div>
                        <h2 class="fw-bold mb-0" style="color: #212529;">ALPHA AGGRESSOR <span style="color: #0d6efd;">v10.1</span></h2>
                        <p class="text-muted mb-0">Multi-Timeframe Curl Engine • Light Mode</p>
                    </div>
                    <div class="text-end">
                        <a href="/api/signals" class="btn-api me-3">View API JSON</a>
                        <span class="vix-badge">INDIA VIX: {{ vix }}</span>
                    </div>
                </div>

                <div class="terminal-card">
                    <table class="table table-borderless align-middle">
                        <thead>
                            <tr>
                                <th>Instrument / Price</th>
                                <th>MTF Curl Chain (Q/M/W/D)</th>
                                <th>Vol Ratio</th>
                                <th>Buy Range</th>
                                <th>Exit Target</th>
                                <th>Potential</th>
                                <th width="150">Confidence</th>
                                <th class="text-center">Signal Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for row in data %}
                            <tr class="{{ 'exit-row' if row.exit_triggered else '' }}">
                                <td>
                                    <span class="ticker-cell">{{ row.ticker }}</span>
                                    <span class="price-tag">{{ row.price }}</span><br>
                                    <small class="text-muted" style="font-size: 0.7rem;">{{ row.name }}</small>
                                </td>
                                <td>
                                    <span class="pill {{ 'pill-up' if row.qa == '↑' else 'pill-down' }}">{{ row.qc }} {{ row.qa }}</span>
                                    <span class="pill {{ 'pill-up' if row.ma == '↑' else 'pill-down' }}">{{ row.mc }} {{ row.ma }}</span>
                                    <span class="pill {{ 'pill-up' if row.wa == '↑' else 'pill-down' }}">{{ row.wc }} {{ row.wa }}</span>
                                    <span class="pill {{ 'pill-up' if row.da == '↑' else 'pill-down' }}">{{ row.dc }} {{ row.da }}</span>
                                </td>
                                <td><div class="vol-chip {{ 'vol-na' if row.vol == 'N/A' else '' }}">{{ row.vol }}{{ 'x' if row.vol != 'N/A' else '' }}</div></td>
                                <td class="text-range">{{ row.entry_range }}</td>
                                <td class="text-target">{{ row.exit_target }}</td>
                                <td><span class="fw-bold {{ 'text-success' if row.upside > 0 else 'text-danger' }}">{{ row.upside }}%</span></td>
                                <td>
                                    <div class="d-flex justify-content-between mb-1" style="font-size: 0.65rem;"><strong>{{ row.prob }}%</strong></div>
                                    <div class="progress"><div class="progress-bar progress-bar-prob" style="width: {{ row.prob }}%"></div></div>
                                </td>
                                <td class="text-center"><span class="badge bg-{{ row.color }} py-2 px-3 w-100">{{ row.rec }}</span></td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </body>
        </html>
        """
        return render_template_string(html, data=data, vix=vix)
    except Exception as e:
        return f"System Error: {str(e)}"

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
