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
    """Calculates Momentum Velocity (2nd Derivative of RS)"""
    rs = prices.div(benchmark + 1e-9, axis=0) * 100
    rs_smooth = rs.ewm(span=3, adjust=False).mean()
    ratio = 100 + ((rs_smooth - rs_smooth.rolling(10).mean()) / (rs_smooth.rolling(10).std() + 1e-9))
    mom = 100 + ((ratio.diff() - ratio.diff().rolling(5).mean()) / (ratio.diff().rolling(5).std() + 1e-9))
    return mom.diff()

def get_engine_data():
    # Fetch Data
    raw_all = yf.download(TICKERS + [BENCHMARK, VIX_TICKER], period="2y", interval="1d", progress=False)
    raw_close = raw_all['Close'].ffill()
    raw_vol = raw_all['Volume'].ffill()
    
    vix = float(raw_close[VIX_TICKER].iloc[-1])
    
    # Resampling
    m_data = raw_close.resample('ME').last()
    w_data = raw_close.resample('W-FRI').last()
    d_data = raw_close.dropna()

    # Curls
    m_curls = calculate_curl(m_data[TICKERS], m_data[BENCHMARK])
    w_curls = calculate_curl(w_data[TICKERS], w_data[BENCHMARK])
    d_curls = calculate_curl(d_data[TICKERS], d_data[BENCHMARK])

    results = []
    for t in TICKERS:
        # Momentum Values
        mc, wc, dc = m_curls[t].iloc[-1], w_curls[t].iloc[-1], d_curls[t].iloc[-1]
        mc_p, wc_p, dc_p = m_curls[t].iloc[-2], w_curls[t].iloc[-2], d_curls[t].iloc[-2]
        
        m_trend = "↑" if mc > mc_p else "↓"
        w_trend = "↑" if wc > wc_p else "↓"
        d_trend = "↑" if dc > dc_p else "↓"

        # --- BUYING VOLUME LOGIC ---
        # Net Volume: positive on 'Up' days, negative on 'Down' days
        price_change = raw_close[t].diff()
        net_vol = raw_vol[t].where(price_change > 0, -raw_vol[t])
        buy_bias_5d = net_vol.rolling(window=5).sum().iloc[-1]
        vol_ratio = round(raw_vol[t].iloc[-1] / (raw_vol[t].rolling(20).mean().iloc[-1] + 1e-9), 2)
        
        # Identification of "Institutional Accumulation" (Price up on high relative volume)
        is_buying_dominant = bool(buy_bias_5d > 0)

        # Price vs EMA 20 (Safe Zone)
        price, ema20 = d_data[t].iloc[-1], d_data[t].ewm(span=20).mean().iloc[-1]
        safe_l, safe_u = round(ema20, 2), round(ema20 * 1.03, 2)
        
        is_conv = bool(mc > 0 and wc > 0 and dc > 0)
        
        # --- LOGIC HIERARCHY ---
        if vix > 22:
            logic, rec, color = "VIX ALERT: Market risk high. Exit to Cash.", "Wait/Caution", "warning"
        elif is_conv and safe_l <= price <= safe_u and is_buying_dominant:
            logic, rec, color = f"STRONG BUY: Triple Conv + Safe Entry + Buying Vol ({vol_ratio}x).", "Strong Buy", "success"
        elif is_conv and safe_l <= price <= safe_u and not is_buying_dominant:
            logic, rec, color = f"ACCUMULATE: Momentum is up, but net selling volume detected. Buy small.", "Accumulate", "info"
        elif is_conv and price > safe_u:
            logic, rec, color = "OVEREXTENDED: Price too high above EMA 20. Wait for pullback.", "Hold/Profit", "secondary"
        elif mc > 0 and wc > 0 and dc < 0:
            logic, rec, color = "DECAY ALERT: Short-term trend failing. Tighten SL or Exit.", "Avoid/Exit", "danger"
        else:
            logic, rec, color = "NO TREND: Sector is underperforming benchmark.", "Avoid/Exit", "danger"

        results.append({
            "ticker": t, "name": ETF_DATA[t], 
            "mc": round(float(mc), 2), "mt": m_trend,
            "wc": round(float(wc), 2), "wt": w_trend,
            "dc": round(float(dc), 2), "dt": d_trend,
            "vol": vol_ratio, "buy_bias": "Positive" if is_buying_dominant else "Negative",
            "zone": f"{safe_l}-{safe_u}", "logic": logic, "rec": rec, "color": color
        })
    
    return sorted(results, key=lambda x: x['mc'], reverse=True), round(vix, 2)

# ================== ROUTES ==================

@app.route('/api/signals')
def api_signals():
    try:
        data, vix = get_engine_data()
        # Exporting Best Buys and Decay signals for Automation
        relevant = [row for row in data if row['rec'] in ["Strong Buy", "Avoid/Exit"]]
        return jsonify({
            "vix": vix,
            "count": len(relevant),
            "signals": relevant,
            "timestamp": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/')
def index():
    data, vix = get_engine_data()
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { background: #0d1117; color: #c9d1d9; font-size: 0.9rem; }
            .card { background: #161b22; border: 1px solid #30363d; }
            .table { color: #c9d1d9; }
            th { color: #8b949e; text-transform: uppercase; font-size: 0.7rem; }
            .ticker { color: #58a6ff; font-family: monospace; font-weight: bold; }
            .positive { color: #3fb950; } .negative { color: #f85149; }
        </style>
        <title>Alpha Engine | Volume-Based</title>
    </head>
    <body class="container py-4">
        <div class="d-flex justify-content-between mb-4">
            <h3 class="fw-bold">ALPHA ENGINE <small class="text-muted">v3.0 (Buying Volume Logic)</small></h3>
            <span class="badge {{ 'bg-danger' if vix > 22 else 'bg-success' }} p-2">VIX: {{ vix }}</span>
        </div>
        <div class="card p-3">
            <table class="table table-hover">
                <thead>
                    <tr>
                        <th>ETF</th><th>M-CURL</th><th>W-CURL</th><th>D-CURL</th>
                        <th>Vol (20D)</th><th>Buy Bias</th><th>Safe Zone</th><th>Advice</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in data %}
                    <tr>
                        <td><span class="ticker">{{ row.ticker }}</span><br><small>{{ row.name }}</small></td>
                        <td class="{{ 'positive' if row.mc > 0 else 'negative' }}">{{ row.mc }} {{ row.mt }}</td>
                        <td class="{{ 'positive' if row.wc > 0 else 'negative' }}">{{ row.wc }} {{ row.wt }}</td>
                        <td class="{{ 'positive' if row.dc > 0 else 'negative' }}">{{ row.dc }} {{ row.dt }}</td>
                        <td>{{ row.vol }}x</td>
                        <td class="{{ 'positive' if row.buy_bias == 'Positive' else 'negative' }}">{{ row.buy_bias }}</td>
                        <td class="text-warning">{{ row.zone }}</td>
                        <td><span class="badge bg-{{ row.color }} w-100">{{ row.rec }}</span><br>
                            <small class="text-muted" style="font-size: 0.7rem;">{{ row.logic }}</small></td>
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
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 8080)))
