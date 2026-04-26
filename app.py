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
    "INFRABEES.NS": "Nippon India ETF Infra BeES",
    "CPSEETF.NS": "CPSE ETF (Energy & PSUs)", 
    "OIL.NS": "Nippon India ETF Oil & Gas",
    "MODEFENCE.NS": "Motilal Oswal Nifty Defence Index ETF", 
    "EVINDIA.NS": "Mirae Asset Nifty EV & New Age Auto ETF",
    "ALPHA.NS" : "Kotak Nifty Alpha 50 ETF", 
    "MOMENTUM.NS": "Motilal Oswal Nifty 200 Momentum 30 ETF", 
    "MIDCAPETF.NS": "Mirae Asset Nifty Midcap 150 ETF", 
    "GOLDBEES.NS": "Nippon India ETF Gold BeES", 
}

TICKERS = list(ETF_DATA.keys())
BENCHMARK = "^CRSLDX" 

# ================== ANALYTICS & BACKTEST ==================

def calculate_curl(prices, benchmark):
    rs = prices.div(benchmark + 1e-9, axis=0) * 100
    rs_smooth = rs.ewm(span=3, adjust=False).mean()
    ratio = 100 + ((rs_smooth - rs_smooth.rolling(10).mean()) / (rs_smooth.rolling(10).std() + 1e-9))
    mom = 100 + ((ratio.diff() - ratio.diff().rolling(5).mean()) / (ratio.diff().rolling(5).std() + 1e-9))
    return mom.diff()

def run_backtest(prices, signals):
    fwd_ret = prices.pct_change(5).shift(-5)
    sig_returns = fwd_ret[signals > 0].dropna()
    if len(sig_returns) == 0: return 50.0, 1.0
    win_rate = (sig_returns > 0).sum() / len(sig_returns) * 100
    avg_gain = sig_returns[sig_returns > 0].mean()
    avg_loss = abs(sig_returns[sig_returns < 0].mean())
    pf = (win_rate/100 * avg_gain) / ((1 - win_rate/100) * avg_loss + 1e-9)
    return round(win_rate, 1), round(pf, 2)

def get_engine_data():
    raw = yf.download(TICKERS + [BENCHMARK], period="2y", interval="1d", progress=False)['Close'].ffill()
    m_data, w_data, d_data = raw.resample('ME').last(), raw.resample('W-FRI').last(), raw.dropna()
    
    m_curls = calculate_curl(m_data, m_data[BENCHMARK])
    w_curls = calculate_curl(w_data, w_data[BENCHMARK])
    d_curls = calculate_curl(d_data, d_data[BENCHMARK])

    results = []
    for t in TICKERS:
        mc, wc, dc = m_curls[t].iloc[-1], w_curls[t].iloc[-1], d_curls[t].iloc[-1]
        win_rate, pf = run_backtest(d_data[t], d_curls[t])
        
        is_conv = (mc > 0 and wc > 0 and dc > 0)
        ema_20 = d_data[t].ewm(span=20).mean().iloc[-1]
        
        if is_conv and d_data[t].iloc[-1] > ema_20:
            rec, color = "Strong Buy", "success"
        elif (wc > 0 or mc > 0) and d_data[t].iloc[-1] > ema_20:
            rec, color = "Accumulate", "info"
        else:
            rec, color = "Avoid/Exit", "danger"

        results.append({
            "ticker": t, "name": ETF_DATA[t], "mc": round(mc, 2), "wc": round(wc, 2), "dc": round(dc, 2),
            "score": round((mc*2)+(wc*3)+(dc*4), 2), "win_rate": win_rate, "pf": pf, 
            "rec": rec, "color": color, "is_conv": is_conv
        })
    return sorted(results, key=lambda x: x['score'], reverse=True)

# ================== UI ==================

@app.route('/')
def index():
    data = get_engine_data()
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { background: #0d1117; color: #c9d1d9; font-family: sans-serif; }
            .container { max-width: 1200px; padding-top: 30px; }
            .table-container { background: #161b22; border: 1px solid #30363d; border-radius: 8px; }
            .ticker-tag { background: #30363d; color: #e6edf3; padding: 2px 8px; border-radius: 4px; font-family: monospace; }
            .curl-pos { color: #3fb950; font-weight: bold; }
            .curl-neg { color: #f85149; font-weight: bold; }
            .conv-row { background: rgba(56, 139, 253, 0.1) !important; }
        </style>
    </head>
    <body class="container">
        <h2 class="text-white fw-bold mb-4">ATLANTIS | RAILWAY DEPLOYED</h2>
        <div class="table-container p-3">
            <table class="table table-dark table-hover text-center">
                <thead>
                    <tr>
                        <th class="text-start">ETF</th><th>M-CURL</th><th>W-CURL</th><th>D-CURL</th><th>WIN%</th><th>PF</th><th>ADVICE</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in data %}
                    <tr class="{{ 'conv-row' if row.is_conv }}">
                        <td class="text-start"><span class="ticker-tag">{{ row.ticker }}</span><br><small>{{ row.name }}</small></td>
                        <td class="{{ 'curl-pos' if row.mc > 0 else 'curl-neg' }}">{{ row.mc }}</td>
                        <td class="{{ 'curl-pos' if row.wc > 0 else 'curl-neg' }}">{{ row.wc }}</td>
                        <td class="{{ 'curl-pos' if row.dc > 0 else 'curl-neg' }}">{{ row.dc }}</td>
                        <td>{{ row.win_rate }}%</td>
                        <td>{{ row.pf }}</td>
                        <td><span class="badge bg-{{ row.color }}">{{ row.rec }}</span></td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </body>
    </html>
    """
    return render_template_string(html, data=data)

if __name__ == '__main__':
    # Railway provides the port via environment variable
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
