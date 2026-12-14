import os, time, sqlite3, hashlib, hmac, requests
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types

st.set_page_config(page_title="7D Autonomous Quant Core V2.0", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.stApp{background:#070b14;color:#f3f4f6}.box-blue{background:#111c33;border:1.5px solid #3b82f6;border-radius:12px;padding:15px;margin:10px 0;direction:rtl;text-align:right}.box-purple{background:#18133b;border:1.5px solid #8b5cf6;border-radius:12px;padding:15px;margin:10px 0;direction:rtl;text-align:right}.box-guard{background:#0f2922;border:1.5px solid #10b981;border-radius:12px;padding:12px;margin:8px 0;direction:rtl;text-align:right}.box-alert{background:#331118;border:1.5px solid #ef4444;border-radius:12px;padding:12px;margin:8px 0;direction:rtl;text-align:right}.stButton>button{width:100%;border-radius:10px;font-weight:bold;min-height:46px}div[data-testid='stChatMessage']{direction:rtl;text-align:right;background:#111827;border-radius:10px;padding:10px}</style>", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
twelve_key = st.secrets.get("TWELVE_DATA_API_KEY", os.environ.get("TWELVE_DATA_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في Secrets.")
    st.stop()

@st.cache_resource
def get_client():
    return genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})

ASSETS = {
    "الذهب الفوري (XAU/USD)": ("TWELVE", "XAU/USD", "GC=F", "OANDA:XAUUSD", "DX-Y.NYB", "XAUUSD spot gold price USD right now"),
    "الذهب الآجل (Gold Futures)": ("TWELVE", "XAU/USD", "GC=F", "COMEX:GC1!", "DX-Y.NYB", "Gold futures GC price USD right now"),
    "النفط الخام (WTI Oil)": ("TWELVE", "WTI/USD", "CL=F", "TVC:USOIL", "DX-Y.NYB", "WTI crude oil spot price USD right now"),
    "اليورو / دولار (EUR/USD)": ("TWELVE", "EUR/USD", "6E=F", "FX:EURUSD", "DX-Y.NYB", "EURUSD live exchange rate right now"),
    "الباوند / دولار (GBP/USD)": ("TWELVE", "GBP/USD", "6B=F", "FX:GBPUSD", "DX-Y.NYB", "GBPUSD live exchange rate right now"),
    "الدولار / ين (USD/JPY)": ("TWELVE", "USD/JPY", "6J=F", "FX:USDJPY", "^TNX", "USDJPY live exchange rate right now"),
    "بيتكوين (BTC/USD)": ("BINANCE", "BTCUSDT", "BTC-USD", "BINANCE:BTCUSDT", "NQ=F", "Bitcoin BTC live price USD right now"),
    "إيثيريوم (ETH/USD)": ("BINANCE", "ETHUSDT", "ETH-USD", "BINANCE:ETHUSDT", "BTC-USD", "Ethereum ETH live price USD right now"),
    "ناسداك (NASDAQ 100)": ("TWELVE", "QQQ", "NQ=F", "CAPITALCOM:US100", "^TNX", "NASDAQ 100 index live level right now"),
    "إنفيديا (NVIDIA)": ("TWELVE", "NVDA", "NVDA", "NASDAQ:NVDA", "NQ=F", "NVIDIA NVDA live stock price right now")
}

@st.cache_data(ttl=12)
def get_true_live_price(provider: str, live_sym: str) -> tuple:
    try:
        if provider == "BINANCE":
            p = float(requests.get(f"https://api.binance.com/api/v3/ticker/price?symbol={live_sym}", timeout=2).json().get("price", 0))
            if p > 0: return p, "Binance Live ⚡"
        elif provider == "TWELVE" and twelve_key:
            p = float(requests.get(f"https://api.twelvedata.com/price?symbol={live_sym}&apikey={twelve_key}", timeout=2).json().get("price", 0))
            if p > 0: return p, "TwelveData Spot ⚡"
    except Exception: pass
    return 0.0, "Fallback"

class SelfLearningEngine:
    def __init__(self, db_path="quant_memory_v2.db"):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS shadow_trades (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, asset TEXT, regime TEXT, strategy TEXT, direction TEXT, entry REAL, tp REAL, sl REAL, status TEXT DEFAULT 'OPEN', pnl_r REAL DEFAULT 0.0)")
            conn.execute("CREATE TABLE IF NOT EXISTS strategy_weights (strategy TEXT PRIMARY KEY, alpha REAL DEFAULT 2.0, beta REAL DEFAULT 2.0)")
            for s in ["MeanReversion", "TrendMomentum", "LiquidityTrap"]:
                conn.execute("INSERT OR IGNORE INTO strategy_weights (strategy, alpha, beta) VALUES (?, 2.0, 2.0)", (s,))

    def log_shadow_signal(self, asset, regime, strategy, direction, entry, tp, sl):
        if "عرضي" in direction or "انتظار" in direction or entry <= 0: return
        now_ts = int(time.time())
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT ts FROM shadow_trades WHERE asset=? ORDER BY id DESC LIMIT 1", (asset,)).fetchone()
            if row and (now_ts - row[0]) < 720: return
            conn.execute("INSERT INTO shadow_trades (ts, asset, regime, strategy, direction, entry, tp, sl) VALUES (?,?,?,?,?,?,?,?)", (now_ts, asset, regime, strategy, direction, entry, tp, sl))

    def evaluate_and_learn(self, current_prices: dict):
        now_ts = int(time.time())
        with sqlite3.connect(self.db_path) as conn:
            for tid, ts, asset, strat, d_str, entry, tp, sl in conn.execute("SELECT id, ts, asset, strategy, direction, entry, tp, sl FROM shadow_trades WHERE status='OPEN'").fetchall():
                curr_p = current_prices.get(asset, 0.0)
                if curr_p <= 0: continue
                is_buy = "شراء" in d_str or "صاعد" in d_str
                outcome, pnl_r = None, 0.0
                if is_buy:
                    if curr_p >= tp: outcome, pnl_r = "WIN", 1.5
                    elif curr_p <= sl: outcome, pnl_r = "LOSS", -1.0
                else:
                    if curr_p <= tp: outcome, pnl_r = "WIN", 1.5
                    elif curr_p >= sl: outcome, pnl_r = "LOSS", -1.0
                if not outcome and (now_ts - ts) >= 1200:
                    pnl_r = round(((curr_p - entry) if is_buy else (entry - curr_p)) / (abs(entry - sl) or 1e-6), 2)
                    outcome = "WIN" if pnl_r > 0 else "LOSS"
                if outcome:
                    conn.execute("UPDATE shadow_trades SET status=?, pnl_r=? WHERE id=?", (outcome, pnl_r, tid))
                    col = "alpha" if outcome == "WIN" else "beta"
                    conn.execute(f"UPDATE strategy_weights SET {col} = {col} + 1.0 WHERE strategy=?", (strat,))

    def get_weights(self):
        with sqlite3.connect(self.db_path) as conn:
            return {r[0]: round(r[1] / (r[1] + r[2]), 3) for r in conn.execute("SELECT strategy, alpha, beta FROM strategy_weights").fetchall()}

    def get_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            closed = conn.execute("SELECT status, pnl_r FROM shadow_trades WHERE status IN ('WIN', 'LOSS')").fetchall()
            open_cnt = conn.execute("SELECT COUNT(*) FROM shadow_trades WHERE status='OPEN'").fetchone()[0]
            if not closed: return {"total": 0, "open": open_cnt, "win_rate": 0.0, "profit_factor": 0.0, "net_r": 0.0}
            wins = [x[1] for x in closed if x[0] == "WIN"]
            losses = [abs(x[1]) for x in closed if x[0] == "LOSS"]
            return {"total": len(closed), "open": open_cnt, "win_rate": (len(wins)/len(closed))*100, "profit_factor": (sum(wins)/sum(losses)) if sum(losses)>0 else float(len(wins)), "net_r": sum([x[1] for x in closed])}

class RiskFirewall:
    def __init__(self, balance: float, risk_pct: float, max_daily_loss_pct: float):
        self.balance, self.risk_pct, self.max_daily_loss_pct = balance, risk_pct, max_daily_loss_pct

    def check_status(self, net_r_today: float, kill_switch: bool):
        if kill_switch: return False, "🛑 تم تفعيل زر الإيقاف الطارئ (KILL SWITCH) يدوياً."
        dd = abs(min(0.0, net_r_today)) * self.risk_pct
        if dd >= self.max_daily_loss_pct: return False, f"🛡️ قفل الحماية اليومي مُفعّل: وصل التراجع إلى {dd:.1f}%."
        return True, "🟢 جدار الحماية نشط ومُؤمّن (ARMED)"

    def calculate_kelly_size(self, win_prob: float, rr_ratio: float = 1.5):
        p = max(0.01, min(0.99, win_prob / 100.0))
        fk = max(0.25, min(1.5, (p - ((1.0 - p) / rr_ratio)) * 2.5))
        return round(self.balance * (self.risk_pct / 100.0) * fk, 2), round(fk, 2)

    @staticmethod
    def sign_order(payload: str) -> str:
        return hmac.new(b"QUANT_7D_VAULT_KEY", payload.encode(), hashlib.sha256).hexdigest()[:16]

def compute_hurst(ts: np.ndarray) -> float:
    try:
        if len(ts) < 30: return 0.5
        lags = range(2, 15)
        tau = [max(1e-9, np.std(np.subtract(ts[l:], ts[:-l]))) for l in lags]
        return float(np.clip(np.polyfit(np.log(lags), np.log(tau), 1)[0], 0.1, 0.9))
    except Exception: return 0.5

@st.cache_data(ttl=15)
def run_7d_quant_core(provider, live_sym, hist_tk, macro_tk, weights_tuple):
    weights = dict(weights_tuple)
    df = None
    for per, itv in [("2d", "5m"), ("5d", "15m")]:
        try:
            tmp = yf.Ticker(hist_tk).history(period=per, interval=itv)
            if tmp is not None and len(tmp) >= 35: df = tmp; break
        except Exception: pass
    if df is None or len(df) < 30: return None

    c = df['Close'].dropna().astype(float)
    o = df['Open'].reindex(c.index).fillna(c).astype(float)
    h = df['High'].reindex(c.index).fillna(c).astype(float)
    l = df['Low'].reindex(c.index).fillna(c).astype(float)

    chart_p = float(c.iloc[-1])
    live_p, feed_src = get_true_live_price(provider, live_sym)
    if live_p > 0:
        p = live_p; off = p - chart_p
        c, o, h, l = c + off, o + off, h + off, l + off
    else: p = chart_p

    hurst = compute_hurst(c.tail(60).values)
    regime = "ارتداد سعري (Mean-Reversion)" if hurst < 0.46 else ("زخم اتجاهي (Trending)" if hurst > 0.54 else "انتقالي متوازن")
    sma, std = c.rolling(20).mean().iloc[-1], c.rolling(20).std().iloc[-1]
    z = float((p - sma) / std) if (pd.notna(std) and std > 0) else 0.0
    d = c.diff()
    lm = (-d.clip(upper=0)).rolling(7).mean()
    rs = d.clip(lower=0).rolling(7).mean() / np.where(lm == 0, 1e-9, lm)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1]) if pd.notna((100 - (100 / (1 + rs))).iloc[-1]) else 50.0

    lb = abs(c.iloc[-1] - o.iloc[-1]) + 1e-9
    uw, lw = h.iloc[-1] - max(c.iloc[-1], o.iloc[-1]), min(c.iloc[-1], o.iloc[-1]) - l.iloc[-1]
    trap_sig, trap_lbl = (1, "فخ كسر سفلي (امتصاص سيولة شراء 🟢)") if (lw > lb * 2.2 and z < -0.6) else ((-1, "فخ اختراق علوي (تصريف سيولة بيع 🔴)") if (uw > lb * 2.2 and z > 0.6) else (0, "لا يوجد فخ سيولة"))

    macro_bias = 0.0
    try:
        m_df = yf.Ticker(macro_tk).history(period="1d", interval="5m")
        if m_df is not None and len(m_df) >= 4:
            m_ret = (float(m_df['Close'].iloc[-1]) - float(m_df['Close'].iloc[-3])) / float(m_df['Close'].iloc[-3])
            inv = -1.0 if ("DX-Y" in macro_tk or "TNX" in macro_tk) and ("JPY" not in live_sym) else 1.0
            macro_bias = np.clip(m_ret * 150.0 * inv, -0.5, 0.5)
    except Exception: pass

    ret = np.log(c / c.shift(1)).dropna().tail(50)
    vol = float(ret.std()) if len(ret) > 3 and pd.notna(ret.std()) else 0.001
    drift = float(ret.mean()) if len(ret) > 3 and pd.notna(ret.mean()) else 0.0

    w_mr, w_tr, w_lq = weights.get("MeanReversion", 0.5), weights.get("TrendMomentum", 0.5), weights.get("LiquidityTrap", 0.5)
    adj_drift = (w_tr * drift * 0.6) - (w_mr * 0.35 * z * vol) + (w_lq * trap_sig * vol * 0.8) + (macro_bias * vol * 0.5)
    np.random.seed(42)
    end_p = (p * np.exp(np.cumsum(np.random.normal(adj_drift, vol, (800, 3)), axis=1)))[:, -1]
    up = float(np.mean(end_p > p) * 100)

    if trap_sig == 1 and w_lq >= 0.45: sig, st_u, prob, tgt = "شراء عكس الفخ 🟢", "LiquidityTrap", min(84.0, max(62.0, up + 8)), float(np.percentile(end_p, 78))
    elif trap_sig == -1 and w_lq >= 0.45: sig, st_u, prob, tgt = "بيع عكس الفخ 🔴", "LiquidityTrap", min(84.0, max(62.0, (100 - up) + 8)), float(np.percentile(end_p, 22))
    elif hurst < 0.46 and (z <= -1.1 or rsi <= 32): sig, st_u, prob, tgt = "شراء ارتدادي 🟢", "MeanReversion", min(82.0, max(60.0, up + abs(z) * 4)), float(np.percentile(end_p, 75))
    elif hurst < 0.46 and (z >= 1.1 or rsi >= 68): sig, st_u, prob, tgt = "بيع ارتدادي 🔴", "MeanReversion", min(82.0, max(60.0, (100 - up) + abs(z) * 4)), float(np.percentile(end_p, 25))
    elif hurst > 0.54 and up >= 58: sig, st_u, prob, tgt = "شراء مع التريند 🟢", "TrendMomentum", min(80.0, up), float(np.percentile(end_p, 72))
    elif hurst > 0.54 and (100 - up) >= 58: sig, st_u, prob, tgt = "بيع مع التريند 🔴", "TrendMomentum", min(80.0, 100 - up), float(np.percentile(end_p, 28))
    elif up >= 56: sig, st_u, prob, tgt = "ميل صاعد 🟢", "MeanReversion", up, float(np.percentile(end_p, 68))
    elif (100 - up) >= 56: sig, st_u, prob, tgt = "ميل هابط 🔴", "MeanReversion", 100 - up, float(np.percentile(end_p, 32))
    else: sig, st_u, prob, tgt = "تذبذب عرضي 🟡", "MeanReversion", max(up, 100 - up), float(np.percentile(end_p, 65))

    dm = tgt - p
    return {"chart": pd.DataFrame({"السعر": c, "EMA20": c.ewm(span=20, adjust=False).mean()}).tail(60), "p": p, "feed": feed_src, "z": z, "rsi": rsi, "hurst": hurst, "regime": regime, "trap": trap_lbl, "macro_bias": macro_bias, "sig": sig, "strat": st_u, "prob": prob, "delta": dm, "pct": abs(dm / p) * 100}

def ask_ai(prompt_txt, use_search=True):
    client = get_client()
    tool = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    err = ""
    for m in ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]:
        for t in ([tool, None] if tool else [None]):
            try:
                r = client.models.generate_content(model=m, contents=prompt_txt, config=types.GenerateContentConfig(tools=t)) if t else client.models.generate_content(model=m, contents=prompt_txt)
                if r and r.text: return r.text, ""
            except Exception as e: err = str(e)
    return "", err

learner = SelfLearningEngine()
if "broker_offsets" not in st.session_state: st.session_state["broker_offsets"] = {}

st.title("⚡ منصة 7D Autonomous Quant Core V2.0")
with st.expander("🛡️ إعدادات جدار الحماية وإدارة رأس المال (Risk Firewall & Kelly)", expanded=False):
    f1, f2, f3, f4 = st.columns(4)
    cap_bal = f1.number_input("رأس مال المحفظة ($):", min_value=50.0, value=1000.0, step=50.0)
    risk_pct = f2.number_input("المخاطرة لكل صفقة (%):", min_value=0.2, max_value=5.0, value=1.0, step=0.2)
    max_dd = f3.number_input("قفل الخسارة اليومي (%):", min_value=1.0, max_value=15.0, value=3.0, step=0.5)
    kill_sw = f4.checkbox("🛑 إيقاف طارئ (KILL SWITCH)", value=False)

firewall = RiskFirewall(cap_bal, risk_pct, max_dd)
w_now = learner.get_weights()
w_tup = tuple(sorted(w_now.items()))

if st.button("📡 رادار الفرص السباعي (مسح لحظي بالأسعار الحية لكل الأسواق)"):
    with st.spinner("⚡ مسح 7D وسحب الأسعار الحية..."):
        offs = dict(st.session_state.get("broker_offsets", {}))
        def scan_one(item):
            k, v = item
            q = run_7d_quant_core(v[0], v[1], v[2], v[4], w_tup)
            if not q: return None
            ap = q['p'] + offs.get(k, 0.0)
            return {"name": k, "q": q, "adj_p": ap, "tgt": ap + q['delta'], "sl": ap - (q['delta'] * 0.65), "sym": v[1]}
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = [r for r in ex.map(scan_one, ASSETS.items()) if r]
        learner.evaluate_and_learn({r["name"]: r["adj_p"] for r in results})
        rows = []
        for r in results:
            q = r["q"]
            if q["prob"] >= 62.0: learner.log_shadow_signal(r["name"], q["regime"], q["strat"], q["sig"], r["adj_p"], r["tgt"], r["sl"])
            lev = 20 if ("BTC" in r["sym"] or "ETH" in r["sym"] or "NVDA" in r["sym"]) else 100
            rows.append({"الأصل": r["name"], "السعر الحي": f"{r['adj_p']:,.4f}", "المصدر": q["feed"], "التوصية": q["sig"], "الثقة": f"{q['prob']:.1f}%", "الهدف": f"{r['tgt']:,.4f}", "الربح المتوقع": f"+{q['pct']*lev:.1f}%", "s": q["prob"] if "عرضي" not in q["sig"] else q["prob"] - 25})
        if rows: st.dataframe(pd.DataFrame(rows).sort_values("s", ascending=False).drop(columns=["s"]), use_container_width=True, hide_index=True)

stats = learner.get_stats()
fw_ok, fw_msg = firewall.check_status(stats["net_r"], kill_sw)
st.markdown(f'<div class="{"box-guard" if fw_ok else "box-alert"}"><b>{fw_msg}</b> | 🧠 <b>ذاكرة التعلم الذاتي:</b> {stats["total"]} صفقة مُقيّمة ({stats["open"]} قيد المراقبة) | <b>نسبة النجاح:</b> {stats["win_rate"]:.1f}% | <b>معامل الربح:</b> {stats["profit_factor"]:.2f} | <b>أوزان الخوارزمية:</b> MR:{w_now["MeanReversion"]} / TR:{w_now["TrendMomentum"]} / LQ:{w_now["LiquidityTrap"]}</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns([2, 1, 1])
with c1: sel = st.selectbox("🎯 اختر الأصل:", list(ASSETS.keys())); prov, l_sym, h_tk, tv_sym, m_tk, sq = ASSETS[sel]
with c2: auto_ref = st.checkbox("🔴 بث لحظي مستمر", value=False)
with c3: st.link_button("📈 شارت TradingView", f"https://www.tradingview.com/chart/?symbol={tv_sym}")

m1, m2 = st.columns(2)
with m1: my_p = st.number_input("🎯 سعر منصتك للمعايرة (اختياري):", min_value=0.0, value=0.0, format="%.4f")
with m2: t_stat = st.selectbox("🛡️ حالة صفقتك:", ["لا توجد صفقة", "شراء مفتوحة BUY 🟢", "بيع مفتوحة SELL 🔴"])

qd = run_7d_quant_core(prov, l_sym, h_tk, m_tk, w_tup)
if qd:
    if my_p > 0: st.session_state["broker_offsets"][sel] = my_p - qd["p"]
    s_off = st.session_state.get("broker_offsets", {}).get(sel, 0.0)
    act_p = qd["p"] + s_off
    learner.evaluate_and_learn({sel: act_p})
    cal_tgt, cal_sl = act_p + qd["delta"], act_p - (qd["delta"] * 0.65)
    if fw_ok and qd["prob"] >= 62.0: learner.log_shadow_signal(sel, qd["regime"], qd["strat"], qd["sig"], act_p, cal_tgt, cal_sl)
    r_usd, k_mult = firewall.calculate_kelly_size(qd["prob"])
    s_hash = firewall.sign_order(f"{sel}:{qd['sig']}:{act_p:.4f}:{cal_tgt:.4f}")
    lv = 20 if ("BTC" in l_sym or "ETH" in l_sym or "NVDA" in l_sym) else 100
    ob = f" (معاير {s_off:+.2f} ✅)" if abs(s_off) > 0 else ""
    st.markdown(f'<div class="box-purple"><h4>🧬 التحليل السباعي الحي — {sel} | [{qd["feed"]}]{ob}</h4><b>السعر اللحظي:</b> {act_p:,.4f} | <b>الإشارة:</b> {qd["sig"]} | <b>نسبة النجاح:</b> {qd["prob"]:.1f}% | <b>التوقيع:</b> <code>{s_hash}</code><br><b>الهدف (TP):</b> {cal_tgt:,.4f} | <b>وقف الخسارة (SL):</b> {cal_sl:,.4f} | <b>حجم المخاطرة (Kelly {k_mult}x):</b> ${r_usd} | <b>الربح التقديري:</b> +{qd["pct"]*lv:.1f}%<br><b>فيزياء السوق (Hurst {qd["hurst"]:.2f}):</b> {qd["regime"]} | <b>كاشف الفخاخ:</b> {qd["trap"]} | <b>نبض الدولار/السندات:</b> {qd["macro_bias"]:+.2f}</div>', unsafe_allow_html=True)
else: act_p, cal_tgt, cal_sl = my_p, 0.0, 0.0

if "rep" not in st.session_state: st.session_state["rep"] = ""
if st.button("🚀 تشغيل الفيتو الاقتصادي (Gemini Macro Veto) + خطة التنفيذ", type="primary"):
    if not fw_ok: st.error(fw_msg)
    else:
        with st.spinner("⚡ جاري فحص المفكرة الاقتصادية والأخبار العاجلة..."):
            now_sa = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')} | {(datetime.now(timezone.utc).hour + 3) % 24:02d}:{datetime.now(timezone.utc).minute:02d} مكة"
            ctx = f"السعر={act_p:.4f}، الإشارة={qd['sig']}، الفيزياء={qd['regime']}، الفخ={qd['trap']}، الهدف={cal_tgt:.4f}، وقف الخسارة={cal_sl:.4f}، الثقة={qd['prob']:.1f}%" if qd else f"السعر={act_p:.4f}"
            g_txt = f"صفقة المستخدم: {t_stat} بسعر {my_p}. ابدأ بقرار الحارس." if t_stat != "لا توجد صفقة" else ""
            txt, er = ask_ai(f"أنت طبقة الفيتو الاقتصادي لنظام تداول كمي 7D. الوقت: {now_sa}. الأصل: {sel}. ابحث في جوجل عن: {sq} والمفكرة الاقتصادية القادمة. {g_txt} البيانات الكمية: {ctx}. أجب بنقاط حاسمة بالعربية: 1. حالة الفيتو (مسموح بالتنفيذ ✅ أو ممنوع لوجود خبر عنيف ⛔) 2. أهم خبر مؤثر 3. أرقام التنفيذ المعتمدة: الدخول ({act_p:.4f})، الهدف ({cal_tgt:.4f})، وقف الخسارة ({cal_sl:.4f}).", True)
            if txt: st.session_state["rep"] = txt
            else: st.error(f"⚠️ خطأ: {er}")

if st.session_state["rep"]: st.markdown(f'<div class="box-blue">{st.session_state["rep"]}</div>', unsafe_allow_html=True)

st.divider()
st.subheader(f"🤖 مستشارك الكمي السباعي {f'({act_p:,.4f})' if act_p > 0 else ''}")
if "msgs" not in st.session_state: st.session_state["msgs"] = [{"role": "assistant", "content": "أهلاً يا أحمد! تم ربط الأسعار اللحظية المؤسسية (TwelveData & Binance) بالمحرك السباعي. اسألني عن أي صفقة الآن."}]

b1, b2, b3 = st.columns(3)
qq = f"بناءً على المحرك السباعي والأسعار اللحظية، إيه أقوى صفقة سريعة في {sel} دلوقتي؟" if b1.button("💡 أقوى صفقة 7D الآن") else (f"قيّم وضعي: {t_stat} بسعر {my_p} على {sel} وفقاً لمعطيات المحرك السباعي." if b2.button("🛡️ قيّم صفقتي") else None)
if b3.button("🗑️ مسح الشات"):
    st.session_state["msgs"] = [{"role": "assistant", "content": "تم مسح المحادثة. المحرك السباعي جاهز!"}]
    st.rerun()

for m in st.session_state["msgs"]:
    with st.chat_message(m["role"]): st.markdown(m["content"])

u_in = st.chat_input("اكتب سؤالك هنا...")
f_msg = qq if qq else u_in
if f_msg:
    st.session_state["msgs"].append({"role": "user", "content": f_msg})
    with st.chat_message("user"): st.markdown(f_msg)
    with st.chat_message("assistant"):
        with st.spinner("⚡ تحليل 7D..."):
            m_ctx = f"الأصل: {sel} | السعر اللحظي: {act_p:.4f} | الإشارة: {qd['sig']} | Hurst: {qd['hurst']:.2f} ({qd['regime']}) | كاشف الفخاخ: {qd['trap']} | النجاح: {qd['prob']:.1f}% | الهدف: {cal_tgt:.4f} | وقف الخسارة: {cal_sl:.4f} | الصفقة: {t_stat}" if (act_p > 0 and qd) else f"الأصل: {sel}. ابحث في جوجل عن ({sq}) لمعرفة السعر اللحظي الآن."
            hist = "\n".join([f"{x['role']}: {x['content']}" for x in st.session_state["msgs"][-4:]])
            ans, er = ask_ai(f"أنت مستشار تداول كمي مصري ذكي تدير محرك 7D. التزم تماماً بالسعر اللحظي ({act_p:.4f}) وأرقام الهدف ووقف الخسارة المحسوبة. أجب باختصار واحترافية. بيانات الشاشة: {m_ctx}. الحوار:\n{hist}", True)
            ans = ans if ans else f"⚠️ خطأ: {er}"
            st.markdown(ans)
            st.session_state["msgs"].append({"role": "assistant", "content": ans})

if qd: st.line_chart(qd["chart"], height=250)
if auto_ref: time.sleep(20); st.rerun()
