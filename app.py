import os, time, sqlite3, hashlib, hmac, requests
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types

# ==============================================================================
# 1. إعدادات الصفحة والواجهة الاحترافية
# ==============================================================================
st.set_page_config(page_title="7D Autonomous Quant Core V2.0", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.stApp{background:#070b14;color:#f3f4f6}
.box-blue{background:#111c33;border:1.5px solid #3b82f6;border-radius:12px;padding:15px;margin:10px 0;direction:rtl;text-align:right}
.box-purple{background:#18133b;border:1.5px solid #8b5cf6;border-radius:12px;padding:15px;margin:10px 0;direction:rtl;text-align:right}
.box-guard{background:#0f2922;border:1.5px solid #10b981;border-radius:12px;padding:12px;margin:8px 0;direction:rtl;text-align:right}
.box-alert{background:#331118;border:1.5px solid #ef4444;border-radius:12px;padding:12px;margin:8px 0;direction:rtl;text-align:right}
.stButton>button{width:100%;border-radius:10px;font-weight:bold;min-height:46px}
div[data-testid="stChatMessage"]{direction:rtl;text-align:right;background:#111827;border-radius:10px;padding:10px}
</style>""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
twelve_key = st.secrets.get("TWELVE_DATA_API_KEY", os.environ.get("TWELVE_DATA_API_KEY", ""))

if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في Secrets.")
    st.stop()

@st.cache_resource
def get_client():
    return genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})

# (مزود السعر الحي، رمز السعر الحي، رمز التاريخ، رمز TradingView، رمز الماكرو، استعلام البحث)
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

# ==============================================================================
# 2. جلب السعر اللحظي المؤسسي (Binance & Twelve Data Real-Time Tick)
# ==============================================================================
@st.cache_data(ttl=12)
def get_true_live_price(provider: str, live_sym: str) -> tuple:
    try:
        if provider == "BINANCE":
            r = requests.get(f"https://api.binance.com/api/v3/ticker/price?symbol={live_sym}", timeout=2).json()
            p = float(r.get("price", 0))
            if p > 0:
                return p, "Binance Live ⚡"
        elif provider == "TWELVE" and twelve_key:
            r = requests.get(f"https://api.twelvedata.com/price?symbol={live_sym}&apikey={twelve_key}", timeout=2).json()
            p = float(r.get("price", 0))
            if p > 0:
                return p, "TwelveData Spot ⚡"
    except Exception:
        pass
    return 0.0, "Fallback"

# ==============================================================================
# 3. محرك التعلم الذاتي الصامت وقاعدة البيانات (Shadow Auto-Learning & Bandit)
# ==============================================================================
class SelfLearningEngine:
    def __init__(self, db_path="quant_memory_v2.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER, asset TEXT, regime TEXT, strategy TEXT,
                    direction TEXT, entry REAL, tp REAL, sl REAL,
                    status TEXT DEFAULT 'OPEN', pnl_r REAL DEFAULT 0.0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS strategy_weights (
                    strategy TEXT PRIMARY KEY, alpha REAL DEFAULT 2.0, beta REAL DEFAULT 2.0
                )
            """)
            for st_name in ["MeanReversion", "TrendMomentum", "LiquidityTrap"]:
                conn.execute("INSERT OR IGNORE INTO strategy_weights (strategy, alpha, beta) VALUES (?, 2.0, 2.0)", (st_name,))

    def log_shadow_signal(self, asset, regime, strategy, direction, entry, tp, sl):
        if "عرضي" in direction or "انتظار" in direction or entry <= 0:
            return
        now_ts = int(time.time())
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT ts FROM shadow_trades WHERE asset=? ORDER BY id DESC LIMIT 1", (asset,))
            row = cur.fetchone()
            if row and (now_ts - row[0]) < 720:
                return
            conn.execute(
                "INSERT INTO shadow_trades (ts, asset, regime, strategy, direction, entry, tp, sl) VALUES (?,?,?,?,?,?,?,?)",
                (now_ts, asset, regime, strategy, direction, entry, tp, sl)
            )

    def evaluate_and_learn(self, current_prices: dict):
        now_ts = int(time.time())
        with sqlite3.connect(self.db_path) as conn:
            open_rows = conn.execute("SELECT id, ts, asset, strategy, direction, entry, tp, sl FROM shadow_trades WHERE status='OPEN'").fetchall()
            for tid, ts, asset, strat, d_str, entry, tp, sl in open_rows:
                curr_p = current_prices.get(asset, 0.0)
                if curr_p <= 0:
                    continue
                is_buy = "شراء" in d_str or "صاعد" in d_str
                outcome, pnl_r = None, 0.0

                if is_buy:
                    if curr_p >= tp: outcome, pnl_r = "WIN", 1.5
                    elif curr_p <= sl: outcome, pnl_r = "LOSS", -1.0
                else:
                    if curr_p <= tp: outcome, pnl_r = "WIN", 1.5
                    elif curr_p >= sl: outcome, pnl_r = "LOSS", -1.0

                if not outcome and (now_ts - ts) >= 1200:
                    diff = (curr_p - entry) if is_buy else (entry - curr_p)
                    risk = abs(entry - sl) if abs(entry - sl) > 0 else 1e-6
                    pnl_r = round(diff / risk, 2)
                    outcome = "WIN" if pnl_r > 0 else "LOSS"

                if outcome:
                    conn.execute("UPDATE shadow_trades SET status=?, pnl_r=? WHERE id=?", (outcome, pnl_r, tid))
                    col = "alpha" if outcome == "WIN" else "beta"
                    conn.execute(f"UPDATE strategy_weights SET {col} = {col} + 1.0 WHERE strategy=?", (strat,))

    def get_weights(self):
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT strategy, alpha, beta FROM strategy_weights").fetchall()
            return {r[0]: round(r[1] / (r[1] + r[2]), 3) for r in rows}

    def get_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            closed = conn.execute("SELECT status, pnl_r FROM shadow_trades WHERE status IN ('WIN', 'LOSS')").fetchall()
            open_cnt = conn.execute("SELECT COUNT(*) FROM shadow_trades WHERE status='OPEN'").fetchone()[0]
            if not closed:
                return {"total": 0, "open": open_cnt, "win_rate": 0.0, "profit_factor": 0.0, "net_r": 0.0}
            wins = [x[1] for x in closed if x[0] == "WIN"]
            losses = [abs(x[1]) for x in closed if x[0] == "LOSS"]
            wr = (len(wins) / len(closed)) * 100
            pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else float(len(wins))
            return {"total": len(closed), "open": open_cnt, "win_rate": wr, "profit_factor": pf, "net_r": sum([x[1] for x in closed])}

# ==============================================================================
# 4. جدار الحماية المالية والتوقيع الأمني (Risk Firewall & Zero-Trust Guard)
# ==============================================================================
class RiskFirewall:
    def __init__(self, balance: float, risk_pct: float, max_daily_loss_pct: float):
        self.balance = balance
        self.risk_pct = risk_pct
        self.max_daily_loss_pct = max_daily_loss_pct

    def check_status(self, net_r_today: float, kill_switch: bool):
        if kill_switch:
            return False, "🛑 تم تفعيل زر الإيقاف الطارئ (KILL SWITCH) يدوياً."
        current_dd_pct = abs(min(0.0, net_r_today)) * self.risk_pct
        if current_dd_pct >= self.max_daily_loss_pct:
            return False, f"🛡️ قفل الحماية اليومي مُفعّل: وصل التراجع إلى {current_dd_pct:.1f}% (الحد الأقصى {self.max_daily_loss_pct}%)."
        return True, "🟢 جدار الحماية نشط ومُؤمّن (ARMED)"

    def calculate_kelly_size(self, win_prob: float, rr_ratio: float = 1.5):
        p = max(0.01, min(0.99, win_prob / 100.0))
        q = 1.0 - p
        kelly = p - (q / rr_ratio)
        frac_kelly = max
