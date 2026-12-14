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
                    conn.execute(f"UPDATE strategy_weights SET {col} = {col} + 1.0
