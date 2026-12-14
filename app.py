import os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Quant Copilot", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.stApp { background-color: #090d16; color: #f3f4f6; }
.box-blue { background: #1e293b; border: 2px solid #3b82f6; border-radius: 12px; padding: 14px; margin: 10px 0; direction: rtl; text-align: right; }
.box-purple { background: #1e1b4b; border: 1.5px solid #8b5cf6; border-radius: 12px; padding: 14px; margin: 10px 0; direction: rtl; text-align: right; }
.stButton>button { width: 100%; border-radius: 10px; font-weight: bold; min-height: 46px; }
div[data-testid="stChatMessage"] { direction: rtl; text-align: right; background: #111827; border-radius: 10px; padding: 10px; }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود.")
    st.stop()

@st.cache_resource
def get_client():
    return genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})

ASSETS = {
    "الذهب الفوري (XAU/USD)": ("XAUUSD=X", "OANDA:XAUUSD", "XAUUSD spot gold live price news Fed today"),
    "الذهب الآجل (Gold Futures)": ("GC=F", "COMEX:GC1!", "Gold futures GC live price news today"),
    "النفط الخام (WTI Oil)": ("CL=F", "TVC:USOIL", "Crude Oil WTI live price news OPEC today"),
    "اليورو / دولار (EUR/USD)": ("EURUSD=X", "FX:EURUSD", "EURUSD live price forex news ECB Fed today"),
    "الباوند / دولار (GBP/USD)": ("GBPUSD=X", "FX:GBPUSD", "GBPUSD live price forex news BOE Fed today"),
    "الدولار / ين (USD/JPY)": ("JPY=X", "FX:USDJPY", "USDJPY live price forex news BOJ Fed today"),
    "بيتكوين (BTC/USD)": ("BTC-USD", "BINANCE:BTCUSDT", "Bitcoin BTC live price news crypto today"),
    "إيثيريوم (ETH/USD)": ("ETH-USD", "BINANCE:ETHUSDT", "Ethereum ETH live price news crypto today"),
    "ناسداك (NASDAQ 100)": ("NQ=F", "CAPITALCOM:US100", "NASDAQ 100 live price news Fed tech stocks today"),
    "إنفيديا (NVIDIA)": ("NVDA", "NASDAQ:NVDA", "NVIDIA NVDA live stock price news AI today")
}

@st.cache_data(ttl=25)
def get_quant(ticker):
    try:
        df = yf.Ticker(ticker).history(period="2d", interval="5m")
        if df is None or len(df) < 25:
            df = yf.Ticker(ticker).history(period="5d", interval="15m")
        if df is None or len(df) < 20:
            return None
        c = df['Close'].astype(float)
        p = float(c.iloc[-1])
        sma, std = c.rolling(20).mean().iloc[-1], c.rolling(20).std().iloc[-1]
        z = float((p - sma) / std) if std > 0 else 0.0
        d = c.diff()
        lm = (-d.clip(upper=0)).rolling(7).mean()
        rs = d.clip(lower=0).rolling(7).mean() / np.where(lm == 0, 1e-9, lm)
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])
        ret = np.log(c / c.shift(1)).dropna().tail(50)
        vol, drift = float(ret.std()), float(ret.mean())
        np.random.seed(42)
        paths = p * np.exp(np.cumsum(np.random.normal(0.4 * drift - 0.35 * z * vol, vol, (500, 3)), axis=1))
        end_p = paths[:, -1]
        up = float(np.mean(end_p > p) * 100)
        if z <= -1.2 or rsi <= 30:
            sig, prob, tgt = "شراء تصحيحي 🟢", min(78.0, max(58.0, up + abs(z)*4)), float(np.percentile(end_p, 75))
        elif z >= 1.2 or rsi >= 70:
            sig, prob, tgt = "بيع تصحيحي 🔴", min(78.0, max(58.0, (100-up) + abs(z)*4)), float(np.percentile(end_p, 25))
        elif up >= 55:
            sig, prob, tgt = "ميل صاعد 🟢", up, float(np.percentile(end_p, 70))
        elif (100-up) >= 55:
            sig, prob, tgt = "ميل هابط 🔴", 100-up, float(np.percentile(end_p, 30))
        else:
            sig, prob, tgt = "تذبذب عرضي 🟡", max(up, 100-up), float(np.percentile(end_p, 65))
        chart_df = pd.DataFrame({"السعر": c, "EMA20": c.ewm(span=20, adjust=False).mean()}).tail(60)
        return {"chart": chart_df, "p": p, "z": z, "rsi": rsi, "sig": sig, "prob": prob, "tgt": tgt, "pct": abs((tgt-p)/p)*100}
    except Exception:
        return None

def ask_ai(prompt_txt, use_search=False):
    client = get_client()
    models = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
    tool = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    err = ""
    for m in models:
        try:
            cfg = types.GenerateContentConfig(
