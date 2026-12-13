import os
import time
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from google import genai
from google.genai import types

st.set_page_config(
    page_title="AI Live Quant Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp { background-color: #090d16; color: #f3f4f6; }
    .master-card {
        background: linear-gradient(145deg, #111827 0%, #1e293b 100%);
        border: 2px solid #3b82f6;
        border-radius: 12px;
        padding: 20px;
        margin-top: 12px;
        margin-bottom: 18px;
        color: #f8fafc;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
        height: 48px;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

ASSETS = {
    "الذهب (Gold XAU/USD)": {
        "ticker": "GC=F", "tv_url": "https://www.tradingview.com/chart/?symbol=OANDA:XAUUSD",
        "search_query": "Gold XAUUSD price news Fed interest rates inflation geopolitical today"
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F", "tv_url": "https://www.tradingview.com/chart/?symbol=TVC:USOIL",
        "search_query": "Crude Oil WTI price news OPEC geopolitical supply inventory today"
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:EURUSD",
        "search_query": "EURUSD forex news ECB Fed economic calendar today"
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:GBPUSD",
        "search_query": "GBPUSD forex news Bank of England Fed economic calendar today"
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:USDJPY",
        "search_query": "USDJPY forex news Bank of Japan Fed yields economic calendar today"
    },
    "بيتكوين (Bitcoin BTC/USD)": {
        "ticker": "BTC-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:BTCUSDT",
        "search_query": "Bitcoin BTC price news ETF inflows Fed macro crypto today"
    },
    "إيثيريوم (Ethereum ETH/USD)": {
        "ticker": "ETH-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:ETHUSDT",
        "search_query": "Ethereum ETH price news ETF crypto market today"
    },
    "مؤشر ناسداك (NASDAQ 100)": {
        "ticker": "NQ=F", "tv_url": "https://www.tradingview.com/chart/?symbol=CAPITALCOM:US100",
        "search_query": "NASDAQ 100 stock market news Fed inflation tech stocks today"
    },
    "سهم إنفيديا (NVIDIA)": {
        "ticker": "NVDA", "tv_url": "https://www.tradingview.com/chart/?symbol=NASDAQ:NVDA",
        "search_query": "NVIDIA NVDA stock news AI chips earnings analyst today"
    }
}

st.title("⚡ منصة البث الحي والمستشار الكمي")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    st.write("")
    st.write("")
    live_stream_mode = st.checkbox("🔴 تحديث السعر تلقائياً", value=False)
with col_c:
    st.write("")
    st.write("")
    st.link_button("📈 شارت TradingView", asset_info["tv_url"])

with st.expander("🛡️ الحارس الذكي لصفقة مفتوحة حالياً", expanded=False):
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك:", min_value=0.0, value=0.0, format="%.4f")

@st.cache_data(ttl=20)
def fetch_single_asset(ticker):
    try:
        df = yf.Ticker(ticker).history(period="2d", interval="5m")
        if df is None or len(df) < 15:
            return None
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
        
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        money_flow = typical_price * df['Volume']
        pos_flow = np.where(typical_price > typical_price.shift(1), money_flow, 0)
        neg_flow = np.where(typical_price < typical_price.shift(1), money_flow, 0)
        pos_sum = pd.Series(pos_flow, index=df.index).rolling(14).sum()
        neg_sum = pd.Series(neg_flow, index=df.index).rolling(14).sum()
        df['MFI'] = 100 - (100 / (1 + (pos_sum / np.where(neg_sum == 0, 1, neg_sum))))
        
        vol_mean = df['Volume'].rolling(20).mean()
        df['Rel_Vol'] = np.where(vol_mean > 0, df['Volume'] / vol_mean, 1.0)
        
        last = df.iloc[-1]
        prev = df.iloc[-2]
        chg = ((float(last['Close']) - float(prev['Close'])) / float(prev['Close'])) * 100
        return {
            "df": df,
            "price": float(last['Close']),
            "chg": chg,
            "ema20": float(last['EMA_20']),
            "ema50": float(last['EMA_50']),
            "mfi": float(last['MFI']) if not np.isnan(last['MFI']) else 50.0,
            "rel_vol": float(last['Rel_Vol'])
        }
    except Exception:
        return None

def get_available_gemini_models(client):
    available = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "")
            if "gemini" in name.lower():
                clean_name = name.replace("models/", "")
                if any(x in clean_name for x in ["flash", "pro"]) and not any(x in clean_name for x in ["vision", "embedding", "aqa", "imagen", "veo", "audio", "tts"]):
                    available.append(clean_name)
    except Exception:
        pass
    # ترتيب الأفضلية مع إبقاء الأسماء القياسية كاحتياط
    preferred = [m for m in available if "flash" in m] + [m for m in available if "pro" in m]
    fallback = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
    return list(dict.fromkeys(preferred + fallback))

if "saved_report" not in st.session_state:
    st.session_state["saved_report"] = ""
