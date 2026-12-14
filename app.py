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
    page_title="AI Live Quant Copilot",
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
        padding: 18px;
        margin: 14px 0;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .quant-box {
        background: linear-gradient(145deg, #0f172a 0%, #1e1b4b 100%);
        border: 1.5px solid #8b5cf6;
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .radar-card {
        background: linear-gradient(145deg, #064e3b 0%, #0f172a 100%);
        border: 1.5px solid #10b981;
        border-radius: 12px;
        padding: 14px;
        margin: 12px 0;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: bold;
        min-height: 48px;
        font-size: 15px;
    }
    div[data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

ASSETS = {
    "الذهب الفوري (Gold XAU/USD)": {
        "ticker": "XAUUSD=X",
        "tv_url": "https://www.tradingview.com/chart/?symbol=OANDA:XAUUSD",
        "search_query": "XAUUSD spot gold live price news Fed interest rates inflation today"
    },
    "الذهب العقود الآجلة (Gold Futures)": {
        "ticker": "GC=F",
        "tv_url": "https://www.tradingview.com/chart/?symbol=COMEX:GC1!",
        "search_query": "Gold futures GC live price news Fed interest rates today"
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F",
        "tv_url": "https://www.tradingview.com/chart/?symbol=TVC:USOIL",
        "search_query": "Crude Oil WTI live price news OPEC geopolitical supply inventory today"
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X",
        "tv_url": "https://www.tradingview.com/chart/?symbol=FX:EURUSD",
        "search_query": "EURUSD live price forex news ECB Fed economic calendar today"
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X",
        "tv_url": "https://www.tradingview.com/chart/?symbol=FX:GBPUSD",
        "search_query": "GBPUSD live price forex news Bank of England Fed economic calendar today"
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X",
        "tv_url": "
