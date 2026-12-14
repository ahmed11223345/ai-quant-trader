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
        margin-top: 12px;
        margin-bottom: 18px;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .quant-box {
        background: linear-gradient(145deg, #0f172a 0%, #1e1b4b 100%);
        border: 1.5px solid #8b5cf6;
        border-radius: 12px;
        padding: 16px;
        margin-top: 10px;
        margin-bottom: 14px;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .radar-card {
        background: linear-gradient(145deg, #064e3b 0%, #0f172a 100%);
        border: 1.5px solid #10b981;
        border-radius: 12px;
        padding: 14px;
        margin-top: 10px;
        margin-bottom: 14px;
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
        "ticker": "XAUUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=OANDA:XAUUSD",
        "search_query": "XAUUSD spot gold live price news Fed interest rates inflation today"
    },
    "الذهب العقود الآجلة (Gold Futures)": {
        "ticker": "GC=F", "tv_url": "https://www.tradingview.com/chart/?symbol=COMEX:GC1!",
        "search_query": "Gold futures GC live price news Fed interest rates today"
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F", "tv_url": "https://www.tradingview.com/chart/?symbol=TVC:USOIL",
        "search_query": "Crude Oil WTI live price news OPEC geopolitical supply inventory today"
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:EURUSD",
        "search_query": "EURUSD live price forex news ECB Fed economic calendar today"
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:GBPUSD",
        "search_query": "GBPUSD live price forex news Bank of England Fed economic calendar today"
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:USDJPY",
        "search_query": "USDJPY live price forex news Bank of Japan Fed yields economic calendar today"
    },
    "بيتكوين (Bitcoin BTC/USD)": {
        "ticker": "BTC-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:BTCUSDT",
        "search_query": "Bitcoin BTC live price news ETF inflows Fed macro crypto today"
    },
    "إيثيريوم (Ethereum ETH/USD)": {
        "ticker": "ETH-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:ETHUSDT",
        "search_query": "Ethereum ETH live price news ETF crypto market today"
    },
    "مؤشر ناسداك (NASDAQ 100)": {
        "ticker": "NQ=F", "tv_url": "https://www.tradingview.com/chart/?symbol=CAPITALCOM:US100",
        "search_query": "NASDAQ 100 live price stock market news Fed inflation tech stocks today"
    },
    "سهم إنفيديا (NVIDIA)": {
        "ticker": "NVDA", "tv_url": "https://www.tradingview.com/chart/?symbol=NASDAQ:NVDA",
        "search_query": "NVIDIA NVDA live stock price news AI chips earnings analyst today"
    }
}

@st.cache_data(ttl=25)
def analyze_quant_micro(ticker):
    try:
        df_5m = yf.Ticker(ticker).history(period="2d", interval="5m")
        if df_5m is None or len(df_5m) < 30:
            df_5m = yf.Ticker(ticker).history(period="5d", interval="15m")
        if df_5m is None or len(df_5m) < 25:
            return None

        close = df_5m['Close'].astype(float)
        high = df_5m['High'].astype(float)
        low = df_5m['Low'].astype(float)
        curr_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        chg = ((curr_price - prev_price) / prev_price) * 100

        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        z_score = float((curr_price - sma20.iloc[-1]) / std20.iloc[-1]) if std20.iloc[-1] > 0 else 0.0

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(7).mean()
        loss = (-delta.clip(upper=0)).rolling(7).mean()
        rs = gain / np.where(loss == 0, 1e-9, loss)
        rsi7 = float((100 - (100 / (1 + rs))).iloc[-1])

        bb_width = (4 * std20) / sma20
        squeeze_ratio = float(bb_width.iloc[-1] / bb_width.rolling(20).mean().iloc[-1]) if bb_width.rolling(20).mean().iloc[-1] > 0 else 1.0

        returns = np.log(close / close.shift(1)).dropna().tail(60)
        vol = float(returns.std()) if len(returns) > 5 else 0.001
        drift = float(returns.mean()) if len(returns) > 5 else 0.0

        reversion_pull = -0.35 * z_score * vol
        adjusted_drift = (0.4 * drift) + reversion_pull

        np.random.seed(42)
        shocks = np.random.normal(adjusted_drift, vol, (1000, 3))
        sim_paths = curr_price * np.exp(np.cumsum(shocks, axis=1))
        end_prices = sim_paths[:, -1]

        prob_up = float(np.mean(end_prices > curr_price) * 100)
        prob_down = 100.0 - prob_up

        if z_score <= -1.3 or rsi7 <= 28:
            signal = "شراء تصحيحي (ارتداد صاعد 🟢)"
            win_prob = min(78.0, max(58.0, prob_up + abs(z_score) * 4))
            target_price = float(np.percentile(end_prices, 75))
            stop_price = curr_price - (abs(target_price - curr_price) * 0.65)
        elif z_score >= 1.3 or rsi7 >= 72:
            signal = "بيع تصحيحي (ارتداد هابط 🔴)"
            win_prob = min(78.0, max(58.0, prob_down + abs(z_score) * 4))
            target_price = float(np.percentile(end_prices, 25))
            stop_price = curr_price + (abs(curr_price - target_price) * 0.65)
        elif squeeze_ratio < 0.72:
            signal = "انضغاط سعري (استعداد لانفجار ⚡)"
            win_prob = 64.0
            if prob_up >= 50:
                target_price = float(np.percentile(end_prices, 80))
                stop_price = float(np.percentile(end_prices, 30))
            else:
                target_price = float(np.percentile(end_prices, 20))
                stop_price = float(np.percentile(end_prices, 70))
        else:
            if prob_up >= 56:
                signal = "ميل صاعد قصير المدى 🟢"
                win_prob = prob_up
                target_price = float(np.percentile(end_prices, 70))
                stop_price = float(np.percentile(end_prices, 35))
            elif prob_down >= 56:
                signal = "ميل هابط قصير المدى 🔴"
                win_prob = prob_down
                target_price = float(np.percentile(end_prices, 30))
                stop_price = float(np.percentile(end_prices, 65))
            else:
                signal = "تذبذب عرضي (انتظر تشبع 🟡)"
                win_prob = max(prob_up, prob_down)
                target_price = float(np.percentile(end_prices, 65))
                stop_price = float(np.percentile(end_prices, 35))

        expected_move_pct = abs((target_price - curr_price) / curr_price) * 100
        df_5m['EMA_20'] = close.ewm(span=20, adjust=False).mean()
        return {
            "df": df_5m,
            "price": curr_price,
            "chg": chg,
            "z_score": z_score,
            "rsi7": rsi7,
            "squeeze_ratio": squeeze_ratio,
            "prob_up": prob_up,
            "prob_down": prob_down,
            "signal": signal,
            "win_prob": win_prob,
            "target_price": target_price,
            "stop_price": stop_price,
            "expected_move_pct": expected_move_pct,
            "expected_points": abs(target_price - curr_price)
        }
    except Exception:
        return None

def call_gemini_smart(prompt_text, use_search=True):
    client = genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})
    candidate_models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-2.0-flash"]
    try:
        dynamic_models = [
            m.name.replace("models/", "")
            for m in client.models.list()
            if "flash" in m.name.lower() and "image" not in m.name.lower() and "audio" not in m.name.lower()
        ]
        if dynamic_models:
            candidate_models = dynamic_models + candidate_models
    except Exception:
        pass

    search_tool = types.Tool(google_search=types.GoogleSearch())
    last_error = ""
    for m_name in dict.fromkeys(candidate_models):
        try:
            if use_search:
                r = client.models.generate_content(
                    model=m_name,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(tools=[search_tool])
                )
            else:
                r = client.models.generate_content(model=m_name, contents=prompt_text)
            if r and r.text:
                return r.text, ""
        except Exception as e1:
            last_error = str(e1)
            try:
                r = client.models.generate_content(model=m_name, contents=prompt_text)
                if r and r.text:
                    return r.text, ""
            except Exception as e2:
                last_error = str(e2)
                continue
    return "", last_error

st.title("⚡ منصة البث الحي ومساعد التداول الذكي")

# 1. زر الرادار الشامل
if st.button("📡 رادار الفرص السريعة (مسح كل الأسواق لصفقات الـ 10–15 دقيقة القادمة)"):
    with st.spinner("📡 جاري مسح جميع الأصول وحساب احتمالات التصحيح والربح..."):
        opportunities = []
        for name, info in ASSETS.items():
            q = analyze_quant_micro(info["ticker"])
            if q:
                lev = 20 if ("BTC" in info["ticker"] or "ETH" in info["ticker"] or "NVDA" in info["ticker"]) else 100
                est_roi = q["expected_move_pct"] * lev
                opportunities.append({
                    "الأصل": name,
                    "السعر": f"{q['price']:,.4f}",
                    "التوصية": q["signal"],
                    "نسبة النجاح": f"{q['win_prob']:.1f}%",
                    "الهدف": f"{q['target_price']:,.4f}",
                    "الربح المتوقع": f"+{est_roi:.1f}% ({q['expected_points']:.2f} ن)",
                    "score": q["win_prob"] if "انتظر" not in q["signal"] else q["win_prob"] - 25
                })
        if opportunities:
            opp_df = pd.DataFrame(opportunities).sort_values(by="score", ascending=False).drop(columns=["score"])
            st.markdown('<div class="radar-card"><h4>📡 أقوى فرص الاسكالبينج الجاهزة خلال الـ
