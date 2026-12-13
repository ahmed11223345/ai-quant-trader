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
        padding: 18px;
        margin-top: 12px;
        margin-bottom: 18px;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: bold;
        min-height: 52px;
        font-size: 16px;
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

st.title("⚡ منصة البث الحي والمستشار الكمي")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    live_stream_mode = st.checkbox("🔴 تحديث السعر تلقائياً", value=False)
with col_c:
    st.link_button("📈 شارت TradingView", asset_info["tv_url"])

with st.expander("🛡️ الحارس الذكي لصفقة مفتوحة حالياً (أو تحديد سعر منصتك)", expanded=False):
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك / السعر على منصتك:", min_value=0.0, value=0.0, format="%.4f")

@st.cache_data(ttl=25)
def fetch_single_asset(ticker):
    try:
        df = yf.Ticker(ticker).history(period="5d", interval="15m")
        if df is None or len(df) < 10:
            return None
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
        
        if 'Volume' in df.columns and df['Volume'].sum() > 0:
            typical_price = (df['High'] + df['Low'] + df['Close']) / 3
            money_flow = typical_price * df['Volume']
            pos_flow = np.where(typical_price > typical_price.shift(1), money_flow, 0)
            neg_flow = np.where(typical_price < typical_price.shift(1), money_flow, 0)
            pos_sum = pd.Series(pos_flow, index=df.index).rolling(14).sum()
            neg_sum = pd.Series(neg_flow, index=df.index).rolling(14).sum()
            df['MFI'] = 100 - (100 / (1 + (pos_sum / np.where(neg_sum == 0, 1, neg_sum))))
            vol_mean = df['Volume'].rolling(20).mean()
            df['Rel_Vol'] = np.where(vol_mean > 0, df['Volume'] / vol_mean, 1.0)
        else:
            delta = df['Close'].diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / np.where(loss == 0, 1, loss)
            df['MFI'] = 100 - (100 / (1 + rs))
            df['Rel_Vol'] = 1.0
        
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
            "rel_vol": float(last['Rel_Vol']) if not np.isnan(last['Rel_Vol']) else 1.0
        }
    except Exception:
        return None

if "saved_report" not in st.session_state:
    st.session_state["saved_report"] = ""
if "saved_asset" not in st.session_state:
    st.session_state["saved_asset"] = ""

if st.button("🚀 اضغط هنا للتحليل العميق والبحث الحي في المفكرة الاقتصادية والأخبار", type="primary"):
    with st.spinner("⏳ جاري البحث في أخبار اليوم والمفكرة الاقتصادية وتحليل السوق..."):
        client = genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})
        now_utc = datetime.now(timezone.utc)
        saudi_time = f"{now_utc.strftime('%Y-%m-%d')} | {(now_utc.hour + 3) % 24:02d}:{now_utc.minute:02d} بتوقيت مكة"
        
        temp_data = fetch_single_asset(asset_info["ticker"])
        active_price = entry_price_input if entry_price_input > 0 else (temp_data['price'] if temp_data else 0.0)
        
        if temp_data:
            tech_context = f"السعر المعتمد={active_price:.4f}، الاتجاه={'صاعد' if temp_data['ema20']>temp_data['ema50'] else 'هابط'}، قوة السيولة والزخم={temp_data['mfi']:.0f}/100."
        else:
            tech_context = f"السعر المدخل={active_price:.4f}. ابحث عن السعر الفوري المباشر من جوجل."

        guardian_note = ""
        if trade_status != "لا توجد صفقة مفتوحة":
            guardian_note = f"⚠️ تنبيه: المستخدم لديه حالياً {trade_status} بسعر دخول {entry_price_input}. ابدأ ردك بقسم `### 🚨 قرار الحارس لصفقتك المفتوحة` وأخبره هل يستمر أم يغلق فوراً."

        prompt = f"""
        أنت مستشار تداول كمي. الوقت: {saudi_time}. الأصل: {selected_asset_name}.
        استخدم **بحث جوجل (Google Search)** للبحث عن: `{asset_info['search_query']}` وأخبار **المفكرة الاقتصادية والسياسية اليوم**.
        {guardian_note}
        البيانات الفنية: {tech_context}

        اكتب التقرير بالعربية بالهيكل التالي فقط:
        ### 1. 🚦 القرار النهائي ونسبة الاحتمال
        - **التوصية:** (اشتري الآن 🟢 / بيع الآن 🔴 / انتظر 🟡) | **نسبة الاحتمال:** (نسبة دقيقة)
        ### 2. 📅 المفكرة الاقتصادية والأخبار الحية اليوم
        - أهم الأخبار وتأثيرها المباشر الآن.
        ### 3. ⏱️ توقيت الصفقة وأرقامها
        - **المدة المتوقعة:** (متى تبدأ ومتى تنتهي)
        - **الدخول:** {active_price:.4f} | **الهدف:** (رقم دقيق بناءً على سعر الدخول) | **وقف الخسارة:** (رقم دقيق بناءً على سعر الدخول)
        """
        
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
        res_text = ""
        last_error = ""
        
        for m_name in dict.fromkeys(candidate_models):
            try:
                r = client.models.generate_content(
                    model=m_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(tools=[search_tool])
                )
                if r and r.text:
                    res_text = r.text
                    break
            except Exception as e1:
                last_error = str(e1)
                try:
                    r = client.models.generate_content(model=m_name, contents=prompt)
                    if r and r.text:
                        res_text = r.text
                        break
                except Exception as e2:
                    last_error = str(e2)
                    continue
        
        if res_text:
            st.session_state["saved_report"] = res_text
            st.session_state["saved_asset"] = selected_asset_name
        else:
            st.error(f"⚠️ تعذر جلب التقرير من Gemini. السبب التقني: {last_error}")

if st.session_state["saved_report"] and st.session_state["saved_asset"] == selected_asset_name:
    st.markdown('<div class="master-card">', unsafe_allow_html=True)
    st.markdown(st.session_state["saved_report"])
    st.markdown('</div>', unsafe_allow_html=True)

asset_data = fetch_single_asset(asset_info["ticker"])
if asset_data:
    m_cols = st.columns(3)
    m_cols[0].metric(f"السعر المباشر ({selected_asset_name})", f"{asset_data['price']:,.4f}", f"{asset_data['chg']:+.2f}%")
    mfi_tag = "سيولة شرائية 🟢" if asset_data['mfi'] > 60 else ("سيولة بيعية 🔴" if asset_data['mfi'] < 40 else "متوازنة 🟡")
    m_cols[1].metric("مؤشر السيولة والزخم", f"{asset_data['mfi']:.0f}/100", mfi_tag)
    m_cols[2].metric("نشاط التداول", f"{asset_data['rel_vol']:.1f}x", "زخم عالي 🔥" if asset_data['rel_vol'] > 1.2 else "طبيعي")

    df_plot = asset_data["df"].tail(60)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_plot.index, open=df_plot['Open'], high=df_plot['High'], low=df_plot['Low'], close=df_plot['Close'], name="السعر"))
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['EMA_20'], line=dict(color='#38bdf8', width=1.5), name="EMA 20"))
    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=340, margin=dict(l=5, r=5, t=10, b=5))
    st.plotly_chart(fig, use_container_width=True)

if live_stream_mode:
    time.sleep(25)
    st.rerun()
