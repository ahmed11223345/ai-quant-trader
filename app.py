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

# 1. إعدادات الصفحة
st.set_page_config(
    page_title="AI Live Quant Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp { background-color: #090d16; color: #f3f4f6; }
    .ticker-bar {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 15px;
    }
    .master-card {
        background: linear-gradient(145deg, #111827 0%, #1e293b 100%);
        border: 2px solid #3b82f6;
        border-radius: 12px;
        padding: 20px;
        margin-top: 12px;
        margin-bottom: 18px;
    }
    .guardian-alert-danger {
        background-color: #450a0a;
        border: 2px solid #ef4444;
        border-radius: 10px;
        padding: 18px;
        color: #fecaca;
        margin-top: 12px;
    }
    .guardian-alert-safe {
        background-color: #052e16;
        border: 2px solid #22c55e;
        border-radius: 10px;
        padding: 18px;
        color: #bbf7d0;
        margin-top: 12px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
        height: 46px;
    }
</style>
""", unsafe_allow_html=True)

# 2. التحقق من المفتاح
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

# 3. قاعدة بيانات الأصول
ASSETS = {
    "الذهب (Gold XAU/USD)": {
        "ticker": "GC=F", "tv_url": "https://www.tradingview.com/chart/?symbol=OANDA:XAUUSD",
        "search_query": "Gold XAUUSD price news Fed interest rates inflation geopolitical today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F", "tv_url": "https://www.tradingview.com/chart/?symbol=TVC:USOIL",
        "search_query": "Crude Oil WTI price news OPEC geopolitical supply inventory today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:EURUSD",
        "search_query": "EURUSD forex news ECB Fed economic calendar today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:GBPUSD",
        "search_query": "GBPUSD forex news Bank of England Fed economic calendar today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X", "tv_url": "https://www.tradingview.com/chart/?symbol=FX:USDJPY",
        "search_query": "USDJPY forex news Bank of Japan Fed yields economic calendar today",
        "driver_name": "عوائد السندات 10Y", "driver_sym": "^TNX"
    },
    "بيتكوين (Bitcoin BTC/USD)": {
        "ticker": "BTC-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:BTCUSDT",
        "search_query": "Bitcoin BTC price news ETF inflows Fed macro crypto today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    },
    "إيثيريوم (Ethereum ETH/USD)": {
        "ticker": "ETH-USD", "tv_url": "https://www.tradingview.com/chart/?symbol=BINANCE:ETHUSDT",
        "search_query": "Ethereum ETH price news ETF crypto market today",
        "driver_name": "بيتكوين BTC", "driver_sym": "BTC-USD"
    },
    "مؤشر ناسداك (NASDAQ 100)": {
        "ticker": "NQ=F", "tv_url": "https://www.tradingview.com/chart/?symbol=CAPITALCOM:US100",
        "search_query": "NASDAQ 100 stock market news Fed inflation tech stocks today",
        "driver_name": "مؤشر الخوف VIX", "driver_sym": "^VIX"
    },
    "سهم إنفيديا (NVIDIA)": {
        "ticker": "NVDA", "tv_url": "https://www.tradingview.com/chart/?symbol=NASDAQ:NVDA",
        "search_query": "NVIDIA NVDA stock news AI chips earnings analyst today",
        "driver_name": "قطاع الرقائق SMH", "driver_sym": "SMH"
    },
    "سهم أبل (Apple)": {
        "ticker": "AAPL", "tv_url": "https://www.tradingview.com/chart/?symbol=NASDAQ:AAPL",
        "search_query": "Apple AAPL stock news iPhone sales market today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    },
    "سهم تسلا (Tesla)": {
        "ticker": "TSLA", "tv_url": "https://www.tradingview.com/chart/?symbol=NASDAQ:TSLA",
        "search_query": "Tesla TSLA stock news Elon Musk EV deliveries today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    }
}

# 4. شريط الأسعار اللحظي لجميع الأسواق (يُجلب في ضربة واحدة سريعة)
@st.cache_data(ttl=20)
def get_live_market_board():
    symbols = ["GC=F", "CL=F", "EURUSD=X", "GBPUSD=X", "BTC-USD", "NQ=F"]
    names = ["الذهب", "النفط", "يورو/دولار", "باوند/دولار", "بيتكوين", "ناسداك"]
    board = []
    try:
        data = yf.download(symbols, period="2d", interval="15m", progress=False, timeout=8)['Close']
        for sym, name in zip(symbols, names):
            if sym in data.columns:
                series = data[sym].dropna()
                if len(series) >= 2:
                    curr = float(series.iloc[-1])
                    prev = float(series.iloc[-2])
                    chg = ((curr - prev) / prev) * 100
                    board.append((name, curr, chg))
    except Exception:
        pass
    return board

st.title("⚡ منصة البث الحي والمستشار الكمي")

live_board = get_live_market_board()
if live_board:
    b_cols = st.columns(len(live_board))
    for idx, (b_name, b_price, b_chg) in enumerate(live_board):
        b_cols[idx].metric(b_name, f"{b_price:,.4f}" if b_price < 10 else f"{b_price:,.2f}", f"{b_chg:+.2f}%")

st.divider()

# 5. شريط التحكم السريع
col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    st.write("")
    st.write("")
    live_stream_mode = st.checkbox("🔴 بث حي مستمر (كل 15 ثانية)", value=False)
with col_c:
    st.write("")
    st.write("")
    st.link_button("📈 شارت TradingView", asset_info["tv_url"])

# الحارس الذكي للصفقة المفتوحة
with st.expander("🛡️ الحارس الذكي لصفقة مفتوحة حالياً", expanded=False):
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك:", min_value=0.0, value=0.0, format="%.4f")

# 6. دوال الحساب السريع
def compute_metrics(df):
    if df is None or len(df) < 15:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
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
    
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    true_range = np.max(pd.concat([high_low, high_close, low_close], axis=1), axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    return df

@st.cache_data(ttl=15)
def fetch_asset_fast(ticker):
    raw = yf.download(ticker, period="2d", interval="5m", progress=False, timeout=8)
    proc = compute_metrics(raw)
    if proc is None:
        return None
    last = proc.iloc[-1]
    return {
        "df": proc,
        "price": float(last['Close']),
        "ema20": float(last['EMA_20']),
        "ema50": float(last['EMA_50']),
        "mfi": float(last['MFI']) if not np.isnan(last['MFI']) else 50.0,
        "rel_vol": float(last['Rel_Vol']),
        "atr": float(last['ATR'])
    }

asset_data = fetch_asset_fast(asset_info["ticker"])

if asset_data:
    # عرض المؤشرات والشارت فوراً بدون انتظار الذكاء الاصطناعي
    m_cols = st.columns(3)
    m_cols[0].metric(f"السعر المباشر ({selected_asset_name})", f"{asset_data['price']:,.4f}")
    mfi_tag = "سيولة شرائية 🟢" if asset_data['mfi'] > 60 else ("سيولة بيعية 🔴" if asset_data['mfi'] < 40 else "متوازنة 🟡")
    m_cols[1].metric("تدفق السيولة (MFI)", f"{asset_data['mfi']:.0f}/100", mfi_tag)
    m_cols[2].metric("نشاط التداول", f"{asset_data['rel_vol']:.1f}x", "زخم عالي 🔥" if asset_data['rel_vol'] > 1.2 else "طبيعي")

    # زر تشغيل التحليل العميق والبحث الحي
    run_ai = st.button("🚀 اضغط هنا للتحليل العميق والبحث الحي في المفكرة الاقتصادية والأخبار", type="primary")
    
    if run_ai or live_stream_mode:
        with st.spinner("جاري البحث الحي في الإنترنت والمفكرة الاقتصادية وتحليل السيولة..."):
            client = genai.Client(api_key=api_key)
            now_utc = datetime.now(timezone.utc)
            saudi_time = f"{now_utc.strftime('%Y-%m-%d')} | {(now_utc.hour + 3) % 24:02d}:{now_utc.minute:02d} بتوقيت مكة"
            
            guardian_note = ""
            if trade_status != "لا توجد صفقة مفتوحة":
                guardian_note = f"⚠️ تنبيه: المستخدم لديه حالياً {trade_status} بسعر دخول {entry_price_input}. ابدأ ردك بقسم `### 🚨 قرار الحارس لصفقتك المفتوحة` وأخبره هل يستمر أم يغلق فوراً."

            prompt = f"""
            أنت مستشار تداول كمي. الوقت: {saudi_time}. الأصل: {selected_asset_name}.
            استخدم **بحث جوجل (Google Search)** للبحث عن: `{asset_info['search_query']}` وأخبار **المفكرة الاقتصادية والسياسية اليوم**.
            {guardian_note}
            البيانات اللحظية: السعر={asset_data['price']:.4f}، الاتجاه={'صاعد' if asset_data['ema20']>asset_data['ema50'] else 'هابط'}، تدفق السيولة MFI={asset_data['mfi']:.0f}/100، التقلب ATR={asset_data['atr']:.4f}.

            اكتب التقرير بالعربية بالهيكل التالي فقط:
            ### 1. 🚦 القرار النهائي ونسبة الاحتمال
            - **التوصية:** (اشتري الآن 🟢 / بيع الآن 🔴 / انتظر 🟡) | **نسبة الاحتمال:** (نسبة دقيقة)
            ### 2. 📅 المفكرة الاقتصادية والأخبار الحية اليوم
            - أهم الأخبار وتأثيرها المباشر الآن.
            ### 3. ⏱️ توقيت الصفقة وأرقامها
            - **المدة المتوقعة:** (متى تبدأ ومتى تنتهي)
            - **الدخول:** {asset_data['price']:.4f} | **الهدف:** (رقم دقيق) | **وقف الخسارة:** (رقم دقيق)
            """
            
            search_tool = types.Tool(google_search=types.GoogleSearch())
            res_text = ""
            for m_name in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest"]:
                try:
                    r = client.models.generate_content(model=m_name, contents=prompt, config=types.GenerateContentConfig(tools=[search_tool]))
                    res_text = r.text
                    break
                except Exception:
                    try:
                        r = client.models.generate_content(model=m_name, contents=prompt)
                        res_text = r.text
                        break
                    except Exception:
                        continue
            
            if res_text:
                st.markdown('<div class="master-card">', unsafe_allow_html=True)
                st.markdown(res_text)
                st.markdown('</div>', unsafe_allow_html=True)

    # الشارت الحي السريع (5 دقائق)
    df_plot = asset_data["df"].tail(60)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_plot.index, open=df_plot['Open'], high=df_plot['High'], low=df_plot['Low'], close=df_plot['Close'], name="السعر"))
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['EMA_20'], line=dict(color='#38bdf8', width=1.5), name="EMA 20"))
    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=360, margin=dict(l=5, r=5, t=10, b=5))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("السوق مغلق حالياً لهذا الأصل. جرب اختيار البيتكوين.")

if live_stream_mode:
    time.sleep(15)
    st.rerun()
