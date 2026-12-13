import os
import time
from datetime import datetime, timezone
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types

# 1. إعدادات الصفحة
st.set_page_config(
    page_title="Live Market & AI Quant Terminal",
    page_icon="📡",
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
        margin-bottom: 18px;
    }
    .guardian-alert-danger {
        background-color: #450a0a;
        border: 2px solid #ef4444;
        border-radius: 10px;
        padding: 18px;
        color: #fecaca;
        margin-bottom: 18px;
    }
    .guardian-alert-safe {
        background-color: #052e16;
        border: 2px solid #22c55e;
        border-radius: 10px;
        padding: 18px;
        color: #bbf7d0;
        margin-bottom: 18px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# 2. شريط الأسعار الحي لجميع الأسواق لحظة بلحظة (خفيف جداً وسريع)
def render_live_ticker_tape():
    ticker_html = """
    <div class="tradingview-widget-container">
      <div class="tradingview-widget-container__widget"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-ticker-tape.js" async>
      {
        "symbols": [
          {"proName": "OANDA:XAUUSD", "title": "الذهب"},
          {"proName": "TVC:USOIL", "title": "النفط"},
          {"proName": "FX:EURUSD", "title": "يورو/دولار"},
          {"proName": "FX:GBPUSD", "title": "باوند/دولار"},
          {"proName": "FX:USDJPY", "title": "دولار/ين"},
          {"proName": "BINANCE:BTCUSDT", "title": "بيتكوين"},
          {"proName": "CAPITALCOM:US100", "title": "ناسداك"},
          {"proName": "NASDAQ:NVDA", "title": "إنفيديا"}
        ],
        "showSymbolLogo": true,
        "isTransparent": true,
        "displayMode": "adaptive",
        "colorTheme": "dark",
        "locale": "ar_AE"
      }
      </script>
    </div>
    """
    components.html(ticker_html, height=55)

# بطاقة البث الحي المصغرة للأصل المختار (ثانية بثانية بدون ثقل)
def render_live_mini_chart(tv_symbol):
    mini_html = f"""
    <div class="tradingview-widget-container">
      <div class="tradingview-widget-container__widget"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-mini-symbol-overview.js" async>
      {{
        "symbol": "{tv_symbol}",
        "width": "100%",
        "height": "220",
        "locale": "ar_AE",
        "dateRange": "1D",
        "colorTheme": "dark",
        "isTransparent": false,
        "autosize": true,
        "largeChartUrl": ""
      }}
      </script>
    </div>
    """
    components.html(mini_html, height=230)

render_live_ticker_tape()
st.title("📡 شاشة الأسعار الحية والمستشار الكمي")

# 3. التحقق من المفتاح
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

# 4. قاعدة بيانات الأصول
ASSETS = {
    "الذهب (Gold XAU/USD)": {
        "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "search_query": "Gold XAUUSD price news Fed interest rates inflation geopolitical today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "search_query": "Crude Oil WTI price news OPEC geopolitical supply inventory today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X", "tv_symbol": "FX:EURUSD",
        "search_query": "EURUSD forex news ECB Fed economic calendar today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X", "tv_symbol": "FX:GBPUSD",
        "search_query": "GBPUSD forex news Bank of England Fed economic calendar today",
        "driver_name": "مؤشر الدولار DXY", "driver_sym": "DX-Y.NYB"
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X", "tv_symbol": "FX:USDJPY",
        "search_query": "USDJPY forex news Bank of Japan Fed yields economic calendar today",
        "driver_name": "عوائد السندات 10Y", "driver_sym": "^TNX"
    },
    "بيتكوين (Bitcoin BTC/USD)": {
        "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "search_query": "Bitcoin BTC price news ETF inflows Fed macro crypto today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    },
    "إيثيريوم (Ethereum ETH/USD)": {
        "ticker": "ETH-USD", "tv_symbol": "BINANCE:ETHUSDT",
        "search_query": "Ethereum ETH price news ETF crypto market today",
        "driver_name": "بيتكوين BTC", "driver_sym": "BTC-USD"
    },
    "مؤشر ناسداك (NASDAQ 100)": {
        "ticker": "NQ=F", "tv_symbol": "CAPITALCOM:US100",
        "search_query": "NASDAQ 100 stock market news Fed inflation tech stocks today",
        "driver_name": "مؤشر الخوف VIX", "driver_sym": "^VIX"
    },
    "سهم إنفيديا (NVIDIA)": {
        "ticker": "NVDA", "tv_symbol": "NASDAQ:NVDA",
        "search_query": "NVIDIA NVDA stock news AI chips earnings analyst today",
        "driver_name": "قطاع الرقائق SMH", "driver_sym": "SMH"
    },
    "سهم أبل (Apple)": {
        "ticker": "AAPL", "tv_symbol": "NASDAQ:AAPL",
        "search_query": "Apple AAPL stock news iPhone sales market today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    },
    "سهم تسلا (Tesla)": {
        "ticker": "TSLA", "tv_symbol": "NASDAQ:TSLA",
        "search_query": "Tesla TSLA stock news Elon Musk EV deliveries today",
        "driver_name": "مؤشر ناسداك QQQ", "driver_sym": "QQQ"
    }
}

# 5. شريط الاختيار العلوي
col_a, col_b = st.columns([2.5, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي لمشاهدة البث الحي والتحليل:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    st.write("")
    st.write("")
    if st.button("🔄 تحديث التحليل والأخبار"):
        st.cache_data.clear()

# عرض بطاقة البث الحي الفوري للأصل المختار (تتحدث ثانية بثانية)
render_live_mini_chart(asset_info["tv_symbol"])

# الحارس الذكي للصفقة المفتوحة
with st.expander("🛡️ تفعيل الحارس الذكي لصفقة مفتوحة حالياً", expanded=False):
    g_col1, g_col2, g_col3 = st.columns([1.2, 1.2, 1])
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك في الصفقة:", min_value=0.0, value=0.0, format="%.4f")
    with g_col3:
        auto_watch = st.checkbox("مراقبة تلقائية كل 60 ثانية", value=False)

# 6. الجلسة والوقت
def get_market_session():
    now_utc = datetime.now(timezone.utc)
    hour = now_utc.hour
    saudi_h = (hour + 3) % 24
    sessions = []
    if 0 <= hour < 9:
        sessions.append("الجلسة الآسيوية")
    if 7 <= hour < 16:
        sessions.append("جلسة لندن")
    if 12 <= hour < 21:
        sessions.append("جلسة نيويورك")
    if 12 <= hour < 16:
        sessions.append("🔥 ذروة التداخل (لندن + نيويورك)")
    date_str = now_utc.strftime("%Y-%m-%d")
    return (" + ".join(sessions) if sessions else "فترة هدوء وتحديث عقود"), f"{date_str} | {saudi_h:02d}:{now_utc.minute:02d} بتوقيت مكة"

session_str, saudi_time_str = get_market_session()
st.info(f"🕒 **الوقت:** {saudi_time_str} | **الجلسة:** {session_str}")

# 7. حساب المؤشرات وتدفق السيولة بسرعة عالية
def compute_metrics(df):
    if df is None or len(df) < 15:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / np.where(loss == 0, 1e-9, loss)
    df['RSI'] = 100 - (100 / (1 + rs))
    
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

@st.cache_data(ttl=120)
def fast_market_scan(ticker, driver_sym):
    raw_15m = yf.download(ticker, period="3d", interval="15m", progress=False, timeout=10)
    raw_1h = yf.download(ticker, period="15d", interval="1h", progress=False, timeout=10)
    
    tf_data = {}
    for label, raw in [("15m", raw_15m), ("1h", raw_1h)]:
        proc = compute_metrics(raw)
        if proc is not None:
            last = proc.iloc[-1]
            tf_data[label] = {
                "price": float(last['Close']),
                "ema20": float(last['EMA_20']),
                "ema50": float(last['EMA_50']),
                "rsi": float(last['RSI']),
                "mfi": float(last['MFI']) if not np.isnan(last['MFI']) else 50.0,
                "rel_vol": float(last['Rel_Vol']),
                "atr": float(last['ATR'])
            }

    driver_info = None
    try:
        d_df = yf.download(driver_sym, period="2d", interval="1h", progress=False, timeout=8)
        if not d_df.empty:
            if isinstance(d_df.columns, pd.MultiIndex):
                d_df.columns = d_df.columns.get_level_values(0)
            c_now = float(d_df['Close'].iloc[-1])
            c_prev = float(d_df['Close'].iloc[-4]) if len(d_df) >= 4 else float(d_df['Close'].iloc[0])
            chg = ((c_now - c_prev) / c_prev) * 100
            driver_info = {"price": c_now, "change_pct": chg}
    except Exception:
        pass

    return tf_data, driver_info

# 8. العقل التحليلي المتصل ببحث جوجل الحي
@st.cache_data(ttl=180)
def get_cached_ai_verdict(key, asset_name, search_hint, price, m15_summary, h1_summary, driver_summary, session_info, time_str, t_status, t_entry):
    client = genai.Client(api_key=key)
    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-flash-latest"
    ]

    guardian_instruction = ""
    if t_status != "لا توجد صفقة مفتوحة":
        pnl_info = f"سعر الدخول: {t_entry:.4f} مقابل السعر الحالي: {price:.4f}" if t_entry > 0 else f"السعر الحالي: {price:.4f}"
        guardian_instruction = f"""
        ⚠️ تنبيه حرج — المستخدم لديه حالياً **{t_status}** ({pnl_info})!
        ابدأ ردك فوراً بقسم خاص بعنوان: `### 🚨 تحديث الحارس الحي لصفقتك المفتوحة`
        أخبره بوضوح: هل يستمر في الصفقة أم يغلقها فوراً بسبب تغير السيولة أو صدور خبر معاكس؟
        """

    prompt = f"""
    أنت مدير صندوق تحوط كمي متصل بالإنترنت الحي. المطلوب تحليل سريع وحاسم للأصل ({asset_name}).
    الوقت: {time_str} | الجلسة: {session_info}

    استخدم **بحث جوجل (Google Search)** للبحث عن: `{search_hint}` وأحداث **المفكرة الاقتصادية والسياسية اليوم** المؤثرة على ({asset_name}).

    {guardian_instruction}

    البيانات اللحظية:
    - السعر المرجعي: {price:.4f}
    - 15 دقيقة: {m15_summary}
    - الساعة: {h1_summary}
    - المؤثر المرتبط: {driver_summary}

    اكتب التقرير باللغة العربية بالهيكل التالي فقط:
    ### 1. 🚦 القرار النهائي ونسبة الاحتمال
    - **التوصية المباشرة:** (اشتري الآن 🟢 / بيع الآن 🔴 / انتظر 🟡)
    - **نسبة التوقع:** (نسبة مئوية دقيقة والإطار الأنسب)

    ### 2. 📅 المفكرة الاقتصادية والأخبار السياسية اليوم
    - أهم الأخبار التي وجدتها في البحث الحي وتأثيرها المباشر على ({asset_name}) اليوم.

    ### 3. 🌊 حركة السيولة وتوقيت الصفقة
    - **السيولة:** (من يسيطر: المشترون أم البائعون؟)
    - **توقيت البداية والنهاية:** (متى تدخل وكم مدة الصفقة المتوقعة)
    - **الهدف ووقف الخسارة:** (حدد مقدار الربح المتوقع ووقف الخسارة بالنقاط/الدولار بناءً على السعر الحي الظاهر في البطاقة أعلاه)
    """

    search_tool = types.Tool(google_search=types.GoogleSearch())
    config_with_search = types.GenerateContentConfig(tools=[search_tool])

    for model_name in candidate_models:
        try:
            res = client.models.generate_content(model=model_name, contents=prompt, config=config_with_search)
            return res.text, True
        except Exception:
            try:
                res = client.models.generate_content(model=model_name, contents=prompt)
                return res.text, False
            except Exception:
                continue
    return "تعذر الاتصال بنموذج الذكاء الاصطناعي حالياً، حاول التحديث بعد قليل.", False

# 9. التشغيل والعرض السريع
with st.spinner(f"⚡ جاري تحليل السيولة والأخبار لـ {selected_asset_name}..."):
    tf_data, driver_info = fast_market_scan(asset_info["ticker"], asset_info["driver_sym"])

    if tf_data and "15m" in tf_data:
        m15 = tf_data["15m"]
        h1 = tf_data.get("1h", m15)

        cols = st.columns(3)
        mfi_tag = "سيولة شرائية 🟢" if m15['mfi'] > 60 else ("سيولة بيعية 🔴" if m15['mfi'] < 40 else "متوازنة 🟡")
        cols[0].metric("تدفق الأموال (MFI)", f"{m15['mfi']:.0f}/100", mfi_tag)
        cols[1].metric("نشاط التداول", f"{m15['rel_vol']:.1f}x", "زخم عالي 🔥" if m15['rel_vol'] > 1.2 else "طبيعي")
        if driver_info:
            cols[2].metric(asset_info["driver_name"], f"{driver_info['price']:,.2f}", f"{driver_info['change_pct']:+.2f}%")

        m15_sum = f"اتجاه {'صاعد' if m15['ema20']>m15['ema50'] else 'هابط'}, MFI={m15['mfi']:.0f}, ATR={m15['atr']:.4f}"
        h1_sum = f"اتجاه {'صاعد' if h1['ema20']>h1['ema50'] else 'هابط'}, RSI={h1['rsi']:.0f}"
        drv_sum = f"{asset_info['driver_name']}: {driver_info['price']:.2f} ({driver_info['change_pct']:+.2f}%)" if driver_info else "غير متاح"

        report, search_active = get_cached_ai_verdict(
            api_key, selected_asset_name, asset_info["search_query"],
            m15["price"], m15_sum, h1_sum, drv_sum,
            session_str, saudi_time_str, trade_status, entry_price_input
        )

        if search_active:
            st.success("✅ متصل بمحرك البحث الحي والمفكرة الاقتصادية المفتوحة")

        if trade_status != "لا توجد صفقة مفتوحة":
            box_class = "guardian-alert-danger" if ("خروج" in report or "إغلاق" in report or "خطر" in report or "انعكاس" in report) else "guardian-alert-safe"
            st.markdown(f'<div class="{box_class}">', unsafe_allow_html=True)
            st.markdown(report)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="master-card">', unsafe_allow_html=True)
            st.markdown(report)
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("البث الحي أعلاه يعمل الآن؛ أما تحليل السيولة الآلي فينتظر افتتاح الجلسة القادمة.")

if auto_watch:
    time.sleep(60)
    st.cache_data.clear()
    st.rerun()
