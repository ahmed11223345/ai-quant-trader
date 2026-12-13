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
    page_title="AI Global Macro & Live TradingView Terminal",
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

st.title("📡 المساعد الكمي الشامل + شاشة البث الحي (Real-Time)")
st.caption("بث حي لحظي للشارت من TradingView + البحث الحي في المفكرة الاقتصادية والسياسية + حماية الصفقات")

# 2. التحقق من المفتاح
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

# 3. قاعدة بيانات الأصول (مربوطة برموز البث الحي في TradingView + بيانات التحليل)
ASSETS = {
    "الذهب (Gold XAU/USD)": {
        "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "search_query": "Gold XAUUSD price news Fed interest rates inflation geopolitical today",
        "drivers": [("مؤشر الدولار DXY", "DX-Y.NYB"), ("عوائد السندات 10Y", "^TNX"), ("صندوق الذهب GLD", "GLD")],
        "news_syms": ["GC=F", "GLD", "DX-Y.NYB"]
    },
    "النفط الخام (Crude Oil WTI)": {
        "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "search_query": "Crude Oil WTI price news OPEC geopolitical supply inventory today",
        "drivers": [("مؤشر الدولار DXY", "DX-Y.NYB"), ("قطاع الطاقة XLE", "XLE"), ("صندوق النفط USO", "USO")],
        "news_syms": ["CL=F", "USO", "XLE"]
    },
    "اليورو / دولار (EUR/USD)": {
        "ticker": "EURUSD=X", "tv_symbol": "FX:EURUSD",
        "search_query": "EURUSD forex news ECB Fed economic calendar today",
        "drivers": [("مؤشر الدولار DXY", "DX-Y.NYB"), ("عوائد السندات 10Y", "^TNX"), ("صندوق اليورو FXE", "FXE")],
        "news_syms": ["EURUSD=X", "DX-Y.NYB"]
    },
    "الجنيه الإسترليني / دولار (GBP/USD)": {
        "ticker": "GBPUSD=X", "tv_symbol": "FX:GBPUSD",
        "search_query": "GBPUSD forex news Bank of England Fed economic calendar today",
        "drivers": [("مؤشر الدولار DXY", "DX-Y.NYB"), ("عوائد السندات 10Y", "^TNX")],
        "news_syms": ["GBPUSD=X", "DX-Y.NYB"]
    },
    "الدولار / ين ياباني (USD/JPY)": {
        "ticker": "JPY=X", "tv_symbol": "FX:USDJPY",
        "search_query": "USDJPY forex news Bank of Japan Fed yields economic calendar today",
        "drivers": [("مؤشر الدولار DXY", "DX-Y.NYB"), ("عوائد السندات 10Y", "^TNX")],
        "news_syms": ["JPY=X", "DX-Y.NYB"]
    },
    "بيتكوين (Bitcoin BTC/USD)": {
        "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "search_query": "Bitcoin BTC price news ETF inflows Fed macro crypto today",
        "drivers": [("صندوق بلاك روك IBIT", "IBIT"), ("مؤشر ناسداك QQQ", "QQQ"), ("مؤشر الدولار DXY", "DX-Y.NYB")],
        "news_syms": ["BTC-USD", "IBIT"]
    },
    "إيثيريوم (Ethereum ETH/USD)": {
        "ticker": "ETH-USD", "tv_symbol": "BINANCE:ETHUSDT",
        "search_query": "Ethereum ETH price news ETF crypto market today",
        "drivers": [("بيتكوين BTC", "BTC-USD"), ("صندوق ETHA", "ETHA"), ("مؤشر ناسداك QQQ", "QQQ")],
        "news_syms": ["ETH-USD", "BTC-USD"]
    },
    "مؤشر ناسداك (NASDAQ 100)": {
        "ticker": "NQ=F", "tv_symbol": "CAPITALCOM:US100",
        "search_query": "NASDAQ 100 stock market news Fed inflation tech stocks today",
        "drivers": [("مؤشر الخوف VIX", "^VIX"), ("عوائد السندات 10Y", "^TNX"), ("صندوق QQQ", "QQQ")],
        "news_syms": ["QQQ", "^IXIC"]
    },
    "سهم إنفيديا (NVIDIA)": {
        "ticker": "NVDA", "tv_symbol": "NASDAQ:NVDA",
        "search_query": "NVIDIA NVDA stock news AI chips earnings analyst today",
        "drivers": [("قطاع الرقائق SMH", "SMH"), ("مؤشر ناسداك QQQ", "QQQ"), ("مؤشر الخوف VIX", "^VIX")],
        "news_syms": ["NVDA", "SMH"]
    },
    "سهم أبل (Apple)": {
        "ticker": "AAPL", "tv_symbol": "NASDAQ:AAPL",
        "search_query": "Apple AAPL stock news iPhone sales market today",
        "drivers": [("مؤشر ناسداك QQQ", "QQQ"), ("مؤشر S&P 500", "SPY"), ("مؤشر الخوف VIX", "^VIX")],
        "news_syms": ["AAPL", "QQQ"]
    },
    "سهم تسلا (Tesla)": {
        "ticker": "TSLA", "tv_symbol": "NASDAQ:TSLA",
        "search_query": "Tesla TSLA stock news Elon Musk EV deliveries today",
        "drivers": [("مؤشر ناسداك QQQ", "QQQ"), ("مؤشر الخوف VIX", "^VIX")],
        "news_syms": ["TSLA", "QQQ"]
    }
}

# 4. دالة عرض شارت البث الحي من TradingView (ثانية بثانية)
def render_live_tradingview_chart(tv_symbol, height=500):
    tv_html = f"""
    <div class="tradingview-widget-container" style="height:{height}px;width:100%;">
      <div id="tradingview_live_chart" style="height:calc(100% - 32px);width:100%;"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
      new TradingView.widget({{
        "autosize": true,
        "symbol": "{tv_symbol}",
        "interval": "15",
        "timezone": "Asia/Riyadh",
        "theme": "dark",
        "style": "1",
        "locale": "ar_AE",
        "enable_publishing": false,
        "allow_symbol_change": true,
        "hide_side_toolbar": false,
        "studies": ["STD;EMA", "STD;RSI"],
        "container_id": "tradingview_live_chart"
      }});
      </script>
    </div>
    """
    components.html(tv_html, height=height)

# 5. شريط الاختيار العلوي
col_a, col_b = st.columns([2, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي لعرض البث الحي والتحليل الشامل:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    st.write("")
    st.write("")
    if st.button("🔄 تحديث التحليل والأخبار الآن"):
        st.cache_data.clear()

# الحارس الذكي للصفقة المفتوحة
with st.expander("🛡️ تفعيل الحارس الذكي لصفقة مفتوحة حالياً (ينبهك فوراً إذا صدر خبر أو تغيرت السيولة)", expanded=False):
    g_col1, g_col2, g_col3, g_col4 = st.columns([1.2, 1.2, 1, 1])
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك في الصفقة:", min_value=0.0, value=0.0, format="%.4f")
    with g_col3:
        auto_watch = st.checkbox("تحديث تلقائي كل 60 ثانية", value=False)
    with g_col4:
        st.write("")
        st.caption("يبحث في الأخبار والسيولة كل دقيقة ويحذرك فوراً إذا انعكس السوق.")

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
st.info(f"🕒 **التاريخ والوقت:** {saudi_time_str} | **الجلسة:** {session_str}")

# 7. عرض شاشة البث الحي الفوري أولاً (تتحرك ثانية بثانية)
st.subheader(f"📺 شاشة البث الحي المباشر — {selected_asset_name}")
render_live_tradingview_chart(asset_info["tv_symbol"], height=480)

# 8. حساب المؤشرات وتدفق السيولة للذكاء الاصطناعي
def compute_metrics(df):
    if df is None or len(df) < 20:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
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

@st.cache_data(ttl=55)
def full_spectrum_scan(info):
    ticker = info["ticker"]
    tf_data = {}
    for label, (per, inter) in {"15m": ("5d", "15m"), "1h": ("1mo", "1h"), "1d": ("1y", "1d")}.items():
        raw = yf.download(ticker, period=per, interval=inter, progress=False)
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

    drivers_data = {}
    for d_name, d_sym in info["drivers"]:
        try:
            m_df = yf.download(d_sym, period="5d", interval="1h", progress=False)
            if not m_df.empty:
                if isinstance(m_df.columns, pd.MultiIndex):
                    m_df.columns = m_df.columns.get_level_values(0)
                c_now = float(m_df['Close'].iloc[-1])
                c_prev = float(m_df['Close'].iloc[-6]) if len(m_df) >= 6 else float(m_df['Close'].iloc[0])
                chg = ((c_now - c_prev) / c_prev) * 100
                drivers_data[d_name] = {"price": c_now, "change_pct": chg}
        except Exception:
            pass

    headlines = []
    for sym in info["news_syms"]:
        try:
            t_obj = yf.Ticker(sym)
            for item in (t_obj.news or [])[:5]:
                title = item.get("title") or item.get("content", {}).get("title", "")
                if title and title not in headlines:
                    headlines.append(title)
        except Exception:
            pass

    return tf_data, drivers_data, headlines[:10]

# 9. العقل التحليلي المتصل ببحث جوجل الحي
def run_live_search_quant(key, asset_name, search_hint, tf_data, drivers, headlines, session_info, time_str, t_status, t_entry):
    client = genai.Client(api_key=key)
    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-latest"
    ]
    try:
        available = [
            m.name.replace("models/", "") for m in client.models.list()
            if "gemini" in m.name and "flash" in m.name and "tts" not in m.name and "image" not in m.name
        ]
        if available:
            candidate_models = available + candidate_models
    except Exception:
        pass

    m15 = tf_data.get("15m", {})
    h1 = tf_data.get("1h", {})
    d1 = tf_data.get("1d", {})
    price = m15.get("price", 0)

    drivers_text = "\n".join([f"- {k}: {v['price']:.2f} (تغير آخر ساعات: {v['change_pct']:+.2f}%)" for k, v in drivers.items()])
    news_text = "\n".join([f"- {h}" for h in headlines]) if headlines else "اعتمد على البحث الحي في جوجل."

    guardian_instruction = ""
    if t_status != "لا توجد صفقة مفتوحة":
        pnl_info = f"سعر الدخول: {t_entry:.4f} مقابل السعر الحالي: {price:.4f}" if t_entry > 0 else f"السعر الحالي: {price:.4f}"
        guardian_instruction = f"""
        ⚠️ تنبيه حرج — المستخدم لديه حالياً **{t_status}** ({pnl_info})!
        ابدأ ردك فوراً بقسم خاص بعنوان: `### 🚨 تحديث الحارس الحي لصفقتك المفتوحة`
        افحص الأخبار العاجلة وحركة السيولة الآن وأخبره بوضوح: هل يستمر في الصفقة أم يغلقها فوراً بسبب تغير السيولة أو صدور خبر معاكس؟
        """

    prompt = f"""
    أنت مدير صندوق تحوط كمي خارق متصل بالإنترنت الحي. المستخدم يطلب تحليلاً شاملاً للأصل ({asset_name}).
    التاريخ والوقت الحالي: {time_str} | الجلسة: {session_info}

    **تعليمات البحث الإلزامية:**
    استخدم أداة **بحث جوجل (Google Search)** الآن للبحث عن: `{search_hint}` وأيضاً عن **المفكرة الاقتصادية والسياسية اليوم (Economic Calendar & Geopolitical News today)** لمعرفة كل الأخبار والبيانات الاقتصادية (الفائدة، التضخم، البطالة، تصريحات الفيدرالي، الحروب والتوترات، أخبار الشركات) التي قد تؤثر على ({asset_name}) اليوم.

    {guardian_instruction}

    البيانات الفنية والسيولة اللحظية للأصل ({asset_name}):
    - السعر الحالي: {price:.4f}
    - إطار 15 دقيقة: الاتجاه {"صاعد" if m15.get('ema20',0)>m15.get('ema50',0) else "هابط"} | تدفق السيولة MFI: {m15.get('mfi',50):.1f}/100 | حجم السيولة النسبي: {m15.get('rel_vol',1):.2f}x | التقلب ATR: {m15.get('atr',0):.4f}
    - إطار الساعة (1H): الاتجاه {"صاعد" if h1.get('ema20',0)>h1.get('ema50',0) else "هابط"} | تدفق السيولة MFI: {h1.get('mfi',50):.1f}/100 | RSI: {h1.get('rsi',50):.1f}
    - الإطار اليومي (1D): الاتجاه العام {"صاعد" if d1.get('ema20',0)>d1.get('ema50',0) else "هابط"} | RSI: {d1.get('rsi',50):.1f}

    المؤثرات والأسواق المرتبطة:
    {drivers_text}

    عناوين أولية من السوق:
    {news_text}

    اكتب التقرير التنفيذي الحاسم باللغة العربية بالهيكل التالي فقط:
    ### 1. 🚦 القرار النهائي ونسبة الاحتمال
    - **التوصية المباشرة:** (اشتري الآن 🟢 / بيع الآن 🔴 / انتظر 🟡)
    - **نسبة التوقع:** (اذكر النسبة المئوية الدقيقة والإطار الزمني الأنسب، مثلاً: احتمال الصعود 78% على إطار 15 دقيقة / الساعة)

    ### 2. 📅 المفكرة الاقتصادية والأخبار السياسية المفتوحة اليوم
    - اذكر أهم الأخبار الاقتصادية والسياسية التي وجدتها في البحث الحي اليوم، وهل تأثيرها إيجابي أم سلبي على ({asset_name}) خلال الساعات القادمة.

    ### 3. 🌊 حركة السيولة (من يشتري ومن يبيع؟)
    - لخّص تدفق الأموال المؤسسية وحركة الدولار/القطاع المرتبط به الآن.

    ### 4. ⏱️ توقيت الصفقة وأرقامها الجاهزة
    - **متى تبدأ الصفقة ومتى تنتهي؟** (حدد توقيت الدخول ومدة الصفقة المتوقعة اليوم)
    - **نقطة الدخول:** {price:.4f} | **الهدف:** (رقم دقيق) | **وقف الخسارة:** (رقم دقيق)
    """

    search_tool = types.Tool(google_search=types.GoogleSearch())
    config_with_search = types.GenerateContentConfig(tools=[search_tool])

    last_err = ""
    for model_name in dict.fromkeys(candidate_models):
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config_with_search
            )
            return res.text, True
        except Exception as e:
            last_err = str(e)
            try:
                res = client.models.generate_content(model=model_name, contents=prompt)
                return res.text, False
            except Exception:
                continue
    raise RuntimeError(last_err)

# 10. عرض المؤشرات والتقرير الشامل أسفل شاشة البث الحي
with st.spinner(f"جاري تحليل السيولة والأخبار والمفكرة الاقتصادية لـ {selected_asset_name}..."):
    tf_data, drivers_data, news_headlines = full_spectrum_scan(asset_info)
    
    if tf_data and "15m" in tf_data:
        m15 = tf_data["15m"]
        cols = st.columns(4)
        cols[0].metric(f"آخر إغلاق ({selected_asset_name})", f"{m15['price']:,.4f}")
        mfi_tag = "سيولة شرائية 🟢" if m15['mfi'] > 60 else ("سيولة بيعية 🔴" if m15['mfi'] < 40 else "سيولة متوازنة 🟡")
        cols[1].metric("تدفق الأموال (MFI)", f"{m15['mfi']:.0f}/100", mfi_tag)
        cols[2].metric("نشاط التداول اللحظي", f"{m15['rel_vol']:.1f}x", "زخم عالي 🔥" if m15['rel_vol'] > 1.2 else "طبيعي")
        if drivers_data:
            d_name = list(drivers_data.keys())[0]
            d_val = drivers_data[d_name]
            cols[3].metric(d_name, f"{d_val['price']:,.2f}", f"{d_val['change_pct']:+.2f}%")

        try:
            report, search_active = run_live_search_quant(
                api_key, selected_asset_name, asset_info["search_query"],
                tf_data, drivers_data, news_headlines,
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
        except Exception as e:
            st.error(f"حدث خطأ أثناء التحليل: {e}")
    else:
        st.warning("شاشة البث الحي أعلاه تعمل الآن؛ أما التحليل الرقمي للسيولة فينتظر افتتاح الجلسة القادمة لهذا الأصل.")

if auto_watch:
    time.sleep(60)
    st.cache_data.clear()
    st.rerun()
