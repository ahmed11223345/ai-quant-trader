import os
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from google import genai

# 1. إعدادات الصفحة والواجهة الاحترافية
st.set_page_config(
    page_title="AI Quant Terminal Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# تحسين المظهر العام
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        border-radius: 6px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 AI Quant Trading Terminal")
st.caption("منصة التحليل الكمي والذكاء الاصطناعي الفورية")

# 2. جلب مفتاح API تلقائياً من Secrets
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود في إعدادات Secrets.")
    st.stop()

# 3. اختيارات السوق والأصل المالي
col1, col2 = st.columns([2, 1])

ASSETS = {
    "الذهب (Gold XAU/USD)": "GC=F",
    "بيتكوين (Bitcoin BTC/USD)": "BTC-USD",
    "إيثيريوم (Ethereum ETH/USD)": "ETH-USD",
    "مؤشر ناسداك (NASDAQ 100)": "NQ=F",
    "مؤشر إس آند بي 500 (S&P 500)": "ES=F",
    "اليورو / دولار (EUR/USD)": "EURUSD=X",
    "النفط الخام (Crude Oil WTI)": "CL=F",
    "سهم إنفيديا (NVIDIA)": "NVDA",
    "سهم أبل (Apple)": "AAPL",
    "سهم تسلا (Tesla)": "TSLA"
}

TIMEFRAMES = {
    "15 دقيقة (مضاربة سريعة)": ("5d", "15m"),
    "ساعة واحدة (تداول يومي)": ("1mo", "1h"),
    "4 ساعات (سوينغ قصير)": ("3mo", "1h"),
    "يومي (اتجاه عام)": ("1y", "1d")
}

with col1:
    selected_asset_name = st.selectbox("اختر الأصل المالي:", list(ASSETS.keys()))
    ticker = ASSETS[selected_asset_name]

with col2:
    selected_tf_name = st.selectbox("الإطار الزمني:", list(TIMEFRAMES.keys()))
    period, interval = TIMEFRAMES[selected_tf_name]

# 4. دالة جلب البيانات وحساب المؤشرات الفنية
@st.cache_data(ttl=60)
def fetch_and_analyze(symbol, per, inter):
    df = yf.download(symbol, period=per, interval=inter, progress=False)
    if df.empty:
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
    
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    return df

# دالة لاختيار أفضل نموذج متاح تلقائياً في حسابك
def generate_ai_analysis(key, prompt_text):
    client = genai.Client(api_key=key)
    # قائمة النماذج بالترتيب من الأحدث للأقدم
    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-pro",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-latest"
    ]
    
    # محاولة جلب النماذج المتاحة فعلياً من حسابك أولاً
    try:
        available = []
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and "flash" in name and "tts" not in name and "image" not in name:
                available.append(name)
        if available:
            candidate_models = available + candidate_models
    except Exception:
        pass

    last_err = ""
    for model_name in dict.fromkeys(candidate_models):
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt_text
            )
            return res.text, model_name
        except Exception as e:
            last_err = str(e)
            continue
    raise RuntimeError(last_err)

# 5. زر التشغيل وعرض التحليل
if st.button("🚀 تشغيل التحليل الكمي بالذكاء الاصطناعي", type="primary"):
    with st.spinner("جاري سحب بيانات السوق الحية وتحليل المؤشرات..."):
        df = fetch_and_analyze(ticker, period, interval)
        
        if df is None or len(df) < 20:
            st.error("تعذر جلب بيانات كافية لهذا الأصل حالياً، حاول اختيار إطار زمني آخر.")
            st.stop()
            
        last = df.iloc[-1]
        prev = df.iloc[-2]
        current_price = float(last['Close'])
        price_change = ((current_price - float(prev['Close'])) / float(prev['Close'])) * 100
        rsi_val = float(last['RSI'])
        ema20_val = float(last['EMA_20'])
        ema50_val = float(last['EMA_50'])
        macd_val = float(last['MACD'])
        signal_val = float(last['Signal'])
        atr_val = float(last['ATR'])
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("السعر الحالي", f"{current_price:,.2f}", f"{price_change:+.2f}%")
        m2.metric("مؤشر RSI (14)", f"{rsi_val:.1f}", "تشبع شرائي" if rsi_val > 70 else ("تشبع بيعي" if rsi_val < 30 else "متوازن"))
        m3.metric("الاتجاه (EMA 20/50)", "صاعد 🟢" if ema20_val > ema50_val else "هابط 🔴")
        m4.metric("الزخم (MACD)", "إيجابي" if macd_val > signal_val else "سلبي")
        
        prompt = f"""
        أنت محلل مالي كمي محترف (Quantitative Trader). حلل البيانات الفنية التالية للأصل ({selected_asset_name}) على إطار ({selected_tf_name}):
        - السعر الحالي: {current_price:.4f}
        - متوسط EMA 20: {ema20_val:.4f}
        - متوسط EMA 50: {ema50_val:.4f}
        - مؤشر RSI: {rsi_val:.2f}
        - مؤشر MACD: {macd_val:.4f} (خط الإشارة: {signal_val:.4f})
        - مؤشر التقلب ATR: {atr_val:.4f}
        
        قدم تقريراً موجزاً واحترافياً باللغة العربية يتضمن:
        1. **القرار المقترح:** (شراء / بيع / انتظار) مع نسبة الثقة.
        2. **نقاط الدخول والخروج المقترحة:** (سعر الدخول، وقف الخسارة بناءً على ATR، وهدف جني الأرباح).
        3. **السبب الفني المختصر:** في 3 نقاط واضحة ومباشرة.
        """
        
        try:
            analysis_text, used_model = generate_ai_analysis(api_key, prompt)
            st.subheader(f"🧠 توصية الذكاء الاصطناعي ({used_model})")
            st.info(analysis_text)
        except Exception as e:
            st.error(f"خطأ في الاتصال بنموذج Gemini: {e}")
            
        st.subheader("📊 الرسم البياني الفني")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'],
            low=df['Low'], close=df['Close'], name="السعر"
        ))
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], line=dict(color='#00d4ff', width=1.5), name="EMA 20"))
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_50'], line=dict(color='#ff9900', width=1.5), name="EMA 50"))
        fig.update_layout(
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            height=450,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)
