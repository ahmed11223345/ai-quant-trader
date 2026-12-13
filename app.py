import os
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from google import genai

# 1. إعدادات الصفحة للموبايل والديسكتوب
st.set_page_config(
    page_title="AI Quant Terminal Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# تحسين المظهر للموبايل
st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #f8fafc; }
    .decision-box {
        padding: 20px; border-radius: 12px; border: 1px solid #334155;
        background: linear-gradient(145deg, #111827, #1e293b); margin-bottom: 16px;
    }
    .stButton>button {
        width: 100%; border-radius: 10px; font-weight: bold; height: 3em;
        background-color: #2563eb; color: white; border: none;
    }
</style>
""", unsafe_allow_html=True)

# 2. قائمة الأسواق المدعومة (رادار الفرص)
ASSETS = {
    "الذهب (Gold XAU/USD)": "GC=F",
    "الفضة (Silver)": "SI=F",
    "النفط الخام (WTI Oil)": "CL=F",
    "بيتكوين (Bitcoin BTC)": "BTC-USD",
    "إيثيريوم (Ethereum ETH)": "ETH-USD",
    "سولانا (Solana SOL)": "SOL-USD",
    "مؤشر ناسداك (NASDAQ 100)": "NQ=F",
    "مؤشر إس آند بي (S&P 500)": "ES=F",
    "اليورو / دولار (EUR/USD)": "EURUSD=X",
    "الباوند / دولار (GBP/USD)": "GBPUSD=X",
    "الدولار / ين (USD/JPY)": "USDJPY=X",
    "سهم إنفيديا (NVIDIA)": "NVDA",
    "سهم تسلا (Tesla)": "TSLA",
    "سهم أبل (Apple)": "AAPL"
}

# 3. دوال الحساب الكمي (Multi-Timeframe 1H & 15m)
def compute_indicators(df):
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    vol = df["Volume"].squeeze()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    vol_avg = vol.rolling(20).mean()
    vol_ratio = (vol.iloc[-1] / vol_avg.iloc[-1]) if (vol_avg.iloc[-1] and vol_avg.iloc[-1] > 0) else 1.0

    return {
        "price": float(close.iloc[-1]),
        "ema20": float(ema20.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0,
        "atr": float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else float(close.iloc[-1] * 0.005),
        "vol_ratio": float(vol_ratio),
        "series_close": close,
        "series_ema20": ema20,
        "series_ema50": ema50
    }

@st.cache_data(ttl=120)
def fetch_asset_data(ticker):
    df_1h = yf.download(ticker, period="15d", interval="1h", progress=False)
    df_15m = yf.download(ticker, period="5d", interval="15m", progress=False)
    if df_1h.empty or df_15m.empty or len(df_1h) < 50 or len(df_15m) < 50:
        return None
    return {
        "1h": compute_indicators(df_1h),
        "15m": compute_indicators(df_15m),
        "df_15m": df_15m
    }

def quick_score(data):
    h1, m15 = data["1h"], data["15m"]
    score = 50
    direction = "انتظار (محايد)"
    if h1["ema20"] > h1["ema50"] and m15["ema20"] > m15["ema50"] and 45 <= m15["rsi"] <= 68:
        score = 82 if m15["vol_ratio"] >= 1.0 else 72
        direction = "شراء (BUY) 🟢"
    elif h1["ema20"] < h1["ema50"] and m15["ema20"] < m15["ema50"] and 32 <= m15["rsi"] <= 55:
        score = 82 if m15["vol_ratio"] >= 1.0 else 72
        direction = "بيع (SELL) 🔴"
    elif h1["ema20"] > h1["ema50"]:
        score = 60
        direction = "ميل صاعد (مراقبة) 🟡"
    elif h1["ema20"] < h1["ema50"]:
        score = 60
        direction = "ميل هابط (مراقبة) 🟡"
    return score, direction

# 4. الواجهة الرئيسية
st.title("📈 AI Quant Trading Terminal")
st.caption("محطة القرار التنفيذي الذكي | فريم 1H + 15m + إدارة مخاطر ATR")

# إعدادات رأس المال والمفتاح
with st.expander("⚙️ إعدادات المحفظة ومفتاح Gemini API", expanded=True):
    col_k1, col_k2, col_k3 = st.columns([2, 1, 1])
    default_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    api_key = col_k1.text_input("مفتاح Gemini API", value=default_key, type="password", placeholder="AIzaSy...")
    capital = col_k2.number_input("رأس المال ($)", min_value=50.0, value=1000.0, step=100.0)
    risk_pct = col_k3.number_input("المخاطرة %", min_value=0.25, max_value=10.0, value=1.0, step=0.25)

tab1, tab2 = st.tabs(["🎯 القرار التنفيذي الفوري", "📡 رادار الفرص الشامل"])

# === التبويب الأول: القرار التنفيذي ===
with tab1:
    c1, c2 = st.columns([2, 1])
    selected_name = c1.selectbox("اختر الأصل المالي:", list(ASSETS.keys()))
    news_risk = c2.selectbox("حالة الأخبار الحالية:", ["سوق طبيعي ✅", "اقتراب خبر قوي (حذر) ⚠️", "وقت خبر عاصف (تجنب) 🚫"])

    if st.button("🚀 استخرج قرار التداول الآن"):
        ticker = ASSETS[selected_name]
        with st.spinner("جاري سحب البيانات الحية وحساب المؤشرات..."):
            data = fetch_asset_data(ticker)

        if not data:
            st.error("تعذر سحب بيانات كافية لهذا الأصل حالياً. جرب أصلاً آخر.")
        else:
            h1, m15 = data["1h"], data["15m"]
            price = m15["price"]
            atr = m15["atr"]
            risk_usd = capital * (risk_pct / 100.0)
            stop_dist = 1.5 * atr
            units = risk_usd / stop_dist if stop_dist > 0 else 0

            # مستويات مقترحة مبدئية
            is_bull = h1["ema20"] > h1["ema50"]
            sl_est = price - stop_dist if is_bull else price + stop_dist
            tp1_est = price + (2.0 * atr) if is_bull else price - (2.0 * atr)
            tp2_est = price + (3.5 * atr) if is_bull else price - (3.5 * atr)

            if not api_key:
                st.warning("⚠️ أدخل مفتاح Gemini API في الإعدادات بالأعلى لتفعيل التقرير التنفيذي الذكي.")
            else:
                try:
                    client = genai.Client(api_key=api_key)
                    prompt = f"""
أنت مدير مخاطر ومستشار تداول كمي محترف. أعطِ المتداول قراراً تنفيذياً مباشراً باللغة العربية، بدون حشو أو مقدمات، وبأسلوب واضح جداً للموبايل:

الأصل: {selected_name} ({ticker})
السعر الحالي: {price:.4f}
فريم 1 ساعة (الاتجاه العام): EMA20={h1['ema20']:.4f}, EMA50={h1['ema50']:.4f}, RSI={h1['rsi']:.1f}
فريم 15 دقيقة (الدخول): EMA20={m15['ema20']:.4f}, EMA50={m15['ema50']:.4f}, RSI={m15['rsi']:.1f}, ATR={atr:.4f}
نسبة السيولة الحالية للمتوسط: {m15['vol_ratio']:.2f}x
حالة الأخبار: {news_risk}
رأس المال: ${capital:.2f} | المخاطرة القصوى: ${risk_usd:.2f} ({risk_pct}%)
حجم الصفقة المحسوب رياضياً: {units:.4f} وحدة

المطلوب في ردك بنفس الترتيب ده بالظبط:
1. **القرار المباشر:** (شراء الآن 🟢 / بيع الآن 🔴 / انتظار وعدم الدخول 🟡) + نسبة الثقة %.
2. **أرقام التنفيذ الجاهزة:**
   - سعر الدخول:
   - وقف الخسارة (SL):
   - الهدف الأول (TP1):
   - الهدف الثاني (TP2):
   - حجم الصفقة: {units:.4f} وحدة (بمخاطرة ${risk_usd:.2f})
3. **السبب في سطرين فقط:** (توافق الفريمين + السيولة + فلتر الأخبار).
4. **السيناريو البديل (لو السعر عكس):** ماذا يفعل المتداول بالظبط؟
"""
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                    st.markdown('<div class="decision-box">', unsafe_allow_html=True)
                    st.markdown(response.text)
                    st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"خطأ في الاتصال بـ Gemini: {e}")

            # رسم بياني نظيف وسريع
            df_plot = data["df_15m"].tail(60)
            close_s = df_plot["Close"].squeeze()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_plot.index, y=close_s, name="السعر", line=dict(color="#38bdf8", width=2)))
            fig.add_hline(y=sl_est, line_dash="dash", line_color="#ef4444", annotation_text="SL المقترح")
            fig.add_hline(y=tp1_est, line_dash="dash", line_color="#22c55e", annotation_text="TP1 المقترح")
            fig.update_layout(
                template="plotly_dark", height=320, margin=dict(l=10, r=10, t=25, b=10),
                paper_bgcolor="#0b0f19", plot_bgcolor="#111827", showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

# === التبويب الثاني: رادار الفرص الشامل ===
with tab2:
    st.write("يفحص جميع الأسواق (ذهب، عملات، كريبتو، مؤشرات، أسهم) ويرتب لك أقوى الفرص الجاهزة حالياً:")
    if st.button("📡 ابدأ مسح السوق الشامل الآن"):
        results = []
        progress = st.progress(0)
        items = list(ASSETS.items())
        for idx, (name, ticker) in enumerate(items):
            d = fetch_asset_data(ticker)
            if d:
                sc, dir_txt = quick_score(d)
                results.append({
                    "الأصل": name,
                    "السعر": round(d["15m"]["price"], 4),
                    "القرار المبدئي": dir_txt,
                    "قوة الفرصة": f"{sc}%",
                    "RSI (15m)": round(d["15m"]["rsi"], 1),
                    "السيولة": f"{d['15m']['vol_ratio']:.2f}x",
                    "_score": sc
                })
            progress.progress((idx + 1) / len(items))

        if results:
            res_df = pd.DataFrame(results).sort_values(by="_score", ascending=False).drop(columns=["_score"])
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        else:
            st.warning("لم تتوفر بيانات كافية حالياً.")
