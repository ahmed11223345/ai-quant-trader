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
        padding: 16px;
        margin-top: 10px;
        margin-bottom: 16px;
        color: #f8fafc;
        direction: rtl;
        text-align: right;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: bold;
        min-height: 50px;
        font-size: 15px;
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
    """خوارزمية التداول الكمي لـ 5 إلى 15 دقيقة (Monte Carlo + Z-Score Mean Reversion + Volatility Squeeze)"""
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

        # 1. المتوسطات والانحراف المعياري للتشبع (Z-Score)
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        z_score = float((curr_price - sma20.iloc[-1]) / std20.iloc[-1]) if std20.iloc[-1] > 0 else 0.0

        # 2. مؤشر القوة النسبية السريع RSI-7 لاصطياد التصحيحات اللحظية
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(7).mean()
        loss = (-delta.clip(upper=0)).rolling(7).mean()
        rs = gain / np.where(loss == 0, 1e-9, loss)
        rsi7 = float((100 - (100 / (1 + rs))).iloc[-1])

        # 3. قياس انضغاط السيولة قبل الأخبار (Volatility Squeeze)
        bb_width = (4 * std20) / sma20
        squeeze_ratio = float(bb_width.iloc[-1] / bb_width.rolling(20).mean().iloc[-1]) if bb_width.rolling(20).mean().iloc[-1] > 0 else 1.0

        # 4. مؤشر السيولة MFI أو RSI-14
        if 'Volume' in df_5m.columns and df_5m['Volume'].sum() > 0:
            tp = (high + low + close) / 3
            mf = tp * df_5m['Volume']
            pos = np.where(tp > tp.shift(1), mf, 0)
            neg = np.where(tp < tp.shift(1), mf, 0)
            p_sum = pd.Series(pos, index=df_5m.index).rolling(14).sum()
            n_sum = pd.Series(neg, index=df_5m.index).rolling(14).sum()
            mfi = float((100 - (100 / (1 + (p_sum / np.where(n_sum == 0, 1, n_sum))))).iloc[-1])
        else:
            mfi = rsi7

        # 5. محاكاة مونت كارلو (1000 مسار للـ 10-15 دقيقة القادمة) مع معامل العودة للمتوسط
        returns = np.log(close / close.shift(1)).dropna().tail(60)
        vol = float(returns.std()) if len(returns) > 5 else 0.001
        drift = float(returns.mean()) if len(returns) > 5 else 0.0

        # دمج قوة الارتداد التصحيحي في الانجراف اللحظي
        reversion_pull = -0.35 * z_score * vol
        adjusted_drift = (0.4 * drift) + reversion_pull

        np.random.seed(42)
        steps = 3  # 3 شموع × 5 دقائق = 15 دقيقة
        sims = 1000
        shocks = np.random.normal(adjusted_drift, vol, (sims, steps))
        sim_paths = curr_price * np.exp(np.cumsum(shocks, axis=1))
        end_prices = sim_paths[:, -1]

        prob_up = float(np.mean(end_prices > curr_price) * 100)
        prob_down = 100.0 - prob_up

        # تحديد نوع الفرصة ونسبة النجاح والربح المتوقع
        if z_score <= -1.3 or rsi7 <= 28:
            signal = "شراء تصحيحي (ارتداد صاعد 🟢)"
            win_prob = min(78.0, max(58.0, prob_up + abs(z_score) * 4))
            target_price = float(np.percentile(end_prices, 75))
            stop_price = curr_price - (abs(target_price - curr_price) * 0.65)
            expected_move_pct = abs((target_price - curr_price) / curr_price) * 100
        elif z_score >= 1.3 or rsi7 >= 72:
            signal = "بيع تصحيحي (ارتداد هابط 🔴)"
            win_prob = min(78.0, max(58.0, prob_down + abs(z_score) * 4))
            target_price = float(np.percentile(end_prices, 25))
            stop_price = curr_price + (abs(curr_price - target_price) * 0.65)
            expected_move_pct = abs((curr_price - target_price) / curr_price) * 100
        elif squeeze_ratio < 0.72:
            signal = "انضغاط سعري (استعداد لانفجار ⚡)"
            win_prob = 64.0
            if prob_up >= 50:
                target_price = float(np.percentile(end_prices, 80))
                stop_price = float(np.percentile(end_prices, 30))
            else:
                target_price = float(np.percentile(end_prices, 20))
                stop_price = float(np.percentile(end_prices, 70))
            expected_move_pct = abs((target_price - curr_price) / curr_price) * 100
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
            "mfi": mfi if not np.isnan(mfi) else 50.0,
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

st.title("⚡ منصة البث الحي والمستشار الكمي")

# --- زر الرادار الشامل لكل صفقات الـ 10-15 دقيقة القادمة ---
if st.button("📡 رادار الفرص السريعة (امسح كل الأسواق لصفقات الـ 10–15 دقيقة القادمة ونسب أرباحها)"):
    with st.spinner("📡 جاري مسح جميع الأصول وحساب احتمالات التصحيح والربح خلال 15 دقيقة..."):
        opportunities = []
        for name, info in ASSETS.items():
            q = analyze_quant_micro(info["ticker"])
            if q:
                # حساب عائد الصفقة التقديري برافعة مالية قياسية (مثلاً 1:100 للفوركس/الذهب أو 1:20 للكريبتو/الأسهم)
                lev = 20 if ("BTC" in info["ticker"] or "ETH" in info["ticker"] or "NVDA" in info["ticker"]) else 100
                est_roi = q["expected_move_pct"] * lev
                opportunities.append({
                    "الأصل": name,
                    "السعر الحالي": f"{q['price']:,.4f}",
                    "التوصية (10-15 د)": q["signal"],
                    "نسبة النجاح": f"{q['win_prob']:.1f}%",
                    "الهدف": f"{q['target_price']:,.4f}",
                    "الربح المتوقع (برافعة)": f"+{est_roi:.1f}% ({q['expected_points']:.2f} نقطة)",
                    "score": q["win_prob"] if "انتظر" not in q["signal"] else q["win_prob"] - 25
                })
        if opportunities:
            opp_df = pd.DataFrame(opportunities).sort_values(by="score", ascending=False).drop(columns=["score"])
            st.markdown('<div class="radar-card"><h4>📡 أقوى فرص الاسكالبينج الجاهزة خلال الـ 10–15 دقيقة القادمة:</h4></div>', unsafe_allow_html=True)
            st.dataframe(opp_df, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ تعذر سحب بيانات المسح الشامل حالياً، حاول مرة أخرى بعد لحظات.")

st.divider()

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    selected_asset_name = st.selectbox("🎯 اختر الأصل المالي للتحليل التفصيلي:", list(ASSETS.keys()))
    asset_info = ASSETS[selected_asset_name]
with col_b:
    live_stream_mode = st.checkbox("🔴 تحديث السعر تلقائياً", value=False)
with col_c:
    st.link_button("📈 شارت TradingView", asset_info["tv_url"])

with st.expander("🛡️ الحارس الذكي لصفقة مفتوحة حالياً (أو إدخال سعر منصتك)", expanded=False):
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        trade_status = st.selectbox("حالة الصفقة:", ["لا توجد صفقة مفتوحة", "صفقة شراء مفتوحة (BUY 🟢)", "صفقة بيع مفتوحة (SELL 🔴)"])
    with g_col2:
        entry_price_input = st.number_input("سعر دخولك / السعر على منصتك:", min_value=0.0, value=0.0, format="%.4f")

# عرض التوقع الكمي الفوري (5-15 دقيقة) للأصل المختار
q_data = analyze_quant_micro(asset_info["ticker"])
if q_data:
    lev_single = 20 if ("BTC" in asset_info["ticker"] or "ETH" in asset_info["ticker"] or "NVDA" in asset_info["ticker"]) else 100
    est_profit_pct = q_data["expected_move_pct"] * lev_single
    st.markdown(f"""
    <div class="quant-box">
        <h4>🧮 التنبؤ الكمي اللحظي (الـ 10–15 دقيقة القادمة) — {selected_asset_name}</h4>
        <p style="font-size:16px; margin-bottom:6px;">
            <b>الإشارة الكمية:</b> {q_data['signal']} &nbsp;|&nbsp; 
            <b>نسبة النجاح الرياضية:</b> <span style="color:#34d399; font-size:18px;"><b>{q_data['win_prob']:.1f}%</b></span>
        </p>
        <p style="font-size:15px; margin-bottom:6px;">
            <b>الهدف السعري المتوقع:</b> {q_data['target_price']:,.4f} (تحرك <b>{q_data['expected_points']:.3f}</b> نقطة) &nbsp;|&nbsp; 
            <b>الربح التقديري:</b> <span style="color:#fbbf24;"><b>+{est_profit_pct:.1f}%</b></span> (برافعة 1:{lev_single})
        </p>
        <p style="font-size:13px; color:#cbd5e1; margin-bottom:0;">
            احتمال الصعود: {q_data['prob_up']:.1f}% | احتمال الهبوط: {q_data['prob_down']:.1f}% | تشبع Z-Score: {q_data['z_score']:+.2f} | RSI-7: {q_data['rsi7']:.0f}
        </p>
    </div>
    """, unsafe_allow_html=True)

if "saved_report" not in st.session_state:
    st.session_state["saved_report"] = ""
if "saved_asset" not in st.session_state:
    st.session_state["saved_asset"] = ""

# الزر الأحمر للتحليل المدمج مع الأخبار والمفكرة الاقتصادية
if st.button("🚀 تحليل الأخبار والمفكرة الاقتصادية القادمة + خطة الصفقة الكاملة", type="primary"):
    with st.spinner("⏳ جاري فحص المفكرة الاقتصادية والأخبار القادمة ودمجها مع النموذج الكمي..."):
        client = genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})
        now_utc = datetime.now(timezone.utc)
        saudi_time = f"{now_utc.strftime('%Y-%m-%d')} | {(now_utc.hour + 3) % 24:02d}:{now_utc.minute:02d} بتوقيت مكة"
        
        active_price = entry_price_input if entry_price_input > 0 else (q_data['price'] if q_data else 0.0)
        
        if q_data:
            quant_summary = (
                f"السعر المعتمد={active_price:.4f}، إشارة الخوارزمية للـ 15 دقيقة القادمة={q_data['signal']}، "
                f"نسبة النجاح الرياضية={q_data['win_prob']:.1f}%، تشبع Z-Score={q_data['z_score']:+.2f}، "
                f"انضغاط التذبذب={q_data['squeeze_ratio']:.2f} (أقل من 0.75 يعني انفجار سعري وشيك)."
            )
        else:
            quant_summary = f"السعر المدخل={active_price:.4f}. ابحث عن السعر الفوري المباشر من جوجل."

        guardian_note = ""
        if trade_status != "لا توجد صفقة مفتوحة":
            guardian_note = f"⚠️ تنبيه: المستخدم لديه حالياً {trade_status} بسعر دخول {entry_price_input}. ابدأ ردك بقسم `### 🚨 قرار الحارس لصفقتك المفتوحة` وأخبره هل يستمر أم يغلق فوراً."

        prompt = f"""
        أنت مستشار تداول كمي متخصص في الصفقات السريعة (5 إلى 15 دقيقة) وتداول الأخبار.
        الوقت الحالي: {saudi_time}. الأصل: {selected_asset_name}.
        استخدم **بحث جوجل (Google Search)** للبحث عن: `{asset_info['search_query']}` وعن **المفكرة الاقتصادية اليوم والأخبار المنتظر صدورها خلال الساعات القادمة**.
        {guardian_note}
        مخرجات الخوارزمية الكمية: {quant_summary}

        اكتب التقرير بالعربية بالهيكل التالي فقط وبأرقام واضحة:
        ### 1. 🚦 القرار المدمج (الكمي + الأخبار) ونسبة النجاح
        - **التوصية:** (اشتري الآن 🟢 / بيع الآن 🔴 / انتظر الخبر 🟡) | **نسبة النجاح الكلية:** (نسبة دقيقة)
        ### 2. 📅 رادار المفكرة الاقتصادية والأخبار القادمة
        - هل يوجد خبر اقتصادي هام سيصدر خلال الدقائق أو الساعات القادمة؟ وما هي توقعات السوق له وتأثيره المتوقع (صعود أم هبوط)؟
        ### 3. ⏱️ خطة صفقة الـ 10–15 دقيقة وأرقامها الدقيقة
        - **المدة المتوقعة:** (من 5 إلى 15 دقيقة / أو توقيت الدخول قبل أو بعد الخبر)
        - **الدخول:** {active_price:.4f} | **الهدف:** (رقم دقيق) | **وقف الخسارة:** (رقم دقيق)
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

if q_data:
    m_cols = st.columns(3)
    m_cols[0].metric(f"السعر المباشر ({selected_asset_name})", f"{q_data['price']:,.4f}", f"{q_data['chg']:+.2f}%")
    mfi_tag = "تشبع شرائي 🔴" if q_data['rsi7'] > 70 else ("تشبع بيعي 🟢" if q_data['rsi7'] < 30 else "متوازن 🟡")
    m_cols[1].metric("مؤشر التشبع السريع (RSI-7)", f"{q_data['rsi7']:.0f}/100", mfi_tag)
    sq_tag = "انضغاط ما قبل خبر ⚡" if q_data['squeeze_ratio'] < 0.75 else "حركة طبيعية"
    m_cols[2].metric("مقياس الانفجار السعري", f"{q_data['squeeze_ratio']:.2f}x", sq_tag)

    df_plot = q_data["df"].tail(60)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_plot.index, open=df_plot['Open'], high=df_plot['High'], low=df_plot['Low'], close=df_plot['Close'], name="السعر"))
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['EMA_20'], line=dict(color='#38bdf8', width=1.5), name="EMA 20"))
    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=340, margin=dict(l=5, r=5, t=10, b=5))
    st.plotly_chart(fig, use_container_width=True)

if live_stream_mode:
    time.sleep(25)
    st.rerun()
