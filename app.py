import os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Quant Copilot", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.stApp { background-color: #090d16; color: #f3f4f6; }
.box-blue { background: #1e293b; border: 2px solid #3b82f6; border-radius: 12px; padding: 15px; margin: 10px 0; direction: rtl; text-align: right; }
.box-purple { background: #1e1b4b; border: 1.5px solid #8b5cf6; border-radius: 12px; padding: 15px; margin: 10px 0; direction: rtl; text-align: right; }
.stButton>button { width: 100%; border-radius: 10px; font-weight: bold; min-height: 46px; }
div[data-testid="stChatMessage"] { direction: rtl; text-align: right; background: #111827; border-radius: 10px; padding: 10px; }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود.")
    st.stop()

@st.cache_resource
def get_client():
    return genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})

ASSETS = {
    "الذهب الفوري (XAU/USD)": ("XAUUSD=X", "OANDA:XAUUSD", "XAUUSD spot gold live price news Fed today"),
    "الذهب الآجل (Gold Futures)": ("GC=F", "COMEX:GC1!", "Gold futures GC live price news today"),
    "النفط الخام (WTI Oil)": ("CL=F", "TVC:USOIL", "Crude Oil WTI live price news OPEC today"),
    "اليورو / دولار (EUR/USD)": ("EURUSD=X", "FX:EURUSD", "EURUSD live price forex news ECB Fed today"),
    "الباوند / دولار (GBP/USD)": ("GBPUSD=X", "FX:GBPUSD", "GBPUSD live price forex news BOE Fed today"),
    "الدولار / ين (USD/JPY)": ("JPY=X", "FX:USDJPY", "USDJPY live price forex news BOJ Fed today"),
    "بيتكوين (BTC/USD)": ("BTC-USD", "BINANCE:BTCUSDT", "Bitcoin BTC live price news crypto today"),
    "إيثيريوم (ETH/USD)": ("ETH-USD", "BINANCE:ETHUSDT", "Ethereum ETH live price news crypto today"),
    "ناسداك (NASDAQ 100)": ("NQ=F", "CAPITALCOM:US100", "NASDAQ 100 live price news Fed tech stocks today"),
    "إنفيديا (NVIDIA)": ("NVDA", "NASDAQ:NVDA", "NVIDIA NVDA live stock price news AI today")
}

@st.cache_data(ttl=25)
def get_quant(ticker):
    try:
        df = yf.Ticker(ticker).history(period="2d", interval="5m")
        if df is None or len(df) < 25:
            df = yf.Ticker(ticker).history(period="5d", interval="15m")
        if df is None or len(df) < 20:
            return None
        c = df['Close'].astype(float)
        p = float(c.iloc[-1])
        chg = ((p - float(c.iloc[-2])) / float(c.iloc[-2])) * 100
        sma, std = c.rolling(20).mean().iloc[-1], c.rolling(20).std().iloc[-1]
        z = float((p - sma) / std) if std > 0 else 0.0
        d = c.diff()
        loss_m = (-d.clip(upper=0)).rolling(7).mean()
        rs = d.clip(lower=0).rolling(7).mean() / np.where(loss_m == 0, 1e-9, loss_m)
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])
        ret = np.log(c / c.shift(1)).dropna().tail(50)
        vol, drift = float(ret.std()), float(ret.mean())
        np.random.seed(42)
        paths = p * np.exp(np.cumsum(np.random.normal(0.4 * drift - 0.35 * z * vol, vol, (500, 3)), axis=1))
        end_p = paths[:, -1]
        up = float(np.mean(end_p > p) * 100)
        if z <= -1.2 or rsi <= 30:
            sig, prob, tgt = "شراء تصحيحي 🟢", min(78.0, max(58.0, up + abs(z)*4)), float(np.percentile(end_p, 75))
        elif z >= 1.2 or rsi >= 70:
            sig, prob, tgt = "بيع تصحيحي 🔴", min(78.0, max(58.0, (100-up) + abs(z)*4)), float(np.percentile(end_p, 25))
        elif up >= 55:
            sig, prob, tgt = "ميل صاعد 🟢", up, float(np.percentile(end_p, 70))
        elif (100-up) >= 55:
            sig, prob, tgt = "ميل هابط 🔴", 100-up, float(np.percentile(end_p, 30))
        else:
            sig, prob, tgt = "تذبذب عرضي 🟡", max(up, 100-up), float(np.percentile(end_p, 65))
        df['EMA20'] = c.ewm(span=20, adjust=False).mean()
        return {"df": df, "p": p, "chg": chg, "z": z, "rsi": rsi, "up": up, "sig": sig, "prob": prob, "tgt": tgt, "pts": abs(tgt-p), "pct": abs((tgt-p)/p)*100}
    except Exception:
        return None

def ask_ai(prompt_txt, use_search=False):
    client = get_client()
    # ترتيب الموديلات من الأسرع للأقوى لتقليل وقت الانتظار لأقصى حد
    models = ["gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.5-flash"]
    tool = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    err = ""
    for m in models:
        try:
            cfg = types.GenerateContentConfig(tools=tool, temperature=0.3) if tool else types.GenerateContentConfig(temperature=0.4)
            r = client.models.generate_content(model=m, contents=prompt_txt, config=cfg)
            if r and r.text:
                return r.text, ""
        except Exception as e:
            err = str(e)
            continue
    return "", err

st.title("⚡ منصة البث الحي ومساعد التداول الذكي")

if st.button("📡 رادار الفرص السريعة (مسح فوري لكل الأسواق — 10 إلى 15 دقيقة)"):
    with st.spinner("⚡ مسح متوازي سريع..."):
        def scan_one(item):
            k, v = item
            q = get_quant(v[0])
            if not q: return None
            lev = 20 if ("BTC" in v[0] or "ETH" in v[0] or "NVDA" in v[0]) else 100
            return {"الأصل": k, "السعر": f"{q['p']:,.4f}", "التوصية": q["sig"], "نسبة النجاح": f"{q['prob']:.1f}%", "الهدف": f"{q['tgt']:,.4f}", "الربح المتوقع": f"+{q['pct']*lev:.1f}%", "s": q["prob"] if "عرضي" not in q["sig"] else q["prob"]-25}
        with ThreadPoolExecutor(max_workers=10) as ex:
            rows = [r for r in ex.map(scan_one, ASSETS.items()) if r]
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values("s", ascending=False).drop(columns=["s"]), use_container_width=True, hide_index=True)

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    sel = st.selectbox("🎯 اختر الأصل:", list(ASSETS.keys()))
    tk, tv_sym, sq = ASSETS[sel]
with c2:
    auto_ref = st.checkbox("🔴 تحديث تلقائي", value=False)
with c3:
    st.link_button("📈 شارت TradingView", f"https://www.tradingview.com/chart/?symbol={tv_sym}")

with st.expander("🛡️ الحارس الذكي / إدخال سعر منصتك", expanded=False):
    g1, g2 = st.columns(2)
    t_stat = g1.selectbox("الحالة:", ["لا توجد صفقة", "شراء مفتوحة BUY 🟢", "بيع مفتوحة SELL 🔴"])
    my_p = g2.number_input("سعرك:", min_value=0.0, value=0.0, format="%.4f")

qd = get_quant(tk)
act_p = my_p if my_p > 0 else (qd["p"] if qd else 0.0)

if qd:
    lv = 20 if ("BTC" in tk or "ETH" in tk or "NVDA" in tk) else 100
    st.markdown(f'<div class="box-purple"><h4>🧮 التوقع الكمي (10-15 دقيقة) — {sel}</h4><b>الإشارة:</b> {qd["sig"]} | <b>نسبة النجاح:</b> {qd["prob"]:.1f}%<br><b>الهدف:</b> {qd["tgt"]:,.4f} | <b>الربح التقديري:</b> +{qd["pct"]*lv:.1f}% | <b>Z-Score:</b> {qd["z"]:+.2f} | <b>RSI-7:</b> {qd["rsi"]:.0f}</div>', unsafe_allow_html=True)

if "rep" not in st.session_state: st.session_state["rep"] = ""

if st.button("🚀 تحليل الأخبار والمفكرة الاقتصادية القادمة + خطة الصفقة", type="primary"):
    with st.spinner("⚡ جاري جلب الأخبار السريعة..."):
        now_sa = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')} | {(datetime.now(timezone.utc).hour + 3) % 24:02d}:{datetime.now(timezone.utc).minute:02d} مكة"
        ctx = f"السعر={act_p:.4f}، الإشارة={qd['sig']}، النجاح={qd['prob']:.1f}%" if qd else f"السعر={act_p:.4f}"
        g_txt = f"صفقة المستخدم: {t_stat} بسعر {my_p}. ابدأ بقرار الحارس." if t_stat != "لا توجد صفقة" else ""
        pr = f"أنت مستشار تداول كمي سريع. الوقت: {now_sa}. الأصل: {sel}. ابحث باختصار عن: {sq} والمفكرة الاقتصادية القادمة. {g_txt} البيانات: {ctx}. أجب بنقاط مختصرة جداً ومباشرة بالعربية: 1. القرار ونسبة النجاح 2. أهم خبر قادم وتأثيره 3. الدخول ({act_p:.4f})، الهدف، وقف الخسارة."
        txt, er = ask_ai(pr, use_search=True)
        if txt: st.session_state["rep"] = txt
        else: st.error(f"⚠️ خطأ: {er}")

if st.session_state["rep"]:
    st.markdown(f'<div class="box-blue">{st.session_state["rep"]}</div>', unsafe_allow_html=True)

st.divider()
st.subheader("🤖 تحدث مع مستشارك الكمي (استجابة سريعة)")

if "msgs" not in st.session_state:
    st.session_state["msgs"] = [{"role": "assistant", "content": "أهلاً يا أحمد! أنا شايف حركة السوق والرادار الكمي قدامي وجاهز للرد السريع. اسألني عن أي صفقة أو خطة تداول."}]

b1, b2, b3 = st.columns(3)
qq = None
if b1.button("💡 أقوى صفقة الآن"): qq = f"إيه أقوى صفقة سريعة (10-15 دقيقة) في {sel} دلوقتي؟"
if b2.button("🛡️ قيّم صفقتي"): qq = f"قيّم وضعي: {t_stat} بسعر {my_p} على {sel}."
if b3.button("🗑️ مسح الشات"):
    st.session_state["msgs"] = [{"role": "assistant", "content": "تم مسح المحادثة. جاهز لأي سؤال!"}]
    st.rerun()

for m in st.session_state["msgs"]:
    with st.chat_message(m["role"]): st.markdown(m["content"])

u_in = st.chat_input("اكتب سؤالك هنا...")
f_msg = qq if qq else u_in

if f_msg:
    st.session_state["msgs"].append({"role": "user", "content": f_msg})
    with st.chat_message("user"): st.markdown(f_msg)
    with st.chat_message("assistant"):
        with st.spinner("⚡ ثوانٍ..."):
            m_ctx = f"الأصل: {sel} | السعر: {act_p:.4f} | الإشارة: {qd['sig']} | النجاح: {qd['prob']:.1f}% | الصفقة: {t_stat} ({my_p})" if qd else f"الأصل: {sel} | السعر: {act_p:.4f}"
            hist = "\n".join([f"{x['role']}: {x['content']}" for x in st.session_state["msgs"][-4:]])
            # تفعيل بحث جوجل في الشات فقط إذا سأل المستخدم عن أخبار أو مفكرة لتسريع باقي الأسئلة 5 أضعاف
            need_web = any(w in f_msg for w in ["خبر", "أخبار", "مفكرة", "اقتصاد", "فيدرالي", "تضخم", "فائدة"])
            cp = f"أنت مساعد تداول كمي مصري ذكي وسريع. أجب باختصار ووضوح. بيانات الشاشة: {m_ctx}. الحوار:\n{hist}"
            ans, er = ask_ai(cp, use_search=need_web)
            if not ans: ans = f"⚠️ خطأ: {er}"
            st.markdown(ans)
            st.session_state["msgs"].append({"role": "assistant", "content": ans})

if qd:
    dp = qd["df"].tail(60)
    fig = go.Figure(data=[go.Candlestick(x=dp.index, open=dp['Open'], high=dp['High'], low=dp['Low'], close=dp['Close'], name="السعر"), go.Scatter(x=dp.index, y=dp['EMA20'], line=dict(color='#38bdf8', width=1.5), name="EMA20")])
    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=280, margin=dict(l=5, r=5, t=10, b=5))
    st.plotly_chart(fig, use_container_width=True)

if auto_ref:
    time.sleep(25)
    st.rerun()
