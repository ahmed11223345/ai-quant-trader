import os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Quant Copilot", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>.stApp{background:#090d16;color:#f3f4f6}.box-blue{background:#1e293b;border:2px solid #3b82f6;border-radius:12px;padding:14px;margin:10px 0;direction:rtl;text-align:right}.box-purple{background:#1e1b4b;border:1.5px solid #8b5cf6;border-radius:12px;padding:14px;margin:10px 0;direction:rtl;text-align:right}.stButton>button{width:100%;border-radius:10px;font-weight:bold;min-height:46px}div[data-testid="stChatMessage"]{direction:rtl;text-align:right;background:#111827;border-radius:10px;padding:10px}</style>""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    st.error("⚠️ مفتاح GEMINI_API_KEY غير موجود.")
    st.stop()

@st.cache_resource
def get_client():
    return genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})

ASSETS = {
    "الذهب الفوري (XAU/USD)": ("XAUUSD=X", "GC=F", "OANDA:XAUUSD", "XAUUSD spot gold live price now"),
    "الذهب الآجل (Gold Futures)": ("GC=F", "XAUUSD=X", "COMEX:GC1!", "Gold futures GC live price now"),
    "النفط الخام (WTI Oil)": ("CL=F", "BZ=F", "TVC:USOIL", "Crude Oil WTI live price now"),
    "اليورو / دولار (EUR/USD)": ("EURUSD=X", "6E=F", "FX:EURUSD", "EURUSD live price forex now"),
    "الباوند / دولار (GBP/USD)": ("GBPUSD=X", "6B=F", "FX:GBPUSD", "GBPUSD live price forex now"),
    "الدولار / ين (USD/JPY)": ("JPY=X", "6J=F", "FX:USDJPY", "USDJPY live price forex now"),
    "بيتكوين (BTC/USD)": ("BTC-USD", "BTC-USD", "BINANCE:BTCUSDT", "Bitcoin BTC live price USD now"),
    "إيثيريوم (ETH/USD)": ("ETH-USD", "ETH-USD", "BINANCE:ETHUSDT", "Ethereum ETH live price USD now"),
    "ناسداك (NASDAQ 100)": ("NQ=F", "QQQ", "CAPITALCOM:US100", "NASDAQ 100 live price now"),
    "إنفيديا (NVIDIA)": ("NVDA", "NVDA", "NASDAQ:NVDA", "NVIDIA NVDA live stock price now")
}

@st.cache_data(ttl=20)
def get_quant(ticker, backup_ticker=None):
    for tk_try in [ticker, backup_ticker]:
        if not tk_try:
            continue
        try:
            t_obj = yf.Ticker(tk_try)
            df = t_obj.history(period="2d", interval="5m")
            if df is None or len(df) < 20:
                df = t_obj.history(period="5d", interval="15m")
            if df is None or len(df) < 15:
                continue

            c = df['Close'].dropna().astype(float)
            p = float(c.iloc[-1])
            # محاولة جلب أحدث سعر لحظي من fast_info إذا كان متاحاً
            try:
                fi_p = float(t_obj.fast_info.get('lastPrice', 0))
                if fi_p > 0 and abs(fi_p - p) / p < 0.03:
                    p = fi_p
            except Exception:
                pass

            if p <= 0:
                continue

            sma, std = c.rolling(20).mean().iloc[-1], c.rolling(20).std().iloc[-1]
            z = float((p - sma) / std) if (pd.notna(std) and std > 0) else 0.0
            d = c.diff()
            lm = (-d.clip(upper=0)).rolling(7).mean()
            rs = d.clip(lower=0).rolling(7).mean() / np.where(lm == 0, 1e-9, lm)
            rsi_val = (100 - (100 / (1 + rs))).iloc[-1]
            rsi = float(rsi_val) if pd.notna(rsi_val) else 50.0

            ret = np.log(c / c.shift(1)).dropna().tail(50)
            vol = float(ret.std()) if len(ret) > 3 and pd.notna(ret.std()) else 0.001
            drift = float(ret.mean()) if len(ret) > 3 and pd.notna(ret.mean()) else 0.0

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

            delta_move = tgt - p
            chart_df = pd.DataFrame({"السعر": c, "EMA20": c.ewm(span=20, adjust=False).mean()}).tail(60)
            return {"chart": chart_df, "p": p, "z": z, "rsi": rsi, "sig": sig, "prob": prob, "delta": delta_move, "pct": abs(delta_move/p)*100, "src": tk_try}
        except Exception:
            continue
    return None

def ask_ai(prompt_txt, use_search=True):
    client = get_client()
    models = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
    tool = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    err = ""
    for m in models:
        try:
            if tool:
                r = client.models.generate_content(model=m, contents=prompt_txt, config=types.GenerateContentConfig(tools=tool))
            else:
                r = client.models.generate_content(model=m, contents=prompt_txt)
            if r and r.text:
                return r.text, ""
        except Exception as e:
            err = str(e)
            try:
                r = client.models.generate_content(model=m, contents=prompt_txt)
                if r and r.text:
                    return r.text, ""
            except Exception as e2:
                err = str(e2)
    return "", err

st.title("⚡ منصة البث الحي ومساعد التداول الذكي")

if st.button("📡 رادار الفرص السريعة (مسح فوري لكل الأسواق — 10 إلى 15 دقيقة)"):
    with st.spinner("⚡ مسح سريع..."):
        def scan_one(item):
            k, v = item
            q = get_quant(v[0], v[1])
            if not q:
                return None
            lev = 20 if ("BTC" in v[0] or "ETH" in v[0] or "NVDA" in v[0]) else 100
            tgt_val = q['p'] + q['delta']
            return {"الأصل": k, "السعر": f"{q['p']:,.4f}", "التوصية": q["sig"], "نسبة النجاح": f"{q['prob']:.1f}%", "الهدف": f"{tgt_val:,.4f}", "الربح المتوقع": f"+{q['pct']*lev:.1f}%", "s": q["prob"] if "عرضي" not in q["sig"] else q["prob"]-25}
        with ThreadPoolExecutor(max_workers=10) as ex:
            rows = [r for r in ex.map(scan_one, ASSETS.items()) if r]
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values("s", ascending=False).drop(columns=["s"]), use_container_width=True, hide_index=True)

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    sel = st.selectbox("🎯 اختر الأصل:", list(ASSETS.keys()))
    tk, b_tk, tv_sym, sq = ASSETS[sel]
with c2:
    auto_ref = st.checkbox("🔴 تحديث تلقائي", value=False)
with c3:
    st.link_button("📈 شارت TradingView", f"https://www.tradingview.com/chart/?symbol={tv_sym}")

# خانة معايرة سعر منصتك مباشرة لضمان تطابق الأرقام 100%
m1, m2 = st.columns(2)
with m1:
    my_p = st.number_input("🎯 سعر منصتك الحالي (للمعايرة الدقيقة - اختياري):", min_value=0.0, value=0.0, format="%.4f", help="اكتب السعر الظاهر على منصتك الآن ليتم حساب الهدف ووقف الخسارة عليه بدقة")
with m2:
    t_stat = st.selectbox("🛡️ حالة صفقتك:", ["لا توجد صفقة", "شراء مفتوحة BUY 🟢", "بيع مفتوحة SELL 🔴"])

qd = get_quant(tk, b_tk)
# السعر المعتمد للمعايرة: إذا أدخلت سعر منصتك يُستخدم كأساس ويُضاف إليه مقدار الحركة الكمية
act_p = my_p if my_p > 0 else (qd["p"] if qd else 0.0)
cal_tgt = (act_p + qd["delta"]) if (qd and act_p > 0) else 0.0
cal_sl = (act_p - (qd["delta"] * 0.65)) if (qd and act_p > 0) else 0.0

if qd:
    lv = 20 if ("BTC" in tk or "ETH" in tk or "NVDA" in tk) else 100
    src_note = " (معاير على سعر منصتك ✅)" if my_p > 0 else f" (مصدر: {qd['src']})"
    st.markdown(f'<div class="box-purple"><h4>🧮 التوقع الكمي (10-15 دقيقة) — {sel}{src_note}</h4><b>السعر المعتمد:</b> {act_p:,.4f} | <b>الإشارة:</b> {qd["sig"]} | <b>نسبة النجاح:</b> {qd["prob"]:.1f}%<br><b>الهدف المتوقع:</b> {cal_tgt:,.4f} | <b>وقف الخسارة:</b> {cal_sl:,.4f} | <b>الربح التقديري:</b> +{qd["pct"]*lv:.1f}%</div>', unsafe_allow_html=True)

if "rep" not in st.session_state:
    st.session_state["rep"] = ""

if st.button("🚀 تحليل الأخبار والمفكرة الاقتصادية القادمة + خطة الصفقة", type="primary"):
    with st.spinner("⚡ جاري جلب الأخبار السريعة..."):
        now_sa = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')} | {(datetime.now(timezone.utc).hour + 3) % 24:02d}:{datetime.now(timezone.utc).minute:02d} مكة"
        ctx = f"السعر المعتمد={act_p:.4f}، الإشارة={qd['sig']}، الهدف الكمي={cal_tgt:.4f}، وقف الخسارة={cal_sl:.4f}، النجاح={qd['prob']:.1f}%" if qd else f"السعر={act_p:.4f}"
        g_txt = f"صفقة المستخدم: {t_stat} بسعر {my_p}. ابدأ بقرار الحارس." if t_stat != "لا توجد صفقة" else ""
        pr = f"أنت مستشار تداول كمي سريع. الوقت: {now_sa}. الأصل: {sel}. ابحث في جوجل عن: {sq} والمفكرة الاقتصادية القادمة. {g_txt} التزم بالسعر المعتمد في البيانات: {ctx}. أجب بنقاط مختصرة جداً بالعربية: 1. القرار ونسبة النجاح 2. أهم خبر قادم وتأثيره 3. الدخول ({act_p:.4f})، الهدف ({cal_tgt:.4f})، وقف الخسارة ({cal_sl:.4f})."
        txt, er = ask_ai(pr, use_search=True)
        if txt:
            st.session_state["rep"] = txt
        else:
            st.error(f"⚠️ خطأ: {er}")

if st.session_state["rep"]:
    st.markdown(f'<div class="box-blue">{st.session_state["rep"]}</div>', unsafe_allow_html=True)

st.divider()
price_badge = f"({act_p:,.4f})" if act_p > 0 else "(بحث حي)"
st.subheader(f"🤖 تحدث مع مستشارك الكمي {price_badge}")

if "msgs" not in st.session_state:
    st.session_state["msgs"] = [{"role": "assistant", "content": "أهلاً يا أحمد! أنا شايف حركة السوق والرادار الكمي قدامي وجاهز للرد السريع. اسألني عن أي صفقة أو خطة تداول."}]

b1, b2, b3 = st.columns(3)
qq = None
if b1.button("💡 أقوى صفقة الآن"):
    qq = f"إيه أقوى صفقة سريعة (10-15 دقيقة) في {sel} دلوقتي؟"
if b2.button("🛡️ قيّم صفقتي"):
    qq = f"قيّم وضعي: {t_stat} بسعر {my_p} على {sel}."
if b3.button("🗑️ مسح الشات"):
    st.session_state["msgs"] = [{"role": "assistant", "content": "تم مسح المحادثة. جاهز لأي سؤال!"}]
    st.rerun()

for m in st.session_state["msgs"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

u_in = st.chat_input("اكتب سؤالك هنا...")
f_msg = qq if qq else u_in

if f_msg:
    st.session_state["msgs"].append({"role": "user", "content": f_msg})
    with st.chat_message("user"):
        st.markdown(f_msg)
    with st.chat_message("assistant"):
        with st.spinner("⚡ ثوانٍ..."):
            if act_p > 0 and qd:
                m_ctx = f"السوق مفتوح وشغال. الأصل: {sel} | السعر المعتمد على منصة المستخدم: {act_p:.4f} | الإشارة: {qd['sig']} | النجاح: {qd['prob']:.1f}% | الهدف المحسوب: {cal_tgt:.4f} | وقف الخسارة المحسوب: {cal_sl:.4f} | الصفقة: {t_stat}"
            else:
                m_ctx = f"السوق مفتوح وشغال. الأصل: {sel}. ابحث في جوجل عن ({sq}) لمعرفة السعر اللحظي الآن."
            hist = "\n".join([f"{x['role']}: {x['content']}" for x in st.session_state["msgs"][-4:]])
            cp = f"أنت مساعد تداول كمي مصري ذكي وسريع. التزم تماماً بالسعر المعتمد في البيانات ({act_p:.4f}) ولا تغيره بسعر العقود الآجلة. أجب باختصار ووضوح بأرقام الدخول والهدف ووقف الخسارة. بيانات الشاشة: {m_ctx}. الحوار:\n{hist}"
            ans, er = ask_ai(cp, use_search=True)
            if not ans:
                ans = f"⚠️ خطأ: {er}"
            st.markdown(ans)
            st.session_state["msgs"].append({"role": "assistant", "content": ans})

if qd:
    st.line_chart(qd["chart"], height=250)

if auto_ref:
    time.sleep(25)
    st.rerun()
