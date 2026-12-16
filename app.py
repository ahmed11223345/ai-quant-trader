import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import json
from datetime import datetime, timezone
from google import genai
from google.genai import types

# ==============================================================================
# 1. إعدادات الصفحة والتصميم الصامت (Zero-Click Cockpit)
# ==============================================================================
st.set_page_config(
    page_title="10D Autonomous Sniper Core V3.0",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    .metric-card {
        background: #131b2e; border: 1px solid #1e293b;
        border-radius: 12px; padding: 16px; text-align: center;
    }
    .status-ok { color: #10b981; font-weight: bold; }
    .status-warn { color: #f59e0b; font-weight: bold; }
    .status-err { color: #ef4444; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

if "kill_switch" not in st.session_state:
    st.session_state.kill_switch = False
if "auto_trade" not in st.session_state:
    st.session_state.auto_trade = True
if "risk_mode" not in st.session_state:
    st.session_state.risk_mode = "balanced"
if "loss_streak" not in st.session_state:
    st.session_state.loss_streak = 0
if "cooldown_until" not in st.session_state:
    st.session_state.cooldown_until = 0
if "trade_logs" not in st.session_state:
    st.session_state.trade_logs = []

# ==============================================================================
# 2. جسر الاتصال المباشر بحساب Capital.com التجريبي (Demo Bridge)
# ==============================================================================
CAPITAL_DEMO_URL = "https://demo-api-capital.backend-capital.com/api/v1"

class CapitalDemoClient:
    def __init__(self):
        self.api_key = st.secrets.get("CAPITAL_API_KEY", "").strip()
        self.identifier = st.secrets.get("CAPITAL_IDENTIFIER", "").strip()
        self.password = st.secrets.get("CAPITAL_PASSWORD", "").strip()
        self.cst = None
        self.security_token = None
        self.connected = False
        self.error_msg = ""

    def authenticate(self):
        if not (self.api_key and self.identifier and self.password):
            self.error_msg = "بيانات Capital.com غير مكتملة في Secrets"
            return False
        headers = {
            "X-CAP-API-KEY": self.api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "identifier": self.identifier,
            "password": self.password,
            "encryptedPassword": False
        }
        try:
            res = requests.post(f"{CAPITAL_DEMO_URL}/session", headers=headers, json=payload, timeout=10)
            if res.status_code == 200:
                self.cst = res.headers.get("CST")
                self.security_token = res.headers.get("X-SECURITY-TOKEN")
                self.connected = True
                return True
            else:
                self.error_msg = f"فشل تسجيل الدخول ({res.status_code}): تأكد من صحة المفتاح أو كلمة المرور المخصصة."
                return False
        except Exception as e:
            self.error_msg = f"خطأ اتصال بالشبكة: {str(e)}"
            return False

    def _headers(self):
        return {
            "X-CAP-API-KEY": self.api_key,
            "CST": self.cst,
            "X-SECURITY-TOKEN": self.security_token,
            "Content-Type": "application/json"
        }

    def get_account_info(self):
        if not self.connected:
            return None
        try:
            res = requests.get(f"{CAPITAL_DEMO_URL}/accounts", headers=self._headers(), timeout=10)
            if res.status_code == 200:
                accounts = res.json().get("accounts", [])
                if accounts:
                    return accounts[0].get("balance", {})
        except Exception:
            pass
        return None

    def get_open_positions(self):
        if not self.connected:
            return []
        try:
            res = requests.get(f"{CAPITAL_DEMO_URL}/positions", headers=self._headers(), timeout=10)
            if res.status_code == 200:
                return res.json().get("positions", [])
        except Exception:
            pass
        return []

    def get_prices(self, epic, resolution="MINUTE_5", max_bars=120):
        if not self.connected:
            return pd.DataFrame()
        try:
            url = f"{CAPITAL_DEMO_URL}/prices/{epic}?resolution={resolution}&max={max_bars}"
            res = requests.get(url, headers=self._headers(), timeout=10)
            if res.status_code == 200:
                prices = res.json().get("prices", [])
                rows = []
                for p in prices:
                    rows.append({
                        "time": p["snapshotTime"],
                        "open": (p["openPrice"]["bid"] + p["openPrice"]["ask"]) / 2,
                        "high": (p["highPrice"]["bid"] + p["highPrice"]["ask"]) / 2,
                        "low": (p["lowPrice"]["bid"] + p["lowPrice"]["ask"]) / 2,
                        "close": (p["closePrice"]["bid"] + p["closePrice"]["ask"]) / 2,
                        "spread": p["closePrice"]["ask"] - p["closePrice"]["bid"],
                        "volume": p.get("lastTradedVolume", 100)
                    })
                return pd.DataFrame(rows)
        except Exception:
            pass
        return pd.DataFrame()

    def execute_order(self, epic, direction, size, stop_distance, profit_distance):
        if not self.connected:
            return False, "غير متصل بالحساب"
        payload = {
            "epic": epic,
            "direction": direction,
            "size": round(size, 2),
            "guaranteedStop": False,
            "stopDistance": round(stop_distance, 2),
            "profitDistance": round(profit_distance, 2)
        }
        try:
            res = requests.post(f"{CAPITAL_DEMO_URL}/positions", headers=self._headers(), json=payload, timeout=10)
            if res.status_code == 200:
                return True, res.json().get("dealReference", "EXECUTED")
            else:
                return False, f"رفض الأمر ({res.status_code}): {res.text}"
        except Exception as e:
            return False, str(e)

# ==============================================================================
# 3. محرك التحليل الكمي ذو الأبعاد العشرة (10D Sniper Engine + Kalman Filter)
# ==============================================================================
def kalman_denoise(series, process_var=1e-4, meas_var=1e-2):
    n = len(series)
    xhat = np.zeros(n)
    P = np.zeros(n)
    xhat[0] = series.iloc[0]
    P[0] = 1.0
    for k in range(1, n):
        xhatminus = xhat[k - 1]
        Pminus = P[k - 1] + process_var
        K = Pminus / (Pminus + meas_var)
        xhat[k] = xhatminus + K * (series.iloc[k] - xhatminus)
        P[k] = (1 - K) * Pminus
    return pd.Series(xhat, index=series.index)

def is_rollover_guard_active():
    now_utc = datetime.now(timezone.utc)
    if (now_utc.hour == 21 and now_utc.minute >= 45) or (now_utc.hour == 22 and now_utc.minute <= 30):
        return True
    return False

def evaluate_10d_signal(df):
    if df.empty or len(df) < 60:
        return {"confidence": 0, "direction": "NEUTRAL", "atr": 0, "reason": "بيانات غير كافية"}

    df = df.copy()
    df["clean_close"] = kalman_denoise(df["close"])

    ema9 = df["clean_close"].ewm(span=9).mean()
    ema21 = df["clean_close"].ewm(span=21).mean()
    ema50 = df["clean_close"].ewm(span=50).mean()

    delta = df["clean_close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))

    tr = np.maximum(df["high"] - df["low"],
                    np.maximum(abs(df["high"] - df["close"].shift(1)),
                               abs(df["low"] - df["close"].shift(1))))
    atr = tr.rolling(14).mean().iloc[-1]

    rvol = df["volume"].iloc[-1] / (df["volume"].rolling(20).mean().iloc[-1] + 1e-9)
    vwap = (df["close"] * df["volume"]).cumsum() / (df["volume"].cumsum() + 1e-9)

    current_spread = df["spread"].iloc[-1]
    spread_ratio = current_spread / (atr + 1e-9)

    score_buy = 50.0
    score_sell = 50.0

    if ema9.iloc[-1] > ema21.iloc[-1] > ema50.iloc[-1]:
        score_buy += 18
    elif ema9.iloc[-1] < ema21.iloc[-1] < ema50.iloc[-1]:
        score_sell += 18

    curr_rsi = rsi.iloc[-1]
    if 52 <= curr_rsi <= 68:
        score_buy += 10
    elif 32 <= curr_rsi <= 48:
        score_sell += 10
    elif curr_rsi > 75:
        score_buy -= 15
    elif curr_rsi < 25:
        score_sell -= 15

    if df["close"].iloc[-1] > vwap.iloc[-1]:
        score_buy += 7
    else:
        score_sell += 7

    if rvol > 1.15:
        score_buy += 6
        score_sell += 6

    if spread_ratio > 0.25:
        score_buy -= 20
        score_sell -= 20

    if score_buy >= score_sell:
        conf = min(round(score_buy, 1), 98.0)
        direction = "BUY"
    else:
        conf = min(round(score_sell, 1), 98.0)
        direction = "SELL"

    return {
        "confidence": conf,
        "direction": direction,
        "atr": atr,
        "price": df["close"].iloc[-1],
        "rsi": round(curr_rsi, 1),
        "rvol": round(rvol, 2)
    }

# ==============================================================================
# 4. الاتصال وتحديث البيانات الحية
# ==============================================================================
client = CapitalDemoClient()
is_connected = client.authenticate()

top_c1, top_c2, top_c3 = st.columns([2, 1, 1])
with top_c1:
    st.markdown("### 🎯 10D Autonomous Sniper Core V3.0")
    if is_connected:
        st.markdown("<span class='status-ok'>● متصل بحساب Capital.com التجريبي (Live Demo Bridge)</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"<span class='status-err'>● غير متصل: {client.error_msg}</span>", unsafe_allow_html=True)

with top_c2:
    mode_choice = st.selectbox(
        "وضع المخاطرة",
        ["متوازن (1.5% مخاطرة)", "هجومي مركب (3% مخاطرة)"],
        index=0 if st.session_state.risk_mode == "balanced" else 1,
        label_visibility="collapsed"
    )
    st.session_state.risk_mode = "balanced" if "متوازن" in mode_choice else "aggressive"

with top_c3:
    if not st.session_state.kill_switch:
        if st.button("🛑 KILL SWITCH (طوارئ)", type="primary", use_container_width=True):
            st.session_state.kill_switch = True
            st.session_state.auto_trade = False
            st.rerun()
    else:
        if st.button("🟢 إعادة تشغيل المحرك", use_container_width=True):
            st.session_state.kill_switch = False
            st.session_state.auto_trade = True
            st.rerun()

st.divider()

tab_live, tab_lab = st.tabs(["📡 غرفة المراقبة الصامتة (Live Cockpit)", "🧪 مختبر الاختبار التاريخي (Walk-Forward Lab)"])

with tab_live:
    if st.session_state.kill_switch:
        st.error("🚨 تم تفعيل مفتاح الطوارئ (KILL SWITCH) — تم إيقاف جميع عمليات المسح وفتح الصفقات الآلية.")

    balance_info = client.get_account_info() if is_connected else None
    open_positions = client.get_open_positions() if is_connected else []

    bal = balance_info.get("balance", 1000.0) if balance_info else 1000.0
    avail = balance_info.get("available", 1000.0) if balance_info else 1000.0
    pnl = balance_info.get("profitLoss", 0.0) if balance_info else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("💰 رصيد المحفظة (Demo)", f"${bal:,.2f}")
    m2.metric("💵 الرصيد المتاح", f"${avail:,.2f}")
    m3.metric("📈 الربح / الخسارة المفتوحة", f"${pnl:,.2f}", delta=f"{pnl:+.2f}$")
    m4.metric("📂 الصفقات المفتوحة حالياً", f"{len(open_positions)} صفقات")

    WATCHLIST = {
        "GOLD": "الذهب (XAU/USD)",
        "OIL_CRUDE": "النفط الخام (WTI)",
        "EURUSD": "اليورو / دولار",
        "BTCUSD": "البيتكوين (BTC)",
        "US100": "مؤشر ناسداك 100"
    }

    scan_results = []
    open_epics = [p.get("market", {}).get("epic") for p in open_positions]
    rollover_blocked = is_rollover_guard_active()
    cooldown_active = time.time() < st.session_state.cooldown_until

    if is_connected:
        for epic, label in WATCHLIST.items():
            df_prices = client.get_prices(epic, resolution="MINUTE_5", max_bars=100)
            sig = evaluate_10d_signal(df_prices)
            status_text = "مراقبة"

            if (not st.session_state.kill_switch and st.session_state.auto_trade
                    and not rollover_blocked and not cooldown_active
                    and sig["confidence"] >= 85.0 and epic not in open_epics
                    and len(open_positions) < 3):

                risk_pct = 0.015 if st.session_state.risk_mode == "balanced" else 0.03
                risk_usd = bal * risk_pct
                stop_dist = max(sig["atr"] * 1.5, sig["price"] * 0.002)
                profit_dist = stop_dist * 2.2
                pos_size = max(round(risk_usd / (stop_dist + 1e-9), 2), 0.1)

                ok, msg = client.execute_order(epic, sig["direction"], pos_size, stop_dist, profit_dist)
                if ok:
                    status_text = f"✅ تم التنفيذ ({sig['direction']})"
                    st.session_state.trade_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] فتح {sig['direction']} على {label} بثقة {sig['confidence']}%")
                else:
                    status_text = f"⚠️ تعذر التنفيذ: {msg}"
            elif sig["confidence"] >= 85.0 and epic in open_epics:
                status_text = "🟢 صفقة نشطة بالفعل"
            elif rollover_blocked:
                status_text = "🛡️ محظور (حارس السبريد الليلي)"

            scan_results.append({
                "الأصل": label,
                "السعر الحالي": round(sig["price"], 4) if sig.get("price") else "-",
                "الإشارة": sig["direction"],
                "درجة الثقة (10D)": f"{sig['confidence']}%",
                "السيولة RVOL": sig.get("rvol", "-"),
                "حالة القناص": status_text
            })

    st.markdown("#### 📡 رادار الفرص الآلي (يمسح الأسواق تلقائياً كل 20 ثانية)")
    if scan_results:
        st.dataframe(pd.DataFrame(scan_results), use_container_width=True, hide_index=True)
    else:
        st.info("في انتظار اكتمال الاتصال بـ Capital.com لعرض بيانات الرادار الحية...")

    if open_positions:
        st.markdown("#### 📂 الصفقات المفتوحة في حسابك الآن")
        pos_rows = []
        for p in open_positions:
            pos_data = p.get("position", {})
            mkt_data = p.get("market", {})
            pos_rows.append({
                "الأصل": mkt_data.get("instrumentName", mkt_data.get("epic")),
                "النوع": pos_data.get("direction"),
                "الحجم": pos_data.get("size"),
                "سعر الدخول": pos_data.get("level"),
                "السعر الحالي": mkt_data.get("bid"),
                "الربح/الخسارة ($)": pos_data.get("upl")
            })
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### 🎙️ تحدث مع القناص الذكي (اسأله بصوتك عن المحفظة أو السوق)")
    audio_val = st.audio_input("اضغط على المايكروفون وتكلم بالعربي أو المصري:")

    if audio_val is not None:
        gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        if gemini_key:
            with st.spinner("جاري الاستماع وتحليل وضع المحفظة..."):
                ai_client = genai.Client(api_key=gemini_key)
                audio_bytes = audio_val.read()
                context_summary = (
                    f"أنت المساعد الذكي لنظام التداول 10D Autonomous Sniper. "
                    f"الرصيد الحالي في حساب Capital.com التجريبي: {bal}$، "
                    f"الربح/الخسارة المفتوحة: {pnl}$، "
                    f"عدد الصفقات المفتوحة: {len(open_positions)}، "
                    f"نتائج مسح الرادار الآن: {json.dumps(scan_results, ensure_ascii=False)}. "
                    f"أجب على سؤال المستخدم الصوتي باللهجة المصرية الواضحة وبشكل عملي ومختصر."
                )
                # التبديل التلقائي بين الموديلات لتجنب أي زحمة على السيرفر
                models_chain = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-pro"]
                reply_text = None
                last_err = None
                for m_name in models_chain:
                    try:
                        response = ai_client.models.generate_content(
                            model=m_name,
                            contents=[
                                context_summary,
                                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
                            ]
                        )
                        reply_text = response.text
                        break
                    except Exception as e:
                        last_err = e
                        time.sleep(0.5)
                        continue

                if reply_text:
                    st.success(f"🤖 **رد القناص:** {reply_text}")
                else:
                    st.warning("السيرفرات مزدحمة لحظياً، جرب تضغط على المايكروفون تاني بعد ثواني.")
        else:
            st.warning("مفتاح GEMINI_API_KEY غير موجود في Secrets.")

# ==============================================================================
# 5. مختبر الاختبار التاريخي السريع (Walk-Forward Backtester)
# ==============================================================================
with tab_lab:
    st.markdown("#### 🧪 مختبر محاكاة الـ 1000$ على البيانات التاريخية")
    c_asset, c_risk, c_run = st.columns([2, 2, 1])
    with c_asset:
        test_epic = st.selectbox("اختر الأصل للاختبار", ["GOLD", "OIL_CRUDE", "EURUSD", "BTCUSD", "US100"])
    with c_risk:
        test_risk = st.selectbox("نسبة المخاطرة في الاختبار", ["1.5% (متوازن)", "3.0% (تضاعف هجومي)"])
    with c_run:
        st.write("")
        run_bt = st.button("▶️ ابدأ المحاكاة", use_container_width=True)

    if run_bt:
        if not is_connected:
            st.error("يجب الاتصال بحساب Capital.com أولاً لسحب البيانات التاريخية.")
        else:
            with st.spinner("جاري تشغيل آلة الزمن الكمية على آخر 500 شمعة..."):
                hist_df = client.get_prices(test_epic, resolution="MINUTE_15", max_bars=500)
                if len(hist_df) > 100:
                    sim_bal = 1000.0
                    equity_curve = [sim_bal]
                    wins, losses = 0, 0
                    r_pct = 0.015 if "1.5%" in test_risk else 0.03

                    for i in range(60, len(hist_df) - 10, 5):
                        window = hist_df.iloc[:i]
                        s = evaluate_10d_signal(window)
                        if s["confidence"] >= 85.0:
                            entry = hist_df["close"].iloc[i]
                            future_high = hist_df["high"].iloc[i+1:i+10].max()
                            future_low = hist_df["low"].iloc[i+1:i+10].min()
                            sl = s["atr"] * 1.5
                            tp = sl * 2.2
                            risk_amt = sim_bal * r_pct

                            if s["direction"] == "BUY":
                                if future_low <= entry - sl:
                                    sim_bal -= risk_amt
                                    losses += 1
                                elif future_high >= entry + tp:
                                    sim_bal += risk_amt * 2.2
                                    wins += 1
                            else:
                                if future_high >= entry + sl:
                                    sim_bal -= risk_amt
                                    losses += 1
                                elif future_low <= entry - tp:
                                    sim_bal += risk_amt * 2.2
                                    wins += 1
                            equity_curve.append(sim_bal)

                    total_trades = wins + losses
                    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
                    b1, b2, b3 = st.columns(3)
                    b1.metric("الرصيد النهائي (من 1000$)", f"${sim_bal:,.2f}", delta=f"{sim_bal - 1000:+.2f}$")
                    b2.metric("عدد الصفقات المنفذة", f"{total_trades} صفقة")
                    b3.metric("نسبة النجاح الفعلية", f"{win_rate:.1f}%")
                    st.line_chart(equity_curve)
                else:
                    st.warning("البيانات التاريخية غير كافية حالياً لهذا الأصل.")

# ==============================================================================
# 6. التحديث التلقائي الصامت كل 20 ثانية
# ==============================================================================
if is_connected and not st.session_state.kill_switch:
    time.sleep(20)
    st.rerun()
