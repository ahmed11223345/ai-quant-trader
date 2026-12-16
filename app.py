import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
import json
import base64
import io
from datetime import datetime, timezone
import google.generativeai as genai
from gtts import gTTS

# ==========================================
# 1. إعدادات الصفحة والواجهة
# ==========================================
st.set_page_config(page_title="10D Sniper Core V4.2 | Voice & Adaptive Guard", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; color: #ffffff; }
    .stMetric { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    .sniper-card { background-color: #161b22; padding: 20px; border-radius: 12px; border-left: 5px solid #00ff88; margin-bottom: 15px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. تحميل المفاتيح السرية (Secrets)
# ==========================================
CAPITAL_API_KEY = st.secrets.get("CAPITAL_API_KEY", "")
CAPITAL_IDENTIFIER = st.secrets.get("CAPITAL_IDENTIFIER", "")
CAPITAL_PASSWORD = st.secrets.get("CAPITAL_PASSWORD", "")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
GITHUB_TOKEN = st.secrets.get("GITHUB_TOKEN", "")
GITHUB_REPO = st.secrets.get("GITHUB_REPO", "ahmed11223345/ai-quant-trader")

BASE_URL = "https://demo-api-capital.backend-capital.com/api/v1"
MEMORY_FILE_PATH = "sniper_memory.json"

DEFAULT_WEIGHTS = {
    "kalman_trend": 25.0,
    "ema_alignment": 20.0,
    "rsi_momentum": 15.0,
    "rvol_liquidity": 20.0,
    "atr_volatility": 20.0
}

# ==========================================
# 3. محرك الذاكرة الدائمة (GitHub Persistent Memory)
# ==========================================
def load_github_memory():
    default_data = {
        "weights": DEFAULT_WEIGHTS.copy(),
        "open_signals": {},
        "closed_trades": [],
        "last_updated": datetime.now(timezone.utc).isoformat()
    }
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return default_data, None

    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{MEMORY_FILE_PATH}"
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json"
    }
    try:
        res = requests.get(url, headers=headers, timeout=10)
        if res.status_code == 200:
            payload = res.json()
            content = base64.b64decode(payload["content"]).decode("utf-8")
            data = json.loads(content)
            for k, v in DEFAULT_WEIGHTS.items():
                data.setdefault("weights", {})[k] = data["weights"].get(k, v)
            data.setdefault("open_signals", {})
            data.setdefault("closed_trades", [])
            return data, payload["sha"]
        elif res.status_code == 404:
            save_github_memory(default_data, None)
            return load_github_memory()
    except Exception as e:
        st.sidebar.warning(f"تنبيه قراءة الذاكرة: {e}")
    return default_data, None


def save_github_memory(memory_data, sha=None):
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return False
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{MEMORY_FILE_PATH}"
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json"
    }
    memory_data["last_updated"] = datetime.now(timezone.utc).isoformat()
    encoded_content = base64.b64encode(
        json.dumps(memory_data, indent=2, ensure_ascii=False).encode("utf-8")
    ).decode("utf-8")

    body = {
        "message": f"🧠 Sniper V4.2 Update ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')})",
        "content": encoded_content
    }
    if sha:
        body["sha"] = sha

    try:
        res = requests.put(url, headers=headers, json=body, timeout=10)
        if res.status_code in [200, 201]:
            st.session_state.memory_sha = res.json()["content"]["sha"]
            return True
    except Exception as e:
        st.sidebar.error(f"خطأ حفظ الذاكرة: {e}")
    return False


# ==========================================
# 4. محرك التعلم الذاتي وتحديث الأوزان (Adaptive Engine)
# ==========================================
def update_weights_from_trade(memory_data, active_factors, pnl):
    weights = memory_data["weights"]
    is_win = pnl > 0
    lr = 0.05 if is_win else -0.07

    for factor, score_ratio in active_factors.items():
        if factor in weights and score_ratio > 0.5:
            new_w = weights[factor] * (1 + lr * score_ratio)
            weights[factor] = round(max(5.0, min(40.0, new_w)), 2)

    total = sum(weights.values())
    if total > 0:
        for k in weights:
            weights[k] = round((weights[k] / total) * 100.0, 2)

    memory_data["weights"] = weights
    return memory_data


# ==========================================
# 5. الاتصال بمنصة Capital.com
# ==========================================
def get_capital_session():
    url = f"{BASE_URL}/session"
    headers = {"X-CAP-API-KEY": CAPITAL_API_KEY, "Content-Type": "application/json"}
    payload = {"identifier": CAPITAL_IDENTIFIER, "password": CAPITAL_PASSWORD, "encryptedPassword": False}
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=10)
        if res.status_code == 200:
            return res.headers.get("CST"), res.headers.get("X-SECURITY-TOKEN"), res.json()
    except Exception:
        pass
    return None, None, None


def capital_request(method, endpoint, cst, token, params=None, json_data=None):
    url = f"{BASE_URL}{endpoint}"
    headers = {
        "CST": cst,
        "X-SECURITY-TOKEN": token,
        "Content-Type": "application/json"
    }
    try:
        res = requests.request(method, url, headers=headers, params=params, json=json_data, timeout=10)
        if res.status_code in [200, 201]:
            return res.json()
    except Exception:
        pass
    return None


def close_position_now(cst, token, deal_id):
    res = capital_request("DELETE", f"/positions/{deal_id}", cst, token)
    return res is not None


# ==========================================
# 6. محرك التحليل الكمي (10D Kalman Filter Engine)
# ==========================================
def kalman_filter(series, process_variance=1e-5, measurement_variance=1e-2):
    n = len(series)
    xhat = np.zeros(n)
    P = np.zeros(n)
    xhat[0] = series[0]
    P[0] = 1.0
    for k in range(1, n):
        xhatminus = xhat[k - 1]
        Pminus = P[k - 1] + process_variance
        K = Pminus / (Pminus + measurement_variance)
        xhat[k] = xhatminus + K * (series[k] - xhatminus)
        P[k] = (1 - K) * Pminus
    return xhat


def analyze_asset(epic, cst, token, weights):
    data = capital_request("GET", f"/prices/{epic}", cst, token, params={"resolution": "MINUTE_5", "max": 60})
    if not data or "prices" not in data or len(data["prices"]) < 30:
        return None

    prices = data["prices"]
    df = pd.DataFrame([{
        "close": (p["closePrice"]["bid"] + p["closePrice"]["ask"]) / 2,
        "high": (p["highPrice"]["bid"] + p["highPrice"]["ask"]) / 2,
        "low": (p["lowPrice"]["bid"] + p["lowPrice"]["ask"]) / 2,
        "volume": p.get("lastTradedVolume", 1)
    } for p in prices])

    close = df["close"].values
    df["kalman"] = kalman_filter(close)
    df["ema9"] = df["close"].ewm(span=9).mean()
    df["ema21"] = df["close"].ewm(span=21).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    df["rvol"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    tr = np.maximum(df["high"] - df["low"], np.abs(df["high"] - df["close"].shift(1)))
    df["atr"] = tr.rolling(14).mean()

    last = df.iloc[-1]
    prev = df.iloc[-2]

    bull_factors = {
        "kalman_trend": 1.0 if last["close"] > last["kalman"] and last["kalman"] > prev["kalman"] else 0.0,
        "ema_alignment": 1.0 if last["ema9"] > last["ema21"] else 0.0,
        "rsi_momentum": 1.0 if 52 <= last["rsi"] <= 72 else 0.0,
        "rvol_liquidity": 1.0 if last["rvol"] >= 1.1 else 0.4,
        "atr_volatility": 1.0 if last["atr"] > 0 else 0.0
    }

    bear_factors = {
        "kalman_trend": 1.0 if last["close"] < last["kalman"] and last["kalman"] < prev["kalman"] else 0.0,
        "ema_alignment": 1.0 if last["ema9"] < last["ema21"] else 0.0,
        "rsi_momentum": 1.0 if 28 <= last["rsi"] <= 48 else 0.0,
        "rvol_liquidity": 1.0 if last["rvol"] >= 1.1 else 0.4,
        "atr_volatility": 1.0 if last["atr"] > 0 else 0.0
    }

    bull_score = sum(bull_factors[k] * weights[k] for k in weights)
    bear_score = sum(bear_factors[k] * weights[k] for k in weights)

    if bull_score >= bear_score:
        direction = "BUY"
        confidence = round(bull_score, 1)
        active_factors = bull_factors
    else:
        direction = "SELL"
        confidence = round(bear_score, 1)
        active_factors = bear_factors

    return {
        "epic": epic,
        "price": round(last["close"], 4),
        "kalman": round(last["kalman"], 4),
        "direction": direction,
        "confidence": confidence,
        "atr": round(last["atr"], 4),
        "rsi": round(last["rsi"], 1),
        "rvol": round(last["rvol"], 2),
        "active_factors": active_factors
    }


# ==========================================
# 7. حارس الخروج التكيفي (Adaptive Exit Guard)
# ==========================================
def run_adaptive_exit_guard(cst, token, open_positions, analyses_cache, exit_conf_threshold, memory_data):
    closed_alerts = []
    for pos_item in open_positions:
        epic = pos_item["market"]["epic"]
        deal_id = pos_item["position"]["dealId"]
        pos_dir = pos_item["position"]["direction"]
        upl = pos_item["position"]["upl"]

        analysis = analyses_cache.get(epic)
        if not analysis:
            analysis = analyze_asset(epic, cst, token, memory_data["weights"])
            if analysis:
                analyses_cache[epic] = analysis

        if not analysis:
            continue

        cur_dir = analysis["direction"]
        cur_conf = analysis["confidence"]
        rvol = analysis["rvol"]
        price = analysis["price"]
        kalman = analysis["kalman"]

        reason = None
        if cur_dir != pos_dir and cur_conf >= exit_conf_threshold:
            reason = f"انعكاس اتجاه مؤكد إلى {cur_dir} (ثقة {cur_conf}%)"
        elif rvol >= 2.2:
            if pos_dir == "BUY" and price < kalman:
                reason = f"صدمة سيولة/أخبار هابطة (RVOL={rvol}) وكسر كالمان"
            elif pos_dir == "SELL" and price > kalman:
                reason = f"صدمة سيولة/أخبار صاعدة (RVOL={rvol}) واختراق كالمان"

        if reason:
            if close_position_now(cst, token, deal_id):
                if epic in memory_data["open_signals"]:
                    memory_data["open_signals"][epic]["exit_reason"] = reason
                closed_alerts.append(f"🛡️ حارس الخروج التكيفي أغلق {epic} ({pos_dir}) | السبب: {reason} | PnL: ${upl:.2f}")

    return closed_alerts


# ==========================================
# 8. مزامنة الصفقات المغلقة والتعلم التلقائي
# ==========================================
def sync_closed_trades_and_learn(cst, token, memory_data):
    history = capital_request("GET", "/history/activity", cst, token, params={"lastPeriod": 86400})
    if not history or "activities" not in history:
        return memory_data, False

    recorded_ids = {t.get("dealId") for t in memory_data["closed_trades"]}
    updated = False

    for act in history["activities"]:
        if act.get("type") == "POSITION" and act.get("status") == "ACCEPTED":
            details = act.get("details", {})
            deal_id = act.get("dealId")
            actions = details.get("actions", [])
            for a in actions:
                if a.get("actionType") == "POSITION_CLOSED" and deal_id not in recorded_ids:
                    tx = capital_request("GET", "/history/transactions", cst, token, params={"lastPeriod": 86400})
                    pnl = 0.0
                    if tx and "transactions" in tx:
                        for item in tx["transactions"]:
                            if item.get("dealId") == deal_id and item.get("transactionType") == "TRADE":
                                pnl = float(item.get("size", 0.0))
                                break

                    epic = act.get("epic", "UNKNOWN")
                    signal_info = memory_data["open_signals"].pop(epic, None)
                    active_factors = signal_info["active_factors"] if signal_info else {k: 1.0 for k in DEFAULT_WEIGHTS}
                    exit_reason = signal_info.get("exit_reason", "TP / SL") if signal_info else "TP / SL"

                    trade_record = {
                        "dealId": deal_id,
                        "epic": epic,
                        "direction": signal_info["direction"] if signal_info else "N/A",
                        "confidence": signal_info["confidence"] if signal_info else 0,
                        "pnl": pnl,
                        "result": "WIN" if pnl > 0 else "LOSS",
                        "exit_reason": exit_reason,
                        "closed_at": act.get("dateUTC", datetime.now(timezone.utc).isoformat()),
                        "factors": active_factors
                    }

                    memory_data["closed_trades"].append(trade_record)
                    memory_data = update_weights_from_trade(memory_data, active_factors, pnl)
                    recorded_ids.add(deal_id)
                    updated = True

    return memory_data, updated


# ==========================================
# 9. تنفيذ الصفقات وتسجيلها في الذاكرة
# ==========================================
def execute_sniper_trade(cst, token, analysis, risk_pct, balance, memory_data):
    epic = analysis["epic"]
    atr = max(analysis["atr"], analysis["price"] * 0.001)
    sl_dist = round(atr * 1.5, 4)
    tp_dist = round(atr * 3.0, 4)

    risk_amount = balance * (risk_pct / 100.0)
    size = max(0.1, round(risk_amount / max(sl_dist, 1e-4), 2))

    payload = {
        "epic": epic,
        "direction": analysis["direction"],
        "size": size,
        "guaranteedStop": False,
        "stopDistance": sl_dist,
        "profitDistance": tp_dist
    }

    res = capital_request("POST", "/positions", cst, token, json_data=payload)
    if res and "dealReference" in res:
        memory_data["open_signals"][epic] = {
            "direction": analysis["direction"],
            "confidence": analysis["confidence"],
            "entry_price": analysis["price"],
            "active_factors": analysis["active_factors"],
            "opened_at": datetime.now(timezone.utc).isoformat()
        }
        save_github_memory(memory_data, st.session_state.get("memory_sha"))
        return True, res["dealReference"]
    return False, None


# ==========================================
# 10. المساعد الذكي (Gemini Fallback Chain)
# ==========================================
def ask_gemini_advisor(prompt_text, context_summary):
    if not GEMINI_API_KEY:
        return "⚠️ مفتاح Gemini غير مضاف في Secrets."
    genai.configure(api_key=GEMINI_API_KEY)
    models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]
    full_prompt = f"""
    أنت مساعد تداول كمي خبير لنظام 10D Sniper Core V4.2 المزود بحارس الخروج التكيفي.
    بيانات النظام والذاكرة الحالية:
    {context_summary}
    
    سؤال المستخدم: {prompt_text}
    أجب باحترافية ووضوح واختصار باللغة العربية بدون رموز ماركداون معقدة حتى يسهل نطقها صوتياً.
    """
    for m in models:
        try:
            model = genai.GenerativeModel(m)
            response = model.generate_content(full_prompt)
            return response.text
        except Exception:
            continue
    return "⚠️ تعذر الاتصال بنماذج Gemini حالياً، حاول مرة أخرى."


# ==========================================
# 11. التشغيل الرئيسي ولوحة التحكم
# ==========================================
if "memory_data" not in st.session_state:
    mem, sha = load_github_memory()
    st.session_state.memory_data = mem
    st.session_state.memory_sha = sha

st.title("🎯 10D Sniper Core V4.2 — Voice, Adaptive Exit & Self-Learning")

with st.sidebar:
    st.header("⚙️ إعدادات القناص والحماية")
    auto_trade = st.toggle("تفعيل التداول الآلي الذكي", value=True)
    adaptive_exit = st.toggle("🛡️ حارس الخروج التكيفي (Adaptive Exit)", value=True)
    conf_threshold = st.slider("عتبة الثقة للدخول (%)", 70, 95, 85)
    exit_conf_threshold = st.slider("عتبة ثقة الانعكاس للخروج المبكر (%)", 65, 90, 75)
    risk_per_trade = st.slider("نسبة المخاطرة لكل صفقة (%)", 0.5, 5.0, 1.5, 0.5)
    assets = st.multiselect(
        "الأصول المراقبة",
        ["GOLD", "US100", "EURUSD", "BTCUSD", "OIL_CRUDE"],
        default=["GOLD", "US100", "EURUSD"]
    )
    st.divider()
    mem_status = "🟢 متصلة بـ GitHub" if GITHUB_TOKEN else "🔴 غير متصلة"
    st.write(f"**حالة الذاكرة الدائمة:** {mem_status}")
    if st.button("🔄 تحديث الذاكرة يدوياً"):
        mem, sha = load_github_memory()
        st.session_state.memory_data = mem
        st.session_state.memory_sha = sha
        st.success("تمت مزامنة الذاكرة!")

cst, token, session_info = get_capital_session()

if not cst:
    st.error("❌ تعذر الاتصال بحساب Capital.com Demo. تأكد من المفاتيح في Secrets.")
    st.stop()

positions_data = capital_request("GET", "/positions", cst, token)
open_positions = positions_data.get("positions", []) if positions_data else []
open_epics = {p["market"]["epic"] for p in open_positions}

analyses_cache = {}
for epic in assets:
    res_a = analyze_asset(epic, cst, token, st.session_state.memory_data["weights"])
    if res_a:
        analyses_cache[epic] = res_a

if adaptive_exit and open_positions:
    exit_alerts = run_adaptive_exit_guard(
        cst, token, open_positions, analyses_cache, exit_conf_threshold, st.session_state.memory_data
    )
    for alert in exit_alerts:
        st.warning(alert)
    if exit_alerts:
        positions_data = capital_request("GET", "/positions", cst, token)
        open_positions = positions_data.get("positions", []) if positions_data else []
        open_epics = {p["market"]["epic"] for p in open_positions}

st.session_state.memory_data, learned = sync_closed_trades_and_learn(
    cst, token, st.session_state.memory_data
)
if learned:
    save_github_memory(st.session_state.memory_data, st.session_state.get("memory_sha"))
    st.toast("🧠 القناص تعلم من صفقة مغلقة وحدّث أوزان المؤشرات!", icon="🎯")

accounts = capital_request("GET", "/accounts", cst, token)
balance = accounts["accounts"][0]["balance"]["balance"] if accounts else 0.0
pnl_open = accounts["accounts"][0]["balance"]["profitLoss"] if accounts else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 رصيد الحساب", f"${balance:,.2f}")
col2.metric("📈 الربح/الخسارة المفتوحة", f"${pnl_open:,.2f}")
col3.metric("📌 الصفقات المفتوحة", f"{len(open_positions)}")
col4.metric("🧠 الصفقات المتعلم منها", f"{len(st.session_state.memory_data['closed_trades'])}")

tab1, tab2, tab3 = st.tabs(["📡 الرادار الحي والتداول", "🧠 الذاكرة الدائمة والتعلم الذاتي", "🎙️ المستشار الذكي"])

with tab1:
    st.subheader("تحليل الأبعاد العشرة المباشر (10D Kalman Scan)")
    cols = st.columns(len(assets)) if assets else []
    for idx, epic in enumerate(assets):
        analysis = analyses_cache.get(epic)
        if analysis:
            with cols[idx]:
                color = "#00ff88" if analysis["confidence"] >= conf_threshold else "#8b949e"
                st.markdown(f"""
                <div class="sniper-card" style="border-left-color: {color};">
                    <h4>{epic} — {analysis['direction']}</h4>
                    <p><b>السعر:</b> {analysis['price']}</p>
                    <p><b>نسبة الثقة:</b> {analysis['confidence']}%</p>
                    <p><b>RSI:</b> {analysis['rsi']} | <b>RVOL:</b> {analysis['rvol']}</p>
                </div>
                """, unsafe_allow_html=True)

                if auto_trade and analysis["confidence"] >= conf_threshold and epic not in open_epics:
                    ok, ref = execute_sniper_trade(
                        cst, token, analysis, risk_per_trade, balance, st.session_state.memory_data
                    )
                    if ok:
                        st.success(f"🎯 تم قنص صفقة {analysis['direction']} على {epic}!")

    st.subheader("📋 الصفقات المفتوحة حالياً (تحت حماية حارس الخروج التكيفي)")
    if open_positions:
        pos_list = [{
            "الأصل": p["market"]["epic"],
            "الاتجاه": p["position"]["direction"],
            "الحجم": p["position"]["size"],
            "سعر الدخول": p["position"]["level"],
            "الربح/الخسارة": p["position"]["upl"]
        } for p in open_positions]
        st.dataframe(pd.DataFrame(pos_list), use_container_width=True)
    else:
        st.info("لا توجد صفقات مفتوحة حالياً — القناص يراقب السوق بصمت.")

with tab2:
    st.subheader("⚖️ أوزان المؤشرات الحالية (تتعدل ذاتياً مع كل صفقة)")
    weights_df = pd.DataFrame([
        {"المؤشر": k, "الوزن الحالي (%)": v}
        for k, v in st.session_state.memory_data["weights"].items()
    ])
    st.bar_chart(weights_df.set_index("المؤشر"))

    st.subheader("📚 الصندوق الأسود — سجل الصفقات التاريخية المحفوظة")
    closed = st.session_state.memory_data["closed_trades"]
    if closed:
        st.dataframe(pd.DataFrame(closed), use_container_width=True)
    else:
        st.info("لم تُغلق أي صفقة بعد منذ تفعيل الذاكرة الدائمة. أول صفقة تُغلق ستُسجل هنا فوراً وتُعدّل الأوزان.")

with tab3:
    st.subheader("🎙️ المستشار الذكي — تكلم مع القناص بالصوت والكتابة")
    
    ctx = json.dumps({
        "balance": balance,
        "open_positions_count": len(open_positions),
        "adaptive_exit_enabled": adaptive_exit,
        "exit_conf_threshold": exit_conf_threshold,
        "weights": st.session_state.memory_data["weights"],
        "total_learned_trades": len(st.session_state.memory_data["closed_trades"]),
        "recent_trades": st.session_state.memory_data["closed_trades"][-5:]
    }, ensure_ascii=False)

    audio_value = st.audio_input("🎤 اضغط للتحدث مع القناص مباشرة")
    user_q = st.text_input("أو اكتب سؤالك هنا:")
    send_text = st.button("إرسال السؤال المكتوب")

    ans = None
    if audio_value is not None:
        with st.spinner("🎧 القناص يسمعك ويحلل بياناته..."):
            try:
                genai.configure(api_key=GEMINI_API_KEY)
                for m in ["gemini-2.5-flash", "gemini-2.0-flash"]:
                    try:
                        model = genai.GenerativeModel(m)
                        audio_bytes = audio_value.getvalue()
                        response = model.generate_content([
                            f"أنت مساعد تداول كمي خبير لنظام 10D Sniper Core V4.2. بيانات الحساب والذاكرة: {ctx}. اسمع سؤال المستخدم وأجب باحترافية واختصار باللغة العربية بدون رموز ماركداون.",
                            {"mime_type": "audio/wav", "data": audio_bytes}
                        ])
                        ans = response.text
                        break
                    except Exception:
                        continue
            except Exception as e:
                st.error(f"حدث خطأ أثناء معالجة الصوت: {e}")
    elif send_text and user_q:
        with st.spinner("🧠 جاري التفكير..."):
            ans = ask_gemini_advisor(user_q, ctx)

    if ans:
        st.success("رد القناص:")
        st.write(ans)
        try:
            clean_text = ans.replace("*", "").replace("#", "")
            tts = gTTS(text=clean_text, lang="ar")
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            st.audio(fp, format="audio/mp3", autoplay=True)
        except Exception:
            st.info("تم عرض الرد مكتوباً (تعذر توليد الصوت حالياً).")

# إيقاف التحديث التلقائي مؤقتاً لو المستخدم بيستخدم المايكروفون عشان ما يقطعش التسجيل
if audio_value is None:
    time.sleep(20)
    st.rerun()
