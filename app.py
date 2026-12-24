<urlopen error unknown url type: [https]>
```[cite: 9]

يعني **الرابط نفسه في الكود مكتوب صح، بس متصفح Chrome أو الترجمة حوّلت `https://` لـ `[https]`** أو فيه **أقواس مربعة `[]` زيادة / رابط ماركداون** جوه `app.py` في دالة `get_github_url()` (لما بتنسخ الكود والصفحة فيها تنسيق أو ترجمة، أحياناً `https://...` بتتنسخ كـ `[https://...](https://...)` أو `(https)`).

### الحل النهائي في 10 ثواني من غير ما نعيد الكود كله:
بدّلنا `https` في الكود بـ **دمج حروف عادي** (`"ht" + "tps://[api.github.com/](https://api.github.com/)..."`) عشان **يستحيل** أي متصفح أو ترجمة تلعب فيها أو تحولها لأقواس!

بما إنك بتحب تاخد **الكود كامل** عشان متقصش وتلصق، ده ملف `app.py` الكامل والنهائي، بس **أهم حاجة قبل ما تضغط Copy**:
1. اضغط على علامة **إيقاف الترجمة** في Chrome لو شغالة.
2. امسح كل اللي في `app.py` على GitHub (`Ctrl + A` ثم `Backspace`).
3. انسخ الكود ده من زر **Copy** والصقه، واضغط **Commit changes**:

```python
import streamlit as st
import requests
import urllib.request
import urllib.error
import pandas as pd
import numpy as np
import time
import json
import base64
import io
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import google.generativeai as genai
from gtts import gTTS

# ==========================================
# 1. إعدادات الصفحة والواجهة
# ==========================================
st.set_page_config(page_title="10D Sniper Core V5.1 | News Sentiment & Server SL/TP", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; color: #ffffff; }
    .stMetric { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    .sniper-card { background-color: #161b22; padding: 20px; border-radius: 12px; border-left: 5px solid #00ff88; margin-bottom: 15px; }
    .news-card { background-color: #161b22; padding: 12px 16px; border-radius: 10px; border: 1px solid #30363d; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. تحميل المفاتيح السرية (Secrets)
# ==========================================
CAPITAL_API_KEY = str(st.secrets.get("CAPITAL_API_KEY", "")).strip()
CAPITAL_IDENTIFIER = str(st.secrets.get("CAPITAL_IDENTIFIER", "")).strip()
CAPITAL_PASSWORD = str(st.secrets.get("CAPITAL_PASSWORD", "")).strip()
GEMINI_API_KEY = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
GITHUB_TOKEN = str(st.secrets.get("GITHUB_TOKEN", "")).strip()
RAW_REPO = str(st.secrets.get("GITHUB_REPO", "ahmed11223345/ai-quant-trader"))
GITHUB_REPO = "".join(c for c in RAW_REPO if c.isascii() and (c.isalnum() or c in "-_/")).strip("/")

BASE_URL = "ht" + "tps://demo-api-capital.backend-capital.com/api/v1"
MEMORY_FILE_PATH = "sniper_memory.json"

DEFAULT_WEIGHTS = {
    "kalman_trend": 25.0,
    "ema_alignment": 20.0,
    "rsi_momentum": 15.0,
    "rvol_liquidity": 20.0,
    "atr_volatility": 20.0
}

NEWS_QUERIES = {
    "EURUSD": "EUR USD forex federal reserve ECB news",
    "GBPUSD": "GBP USD forex Bank of England news",
    "US100": "Nasdaq 100 tech stocks US inflation Fed news",
    "GOLD": "gold price XAU USD inflation Fed news",
    "NVDA": "NVIDIA NVDA stock AI news",
    "BTCUSD": "Bitcoin BTC crypto news",
    "OIL_CRUDE": "crude oil WTI price OPEC news"
}

@st.cache_data(ttl=3600)
def get_available_gemini_models(api_key):
    if not api_key:
        return []
    genai.configure(api_key=api_key)
    try:
        models = [
            m.name for m in genai.list_models()
            if "generateContent" in getattr(m, "supported_generation_methods", [])
            and "gemini" in m.name.lower()
            and "image" not in m.name.lower()
            and "tts" not in m.name.lower()
            and "embedding" not in m.name.lower()
        ]
        def score(name):
            n = name.lower()
            if "2.5-flash" in n and "preview" not in n and "lite" not in n:
                return 0
            if "2.0-flash" in n and "lite" not in n:
                return 1
            if "2.5-flash" in n:
                return 2
            if "flash" in n and "latest" not in n:
                return 3
            if "flash-latest" in n:
                return 5
            return 4
        return sorted(models, key=score)
    except Exception:
        return ["gemini-2.5-flash", "gemini-2.0-flash"]

@st.cache_data(ttl=900)
def fetch_rss_headlines(epic, max_items=6):
    query = NEWS_QUERIES.get(epic, f"{epic} market news")
    url = "ht" + "tps://news.google.com/rss/search?q=" + requests.utils.quote(query) + "&hl=en-US&gl=US&ceid=US:en"
    try:
        res = requests.get(url, timeout=8)
        if res.status_code != 200:
            return []
        root = ET.fromstring(res.content)
        titles = []
        for item in root.findall("./channel/item")[:max_items]:
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                titles.append(title_el.text.strip())
        return titles
    except Exception:
        return []

@st.cache_data(ttl=900)
def analyze_news_sentiment(epic, api_key):
    headlines = fetch_rss_headlines(epic)
    if not headlines or not api_key:
        return {"bias": "NEUTRAL", "score": 0, "summary": "لا توجد أخبار عاجلة كافية حالياً.", "headlines": headlines}
    genai.configure(api_key=api_key)
    prompt = f"""
    أنت محلل أخبار اقتصادية وتداول كمي. هذه أحدث عناوين الأخبار الخاصة بالأصل {epic}:
    {json.dumps(headlines, ensure_ascii=False)}
    أرجع النتيجة بصيغة JSON فقط بدون أي كلام إضافي أو علامات ```:
    {{"bias": "BULLISH" أو "BEARISH" أو "NEUTRAL", "score": رقم صحيح من -100 إلى 100 (الموجب للصعود والسالب للهبوط), "summary": "ملخص من جملة واحدة بالعربية"}}
    """
    for m in get_available_gemini_models(api_key)[:2]:
        try:
            model = genai.GenerativeModel(m)
            res = model.generate_content(prompt, request_options={"timeout": 20})
            raw = res.text.strip().replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            return {
                "bias": str(parsed.get("bias", "NEUTRAL")).upper(),
                "score": int(parsed.get("score", 0)),
                "summary": str(parsed.get("summary", "تحليل متعادل.")),
                "headlines": headlines
            }
        except Exception:
            continue
    return {"bias": "NEUTRAL", "score": 0, "summary": "تعذر تحليل الأخبار مؤقتاً — تم التخطي بأمان.", "headlines": headlines}

# ==========================================
# 3. الاتصال بـ GitHub (مضاد لتحويل الروابط)
# ==========================================
def get_github_url():
    clean_repo = "".join(c for c in str(GITHUB_REPO) if c.isascii() and (c.isalnum() or c in "-_/")).strip("/")
    return "ht" + "tps://[api.github.com/repos/](https://api.github.com/repos/)" + clean_repo + "/contents/" + MEMORY_FILE_PATH

def github_http_request(method, url, body_dict=None, timeout=12):
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "10D-Sniper-Bot/5.1"
    }
    data_bytes = None
    if body_dict is not None:
        data_bytes = json.dumps(body_dict).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:
        return 0, str(e)

def get_github_sha():
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return None
    status, payload = github_http_request("GET", get_github_url(), timeout=10)
    if status == 200 and isinstance(payload, dict):
        return payload.get("sha")
    return None

def load_github_memory():
    default_data = {
        "weights": DEFAULT_WEIGHTS.copy(),
        "auto_conf_threshold": 85.0,
        "peak_pnls": {},
        "be_moved": {},
        "open_signals": {},
        "last_closed_by_epic": {},
        "closed_trades": [],
        "ai_lessons": [],
        "last_updated": datetime.now(timezone.utc).isoformat()
    }
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return default_data
    status, payload = github_http_request("GET", get_github_url(), timeout=10)
    if status == 200 and isinstance(payload, dict):
        try:
            content = base64.b64decode(payload["content"]).decode("utf-8")
            data = json.loads(content)
            for k, v in DEFAULT_WEIGHTS.items():
                data.setdefault("weights", {})[k] = data["weights"].get(k, v)
            data.setdefault("auto_conf_threshold", 85.0)
            data.setdefault("peak_pnls", {})
            data.setdefault("be_moved", {})
            data.setdefault("open_signals", {})
            data.setdefault("last_closed_by_epic", {})
            data.setdefault("closed_trades", [])
            data.setdefault("ai_lessons", [])
            return data
        except Exception as e:
            st.sidebar.warning(f"تنبيه قراءة محتوى الذاكرة: {e}")
    elif status == 404:
        save_github_memory(default_data)
        return default_data
    elif status == 0:
        st.sidebar.warning(f"تنبيه قراءة الذاكرة: {payload}")
    return default_data

def save_github_memory(memory_data):
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return False
    url = get_github_url()
    memory_data["last_updated"] = datetime.now(timezone.utc).isoformat()
    encoded_content = base64.b64encode(
        json.dumps(memory_data, indent=2, ensure_ascii=False).encode("utf-8")
    ).decode("utf-8")
    for attempt in range(2):
        current_sha = get_github_sha()
        body = {
            "message": f"🧠 Sniper V5.1 Sync ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')})",
            "content": encoded_content
        }
        if current_sha:
            body["sha"] = current_sha
        status, _ = github_http_request("PUT", url, body_dict=body, timeout=12)
        if status in [200, 201]:
            return True
        elif status == 409 and attempt == 0:
            time.sleep(0.8)
            continue
        else:
            time.sleep(0.8)
    return False

def generate_ai_lesson(trade_record):
    if not GEMINI_API_KEY:
        return None
    genai.configure(api_key=GEMINI_API_KEY)
    prompt = f"""
    أنت مدرب تداول كمي. هذه بيانات صفقة أُغلقت للتو:
    {json.dumps(trade_record, ensure_ascii=False)}
    استخلص درساً عملياً واحداً مختصراً جداً (سطر واحد بالعربية) يتعلمه البوت ليحسن صفقاته القادمة.
    """
    for m in get_available_gemini_models(GEMINI_API_KEY)[:2]:
        try:
            model = genai.GenerativeModel(m)
            res = model.generate_content(prompt, request_options={"timeout": 25})
            return res.text.strip().replace("*", "").replace("#", "")
        except Exception:
            continue
    return None

def update_learning_from_trade(memory_data, trade_record):
    weights = memory_data["weights"]
    pnl = trade_record.get("pnl", 0.0)
    active_factors = trade_record.get("factors", {})
    is_win = pnl > 0
    lr = 0.06 if is_win else -0.08
    for factor, score_ratio in active_factors.items():
        if factor in weights and score_ratio > 0.5:
            new_w = weights[factor] * (1 + lr * score_ratio)
            weights[factor] = round(max(5.0, min(40.0, new_w)), 2)
    total = sum(weights.values())
    if total > 0:
        for k in weights:
            weights[k] = round((weights[k] / total) * 100.0, 2)
    memory_data["weights"] = weights
    cur_thresh = memory_data.get("auto_conf_threshold", 85.0)
    if is_win:
        cur_thresh = max(80.0, cur_thresh - 0.5)
    else:
        cur_thresh = min(94.0, cur_thresh + 1.5)
    memory_data["auto_conf_threshold"] = round(cur_thresh, 1)
    lesson = generate_ai_lesson(trade_record)
    if lesson:
        memory_data.setdefault("ai_lessons", []).append({
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "epic": trade_record.get("epic"),
            "result": trade_record.get("result"),
            "lesson": lesson
        })
        memory_data["ai_lessons"] = memory_data["ai_lessons"][-20:]
    return memory_data

def get_capital_session(force_refresh=False):
    if not force_refresh and st.session_state.get("cap_cst") and st.session_state.get("cap_token"):
        return st.session_state.cap_cst, st.session_state.cap_token, None
    url = f"{BASE_URL}/session"
    headers = {"X-CAP-API-KEY": CAPITAL_API_KEY, "Content-Type": "application/json"}
    payload = {"identifier": CAPITAL_IDENTIFIER, "password": CAPITAL_PASSWORD, "encryptedPassword": False}
    for _ in range(3):
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=12)
            if res.status_code == 200:
                cst = res.headers.get("CST")
                token = res.headers.get("X-SECURITY-TOKEN")
                st.session_state.cap_cst = cst
                st.session_state.cap_token = token
                return cst, token, res.json()
        except Exception:
            time.sleep(1.5)
    return None, None, None

def capital_request(method, endpoint, cst, token, params=None, json_data=None):
    url = f"{BASE_URL}{endpoint}"
    headers = {"CST": cst, "X-SECURITY-TOKEN": token, "Content-Type": "application/json"}
    try:
        res = requests.request(method, url, headers=headers, params=params, json=json_data, timeout=10)
        if res.status_code in [200, 201]:
            return res.json()
    except Exception:
        pass
    return None

def update_position_sl_tp(cst, token, deal_id, stop_level, profit_level=None):
    payload = {"stopLevel": round(stop_level, 4)}
    if profit_level is not None:
        payload["profitLevel"] = round(profit_level, 4)
    res = capital_request("PUT", f"/positions/{deal_id}", cst, token, json_data=payload)
    return res is not None

def close_position_now(cst, token, deal_id):
    res = capital_request("DELETE", f"/positions/{deal_id}", cst, token)
    return res is not None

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
    try:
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
            direction, confidence, active_factors = "BUY", round(bull_score, 1), bull_factors
        else:
            direction, confidence, active_factors = "SELL", round(bear_score, 1), bear_factors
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
    except Exception:
        return None

def run_adaptive_exit_and_server_protection(
    cst, token, open_positions, analyses_cache, exit_conf_threshold,
    be_trigger_usd, profit_lock_start, pullback_pct, memory_data
):
    closed_alerts = []
    peak_pnls = memory_data.setdefault("peak_pnls", {})
    be_moved = memory_data.setdefault("be_moved", {})
    mem_changed = False
    for pos_item in open_positions:
        epic = pos_item["market"]["epic"]
        deal_id = pos_item["position"]["dealId"]
        pos_dir = pos_item["position"]["direction"]
        upl = float(pos_item["position"]["upl"])
        entry_level = float(pos_item["position"].get("level", 0.0))
        current_sl = pos_item["position"].get("stopLevel")
        current_tp = pos_item["position"].get("profitLevel")
        prev_peak = float(peak_pnls.get(deal_id, 0.0))
        if upl > prev_peak:
            peak_pnls[deal_id] = upl
            prev_peak = upl
            mem_changed = True
        analysis = analyses_cache.get(epic) or analyze_asset(epic, cst, token, memory_data["weights"])
        atr = analysis["atr"] if analysis else (entry_level * 0.001)
        if upl >= be_trigger_usd and not be_moved.get(deal_id, False) and entry_level > 0:
            buffer = max(atr * 0.25, entry_level * 0.0002)
            new_sl = (entry_level + buffer) if pos_dir == "BUY" else (entry_level - buffer)
            new_tp = None
            if analysis and analysis["rvol"] >= 1.2 and current_tp:
                new_tp = (float(current_tp) + atr * 0.8) if pos_dir == "BUY" else (float(current_tp) - atr * 0.8)
            should_move = (
                current_sl is None or
                (pos_dir == "BUY" and new_sl > float(current_sl)) or
                (pos_dir == "SELL" and new_sl < float(current_sl))
            )
            if should_move and update_position_sl_tp(cst, token, deal_id, new_sl, new_tp):
                be_moved[deal_id] = True
                mem_changed = True
                closed_alerts.append(f"🔒 تم نقل وقف الخسارة لـ Break-Even+ على السيرفر لصفقة {epic} ({new_sl:.4f})")
        reason = None
        if prev_peak >= profit_lock_start:
            allowed_floor = prev_peak * (1.0 - (pullback_pct / 100.0))
            if upl <= allowed_floor:
                reason = f"حجز ربح متحرك! وصلت لأعلى ربح ${prev_peak:.2f} وتراجعت إلى ${upl:.2f}"
        if not reason and analysis:
            cur_dir = analysis["direction"]
            cur_conf = analysis["confidence"]
            rvol = analysis["rvol"]
            price = analysis["price"]
            kalman = analysis["kalman"]
            if cur_dir != pos_dir and cur_conf >= exit_conf_threshold:
                reason = f"انعكاس اتجاه مؤكد إلى {cur_dir} (ثقة {cur_conf}%)"
            elif rvol >= 2.5:
                if pos_dir == "BUY" and price < kalman:
                    reason = f"صدمة سيولة/أخبار هابطة (RVOL={rvol}) وكسر كالمان"
                elif pos_dir == "SELL" and price > kalman:
                    reason = f"صدمة سيولة/أخبار صاعدة (RVOL={rvol}) واختراق كالمان"
        if reason:
            if close_position_now(cst, token, deal_id):
                memory_data.setdefault("open_signals", {}).setdefault(epic, {})["exit_reason"] = reason
                peak_pnls.pop(deal_id, None)
                be_moved.pop(deal_id, None)
                memory_data.setdefault("last_closed_by_epic", {})[epic] = datetime.now(timezone.utc).isoformat()
                mem_changed = True
                closed_alerts.append(f"🛡️ أغلق البوت {epic} ({pos_dir}) | {reason} | PnL: ${upl:.2f}")
    if mem_changed:
        save_github_memory(memory_data)
    return closed_alerts

def sync_closed_trades_from_api(cst, token, memory_data):
    tx_data = capital_request("GET", "/history/transactions", cst, token, params={"lastPeriod": 86400})
    if not tx_data or "transactions" not in tx_data:
        return memory_data, False
    recorded_refs = {str(t.get("reference")) for t in memory_data["closed_trades"]}
    updated = False
    for tx in tx_data["transactions"]:
        tx_type = str(tx.get("transactionType", "")).upper()
        ref = str(tx.get("reference") or tx.get("dealId") or "")
        if tx_type != "TRADE" or not ref or ref in recorded_refs:
            continue
        try:
            pnl = float(tx.get("size", 0.0))
        except Exception:
            pnl = 0.0
        epic = tx.get("instrumentName") or tx.get("epic") or "UNKNOWN"
        signal_info = memory_data.get("open_signals", {}).pop(epic, None)
        active_factors = signal_info.get("active_factors", {k: 1.0 for k in DEFAULT_WEIGHTS}) if signal_info else {k: 1.0 for k in DEFAULT_WEIGHTS}
        exit_reason = signal_info.get("exit_reason", "TRADE") if signal_info else "TRADE"
        closed_at = tx.get("dateUtc", datetime.now(timezone.utc).isoformat())
        trade_record = {
            "reference": ref,
            "epic": epic,
            "direction": signal_info.get("direction", "N/A") if signal_info else "N/A",
            "confidence": signal_info.get("confidence", 0) if signal_info else 0,
            "pnl": round(pnl, 2),
            "result": "WIN" if pnl > 0 else "LOSS",
            "exit_reason": exit_reason,
            "closed_at": closed_at,
            "factors": active_factors
        }
        memory_data["closed_trades"].append(trade_record)
        memory_data.setdefault("last_closed_by_epic", {})[epic] = closed_at
        memory_data = update_learning_from_trade(memory_data, trade_record)
        recorded_refs.add(ref)
        updated = True
    return memory_data, updated

def is_in_cooldown(epic, memory_data, cooldown_minutes):
    last_ts = memory_data.get("last_closed_by_epic", {}).get(epic)
    if not last_ts or cooldown_minutes <= 0:
        return False
    try:
        dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        elapsed = (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
        return elapsed < cooldown_minutes
    except Exception:
        return False

def is_news_aligned(direction, sentiment_info, min_block_score=30):
    bias = sentiment_info.get("bias", "NEUTRAL")
    score = int(sentiment_info.get("score", 0))
    if direction == "BUY" and bias == "BEARISH" and score <= -min_block_score:
        return False
    if direction == "SELL" and bias == "BULLISH" and score >= min_block_score:
        return False
    return True

def execute_sniper_trade(cst, token, analysis, risk_pct, balance, memory_data, sentiment_info):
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
        memory_data.setdefault("open_signals", {})[epic] = {
            "direction": analysis["direction"],
            "confidence": analysis["confidence"],
            "entry_price": analysis["price"],
            "news_bias": sentiment_info.get("bias", "NEUTRAL"),
            "news_score": sentiment_info.get("score", 0),
            "active_factors": analysis["active_factors"],
            "opened_at": datetime.now(timezone.utc).isoformat()
        }
        save_github_memory(memory_data)
        return True, res["dealReference"]
    return False, None

def ask_gemini_advisor(prompt_text, context_summary):
    if not GEMINI_API_KEY:
        return "⚠️ مفتاح Gemini غير مضاف في Secrets.", ""
    genai.configure(api_key=GEMINI_API_KEY)
    last_err = ""
    full_prompt = f"""أنت مساعد تداول كمي خبير لنظام 10D Sniper Core V5.1 المزود بفلتر الأخبار المعلنة وتحليل المعنويات، تعديل SL/TP على السيرفر، فلتر التهدئة، والإصلاح الذاتي التشغيلي.
بيانات النظام الحالية: {context_summary}
سؤال المستخدم: {prompt_text}
أجب بدقة وباختصار باللغة العربية بدون رموز ماركداون."""
    for m in get_available_gemini_models(GEMINI_API_KEY)[:3]:
        try:
            model = genai.GenerativeModel(m)
            response = model.generate_content(full_prompt, request_options={"timeout": 45})
            return response.text, m
        except Exception as e:
            last_err = f"[{m}] {e}"
            continue
    return f"⚠️ تعذر الاتصال بنماذج Gemini: {last_err}", ""

if "memory_data" not in st.session_state:
    st.session_state.memory_data = load_github_memory()

st.title("🎯 10D Sniper Core V5.1 — News Sentiment & Server SL/TP")

with st.sidebar:
    st.header("⚙️ إعدادات القناص (V5.1)")
    auto_trade = st.toggle("تفعيل التداول الآلي الذكي", value=True)
    use_news_filter = st.toggle("📰 تفعيل فلتر الأخبار المعلنة (منع عكس الخبر)", value=True)
    news_block_score = st.slider("حساسية حجب الصفقة ضد الخبر (القوة)", 15, 70, 30, 5)
    use_auto_thresh = st.toggle("🧠 عتبة ثقة ذاتية الضبط (Auto-Calibrate)", value=True)
    manual_conf = st.slider("عتبة الثقة اليدوية (%)", 70, 95, 85)
    cooldown_minutes = st.slider("⏳ فترة التهدئة بعد إغلاق صفقة (دقيقة)", 0, 60, 15, 5)
    st.divider()
    st.subheader("🔒 حماية الأرباح على سيرفر المنصة")
    be_trigger_usd = st.number_input("نقل SL لـ Break-Even+ عند ربح ($)", min_value=3.0, max_value=50.0, value=7.0, step=1.0)
    profit_lock_start = st.number_input("تفعيل حجز الربح المتحرك عند ($)", min_value=5.0, max_value=100.0, value=10.0, step=1.0)
    pullback_pct = st.slider("اقفل لو نزل الربح من قمته بنسبة (%)", 15, 50, 30)
    exit_conf_threshold = st.slider("عتبة ثقة الانعكاس للخروج المبكر (%)", 75, 95, 85)
    st.divider()
    risk_per_trade = st.slider("نسبة المخاطرة لكل صفقة (%)", 0.5, 3.0, 1.5, 0.5)
    assets = st.multiselect(
        "الأصول المراقبة",
        ["EURUSD", "US100", "GBPUSD", "NVDA", "GOLD", "BTCUSD", "OIL_CRUDE"],
        default=["EURUSD", "US100"]
    )
    st.divider()
    mem_status = "🟢 متصلة بـ GitHub" if GITHUB_TOKEN else "🔴 غير متصلة"
    st.write(f"**حالة الذاكرة الدائمة:** {mem_status}")
    if st.button("🔄 مزامنة الذاكرة الآن"):
        st.session_state.memory_data = load_github_memory()
        st.success("تمت مزامنة الذاكرة بنجاح!")

active_conf_threshold = st.session_state.memory_data.get("auto_conf_threshold", 85.0) if use_auto_thresh else manual_conf

cst, token, session_info = get_capital_session()
if not cst:
    st.warning("⏳ انقطع الاتصال مؤقتاً بـ Capital.com — جاري إعادة المحاولة تلقائياً (Self-Healing)...")
    time.sleep(5)
    st.rerun()

positions_data = capital_request("GET", "/positions", cst, token)
if positions_data is None:
    cst, token, _ = get_capital_session(force_refresh=True)
    if cst:
        positions_data = capital_request("GET", "/positions", cst, token)

open_positions = positions_data.get("positions", []) if positions_data else []
open_epics = {p["market"]["epic"] for p in open_positions}

analyses_cache = {}
sentiment_cache = {}
for epic in assets:
    res_a = analyze_asset(epic, cst, token, st.session_state.memory_data["weights"])
    if res_a:
        analyses_cache[epic] = res_a
    if use_news_filter:
        sentiment_cache[epic] = analyze_news_sentiment(epic, GEMINI_API_KEY)
    else:
        sentiment_cache[epic] = {"bias": "NEUTRAL", "score": 0, "summary": "الفلتر متوقف.", "headlines": []}

if open_positions:
    exit_alerts = run_adaptive_exit_and_server_protection(
        cst, token, open_positions, analyses_cache, exit_conf_threshold,
        be_trigger_usd, profit_lock_start, pullback_pct, st.session_state.memory_data
    )
    for alert in exit_alerts:
        st.warning(alert)
    if exit_alerts:
        positions_data = capital_request("GET", "/positions", cst, token)
        open_positions = positions_data.get("positions", []) if positions_data else []
        open_epics = {p["market"]["epic"] for p in open_positions}

st.session_state.memory_data, learned = sync_closed_trades_from_api(
    cst, token, st.session_state.memory_data
)
if learned:
    if save_github_memory(st.session_state.memory_data):
        st.toast("🧠 تم تسجيل صفقة TRADE حقيقية وتحديث الأوزان!", icon="🎯")

accounts = capital_request("GET", "/accounts", cst, token)
balance = accounts["accounts"][0]["balance"]["balance"] if accounts else 0.0
pnl_open = accounts["accounts"][0]["balance"]["profitLoss"] if accounts else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 رصيد الحساب", f"${balance:,.2f}")
col2.metric("📈 الربح/الخسارة المفتوحة", f"${pnl_open:,.2f}")
col3.metric("🎯 عتبة الثقة النشطة", f"{active_conf_threshold}%")
col4.metric("🧠 الصفقات الحقيقية المسجلة", f"{len(st.session_state.memory_data['closed_trades'])}")

tab1, tab2, tab3, tab4 = st.tabs(["📡 الرادار الحي والتداول", "📰 رادار الأخبار المعلنة", "🧠 الذاكرة والدروس المستفادة", "🎙️ المستشار الذكي"])

peaks = st.session_state.memory_data.get("peak_pnls", {})
be_moved_map = st.session_state.memory_data.get("be_moved", {})
open_pos_summary = [{
    "الأصل": p["market"]["epic"],
    "الاتجاه": p["position"]["direction"],
    "الحجم": p["position"]["size"],
    "الربح/الخسارة": round(float(p["position"]["upl"]), 2),
    "أعلى ربح ($)": round(float(peaks.get(p["position"]["dealId"], 0.0)), 2),
    "حماية السيرفر": "🔒 BE+" if be_moved_map.get(p["position"]["dealId"]) else "⏳"
} for p in open_positions]

with tab1:
    st.subheader("تحليل الأبعاد العشرة + بوصلة الأخبار")
    cols = st.columns(len(assets)) if assets else []
    for idx, epic in enumerate(assets):
        analysis = analyses_cache.get(epic)
        senti = sentiment_cache.get(epic, {"bias": "NEUTRAL", "score": 0})
        if analysis:
            in_cd = is_in_cooldown(epic, st.session_state.memory_data, cooldown_minutes)
            news_ok = (not use_news_filter) or is_news_aligned(analysis["direction"], senti, news_block_score)
            with cols[idx]:
                ready = analysis["confidence"] >= active_conf_threshold and not in_cd and news_ok
                color = "#00ff88" if ready else "#8b949e"
                status_badge = "⏳ تهدئة" if in_cd else ("🚫 محجوب بالخبر" if not news_ok else "🟢 جاهز")
                st.markdown(f"""
                <div class="sniper-card" style="border-left-color: {color};">
                    <h4>{epic} — {analysis['direction']} ({status_badge})</h4>
                    <p><b>السعر:</b> {analysis['price']}</p>
                    <p><b>نسبة الثقة:</b> {analysis['confidence']}%</p>
                    <p><b>اتجاه الأخبار:</b> {senti['bias']} ({senti['score']})</p>
                    <p><b>RSI:</b> {analysis['rsi']} | <b>RVOL:</b> {analysis['rvol']}</p>
                </div>
                """, unsafe_allow_html=True)
                if auto_trade and ready and epic not in open_epics:
                    ok, ref = execute_sniper_trade(
                        cst, token, analysis, risk_per_trade, balance, st.session_state.memory_data, senti
                    )
                    if ok:
                        st.success(f"🎯 تم قنص صفقة {analysis['direction']} على {epic} (متوافقة مع الأخبار)!")
    st.subheader("📋 الصفقات المفتوحة (مع حالة حماية Break-Even على السيرفر)")
    if open_pos_summary:
        st.dataframe(pd.DataFrame(open_pos_summary), use_container_width=True)
    else:
        st.info("لا توجد صفقات مفتوحة حالياً — القناص يراقب السوق والأخبار بصمت.")

with tab2:
    st.subheader("📰 بوصلة الأخبار الاقتصادية المعلنة (تحديث تلقائي كل 15 دقيقة)")
    for epic in assets:
        senti = sentiment_cache.get(epic, {"bias": "NEUTRAL", "score": 0, "summary": "", "headlines": []})
        badge_color = "#00ff88" if senti["bias"] == "BULLISH" else ("#ff4b4b" if senti["bias"] == "BEARISH" else "#8b949e")
        st.markdown(f"""
        <div class="news-card" style="border-left: 4px solid {badge_color};">
            <h4>{epic} — {senti['bias']} (القوة: {senti['score']})</h4>
            <p>{senti['summary']}</p>
        </div>
        """, unsafe_allow_html=True)
        if senti["headlines"]:
            with st.expander(f"عرض أحدث العناوين لـ {epic}"):
                for h in senti["headlines"]:
                    st.write(f"• {h}")

with tab3:
    st.subheader("⚖️ أوزان المؤشرات الحالية (تتعدل ذاتياً مع كل صفقة)")
    weights_df = pd.DataFrame([
        {"المؤشر": k, "الوزن الحالي (%)": v}
        for k, v in st.session_state.memory_data["weights"].items()
    ])
    st.bar_chart(weights_df.set_index("المؤشر"))
    st.subheader("💡 دروس السوق المستخلصة ذاتياً (AI Lessons)")
    lessons = st.session_state.memory_data.get("ai_lessons", [])
    if lessons:
        for l in reversed(lessons[-5:]):
            st.info(f"**[{l['date']}] {l['epic']} ({l['result']}):** {l['lesson']}")
    else:
        st.write("سيبدأ القناص بكتابة الدروس التي يتعلمها هنا مع أول صفقة مغلقة.")
    st.subheader("📚 الصندوق الأسود — سجل الصفقات الحقيقية (بدون تكرار أو SWAP)")
    closed = st.session_state.memory_data["closed_trades"]
    if closed:
        st.dataframe(pd.DataFrame(closed), use_container_width=True)
    else:
        st.info("لم تُسجل صفقات مغلقة بعد.")

with tab4:
    st.subheader("🎙️ المستشار الذكي — تكلم مع القناص بالصوت والكتابة")
    ctx = json.dumps({
        "balance": balance,
        "total_open_pnl": pnl_open,
        "open_positions_count": len(open_pos_summary),
        "open_positions": open_pos_summary,
        "news_sentiment": {k: {"bias": v["bias"], "score": v["score"], "summary": v["summary"]} for k, v in sentiment_cache.items()},
        "auto_conf_threshold": active_conf_threshold,
        "cooldown_minutes": cooldown_minutes,
        "weights": st.session_state.memory_data["weights"],
        "recent_lessons": st.session_state.memory_data.get("ai_lessons", [])[-5:],
        "recent_closed_trades": st.session_state.memory_data["closed_trades"][-5:]
    }, ensure_ascii=False)
    audio_value = st.audio_input("🎤 اضغط للتحدث مع القناص مباشرة")
    send_audio = st.button("🎧 إرسال الصوت للقناص") if audio_value is not None else False
    user_q = st.text_input("أو اكتب سؤالك هنا:")
    send_text = st.button("إرسال السؤال المكتوب")
    ans = None
    used_model = ""
    if audio_value is not None and (send_audio or True):
        if not GEMINI_API_KEY:
            st.error("⚠️ مفتاح GEMINI_API_KEY غير مضاف في Secrets.")
        else:
            with st.spinner("🎧 القناص يسمعك ويحلل سؤالك..."):
                genai.configure(api_key=GEMINI_API_KEY)
                mime_t = getattr(audio_value, "type", None) or "audio/wav"
                last_err = ""
                for m in get_available_gemini_models(GEMINI_API_KEY)[:3]:
                    try:
                        model = genai.GenerativeModel(m)
                        response = model.generate_content([
                            f"أنت مساعد تداول كمي خبير لنظام 10D Sniper Core V5.1. بيانات الحساب والأخبار والصفقات المفتوحة والذاكرة: {ctx}. أجب بدقة واختصار باللغة العربية بدون ماركداون.",
                            {"mime_type": mime_t, "data": audio_value.getvalue()}
                        ], request_options={"timeout": 45})
                        ans = response.text
                        used_model = m
                        break
                    except Exception as e:
                        last_err = f"[{m}] {e}"
                        continue
                if not ans and last_err:
                    st.error(f"❌ سبب عدم رد القناص على الصوت: {last_err}")
    elif send_text and user_q:
        with st.spinner("🧠 جاري التفكير..."):
            ans, used_model = ask_gemini_advisor(user_q, ctx)
    if ans:
        st.success(f"رد القناص ({used_model}):")
        st.write(ans)
        try:
            tts = gTTS(text=ans.replace("*", "").replace("#", ""), lang="ar")
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            st.audio(fp, format="audio/mp3", autoplay=True)
        except Exception as e:
            st.warning(f"تعذر تشغيل الصوت المسموع: {e}")

if audio_value is None:
    time.sleep(20)
    st.rerun()
