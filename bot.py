import os
import requests
import pandas as pd
from google import genai

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
WHATSAPP_TOKEN = os.environ["WHATSAPP_TOKEN"]
WHATSAPP_PHONE_ID = os.environ["WHATSAPP_PHONE_ID"]
MY_WHATSAPP_NUMBER = os.environ["MY_WHATSAPP_NUMBER"]

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-4-hydrogen"

WATCHLIST = [
    "FIGHTUSDT", "TAGUSDT", "CKBUSDT", "SENTUSDT", "PONSUSDT",
    "STRKUSDT", "CAPUSDT", "ZAMAUSDT", "EIGENUSDT",
    "MONUSDT", "XPLUSDT", "KMNOUSDT", "PREDICTUSDT", "PENGUUSDT",
    "ZROUSDT", "FILUSDT", "VVVUSDT", "ZECUSDT",
    "CRVUSDT", "INJUSDT", "KITEUSDT", "WLFIUSDT", "VIRTUALUSDT",
    "NMRUSDT", "ETHFIUSDT", "币安人生USDT", "NEARUSDT"
]

BINANCE_BLOCKED = False


def fmt_price(val):
    val = float(val)
    if val < 1:
        return round(val, 6)
    elif val < 100:
        return round(val, 4)
    return round(val, 2)


def send_whatsapp(message_text):
    url = f"https://graph.facebook.com/v27.0/{WHATSAPP_PHONE_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json"
    }
    # Split safely if message approaches WhatsApp's 4096-character limit
    chunks = []
    while len(message_text) > 3800:
        split_at = message_text.rfind("\n", 0, 3800)
        if split_at == -1:
            split_at = 3800
        chunks.append(message_text[:split_at].strip())
        message_text = message_text[split_at:].strip()
    if message_text:
        chunks.append(message_text)

    for idx, chunk in enumerate(chunks, 1):
        payload = {
            "messaging_product": "whatsapp",
            "to": MY_WHATSAPP_NUMBER,
            "type": "text",
            "text": {"body": chunk}
        }
        res = requests.post(url, headers=headers, json=payload, timeout=15)
        if res.status_code == 200:
            print(f"✅ WhatsApp part {idx}/{len(chunks)} sent!")
        else:
            print(f"❌ WhatsApp Error ({res.status_code}): {res.text}")


def fetch_futures_candles(symbol, interval="1h", limit=100):
    global BINANCE_BLOCKED

    # 1. Try Binance USD-M Futures (skip immediately if US runner is geo-blocked)
    if not BINANCE_BLOCKED:
        try:
            res = requests.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=6
            )
            if res.status_code == 451:
                BINANCE_BLOCKED = True
                print("ℹ️ Binance geo-blocked on runner; using Bitget/Gate.io feeds.")
            elif res.status_code == 200:
                df = pd.DataFrame(res.json(), columns=[
                    "Time", "Open", "High", "Low", "Close", "Volume",
                    "Close_time", "Quote_vol", "Trades", "Taker_buy_base", "Taker_buy_quote", "Ignore"
                ])
                df["Time"] = pd.to_datetime(df["Time"], unit="ms")
                df = df.set_index("Time")
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col] = df[col].astype(float)
                return df
        except Exception:
            pass

    # 2. Fallback to Bitget Futures
    try:
        bg_interval = interval.replace("h", "H")
        res = requests.get(
            "https://api.bitget.com/api/v2/mix/market/candles",
            params={
                "symbol": symbol,
                "productType": "USDT-FUTURES",
                "granularity": bg_interval,
                "limit": limit
            },
            timeout=6
        )
        if res.status_code == 200 and res.json().get("code") == "00000":
            data = res.json()["data"]
            if data:
                df = pd.DataFrame(data, columns=[
                    "Time", "Open", "High", "Low", "Close", "Volume", "Quote_vol"
                ])
                df["Time"] = pd.to_datetime(df["Time"].astype(float), unit="ms")
                df = df.set_index("Time").sort_index()
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col] = df[col].astype(float)
                return df
    except Exception:
        pass

    # 3. Fallback to Gate.io Futures
    try:
        gate_symbol = symbol.replace("USDT", "_USDT")
        res = requests.get(
            "https://api.gateio.ws/api/v4/futures/usdt/candlesticks",
            params={"contract": gate_symbol, "interval": interval, "limit": limit},
            timeout=6
        )
        if res.status_code == 200:
            data = res.json()
            if data:
                df = pd.DataFrame(data)
                df["Time"] = pd.to_datetime(df["t"].astype(float), unit="s")
                df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
                df = df.set_index("Time").sort_index()
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col] = df[col].astype(float)
                return df
    except Exception:
        pass

    return None


def calc_core_metrics(df):
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()

    up_move = df['High'].diff()
    down_move = -df['Low'].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    plus_di = 100 * (plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr.replace(0, 1e-10))
    minus_di = 100 * (minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr.replace(0, 1e-10))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10)

    df['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    df['ATR'] = atr
    return df


def analyze_pair(symbol):
    df_1h = fetch_futures_candles(symbol, interval="1h", limit=100)
    if df_1h is None or len(df_1h) < 55:
        return None

    df_4h = fetch_futures_candles(symbol, interval="4h", limit=70)
    df_15m = fetch_futures_candles(symbol, interval="15m", limit=70)

    df_1h = calc_core_metrics(df_1h)
    latest_1h = df_1h.iloc[-2]
    recent_1h = df_1h.iloc[-10:-1]  # Last ~8-9 hours structure

    price = float(latest_1h['Close'])
    atr_1h = float(latest_1h['ATR'])
    atr_pct_1h = round((atr_1h / price) * 100, 2)
    adx_1h = round(float(latest_1h['ADX']), 1)
    rsi_1h = round(float(latest_1h['RSI']), 1)

    trend_1h = "UP" if latest_1h['EMA_20'] > latest_1h['EMA_50'] else "DOWN"

    trend_4h = "N/A"
    if df_4h is not None and len(df_4h) >= 52:
        ema20_4h = df_4h['Close'].ewm(span=20, adjust=False).mean().iloc[-2]
        ema50_4h = df_4h['Close'].ewm(span=50, adjust=False).mean().iloc[-2]
        trend_4h = "UP" if ema20_4h > ema50_4h else "DOWN"

    rsi_15m = None
    trend_15m = "N/A"
    if df_15m is not None and len(df_15m) >= 52:
        df_15m = calc_core_metrics(df_15m)
        latest_15m = df_15m.iloc[-2]
        rsi_15m = round(float(latest_15m['RSI']), 1)
        trend_15m = "UP" if latest_15m['EMA_20'] > latest_15m['EMA_50'] else "DOWN"

    # Rule-based 2-8h Grid Suitability Score
    score = 0
    if 15 <= adx_1h <= 35:
        score += 3  # Sweet spot for grids (active movement without runaway trend)
    elif adx_1h < 15:
        score += 1  # Quiet ranging
    else:
        score -= 2  # Overextended / high liquidation risk

    if 0.6 <= atr_pct_1h <= 3.5:
        score += 3  # Ideal hourly volatility for 2-8h grid fills
    elif atr_pct_1h > 3.5:
        score += 1  # Very volatile (needs wider range)

    if trend_1h == trend_4h and trend_1h == trend_15m:
        score += 2  # Clean multi-timeframe alignment
    elif trend_1h == trend_4h:
        score += 1

    if adx_1h > 40:
        suggested_mode = "WAIT (Overextended)"
    elif adx_1h < 22:
        suggested_mode = "NEUTRAL GRID"
    elif trend_1h == "UP" and trend_4h == "UP":
        suggested_mode = "LONG GRID"
    elif trend_1h == "DOWN" and trend_4h == "DOWN":
        suggested_mode = "SHORT GRID"
    else:
        suggested_mode = "NEUTRAL / WAIT"

    return {
        "symbol": symbol,
        "price": fmt_price(price),
        "trend_15m": trend_15m,
        "trend_1h": trend_1h,
        "trend_4h": trend_4h,
        "adx_1h": adx_1h,
        "rsi_1h": rsi_1h,
        "rsi_15m": rsi_15m,
        "atr_pct_1h": atr_pct_1h,
        "grid_lower": fmt_price(price - 2.2 * atr_1h),
        "grid_upper": fmt_price(price + 2.2 * atr_1h),
        "swing_low": fmt_price(recent_1h['Low'].min()),
        "swing_high": fmt_price(recent_1h['High'].max()),
        "mode": suggested_mode,
        "score": score
    }


def build_fallback_report(results, skipped):
    ranked = sorted(results, key=lambda x: x["score"], reverse=True)
    top3 = ranked[:3]

    lines = ["📊 *BITSGGAP 2–8H GRID SCANNER (Rule-Based)*\n", "🏆 *TOP 3 GRID PICKS:*"]
    for i, r in enumerate(top3, 1):
        lines.append(
            f"{i}. *{r['symbol']}* — {r['mode']}\n"
            f"   Trend (15m/1H/4H): {r['trend_15m']}/{r['trend_1h']}/{r['trend_4h']} | ADX: {r['adx_1h']} | Vol: {r['atr_pct_1h']}%\n"
            f"   Range: {r['grid_lower']} – {r['grid_upper']}"
        )

    lines.append("\n📋 *ALL PAIRS TREND (1H / 4H):*")
    for r in ranked:
        lines.append(f"• {r['symbol']}: {r['trend_1h']}/{r['trend_4h']} | ADX {r['adx_1h']} | {r['mode']}")

    if skipped:
        lines.append(f"\n⚠️ Skipped (no feed): {', '.join(skipped)}")
    return "\n".join(lines)


def generate_ai_report(results, skipped):
    summary_lines = []
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        summary_lines.append(
            f"{r['symbol']} | Price:{r['price']} | 15m/1H/4H:{r['trend_15m']}/{r['trend_1h']}/{r['trend_4h']} | "
            f"1H_ADX:{r['adx_1h']} | 1H_RSI:{r['rsi_1h']} | 15m_RSI:{r['rsi_15m']} | "
            f"1H_ATR%:{r['atr_pct_1h']}% | SugRange:{r['grid_lower']}-{r['grid_upper']} | "
            f"8hSwing:{r['swing_low']}-{r['swing_high']}"
        )
    data_block = "\n".join(summary_lines)

    prompt = f"""
    You are a Bitsgap Futures Grid trading analyst. Below is live multi-timeframe data for {len(results)} USDT futures pairs:

    {data_block}

    Write a clean, mobile-friendly WhatsApp report (use *bold* for headings, NO markdown tables, keep total message under 3200 characters):

    1. *🏆 TOP 3 PAIRS FOR 2–8 HOUR GRID*:
       Pick the 3 best pairs for running a Bitsgap Futures Grid bot over the next 2 to 8 hours (prefer controlled ADX 15–35, healthy 1H ATR% volatility 0.7%–3.5%, and clear trend alignment or clean range). For each of the 3 picks, write 3 short lines:
       - Pair + Recommended Mode (LONG GRID / SHORT GRID / NEUTRAL GRID)
       - Suggested Range & Stop-Loss level
       - 1-line reason why it fits the next 2–8 hours

    2. *⚠️ AVOID NOW*:
       List any pairs with ADX > 40 (overextended) or dead/choppy conditions in 1–2 lines.

    3. *📋 ALL PAIRS TREND CHECK*:
       List every single pair above in 1 compact line each:
       `PAIR: Trend (Bullish / Bearish / Ranging) — Best Mode`
    """
    try:
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        report = response.text.strip()
        if skipped:
            report += f"\n\n⚠️ *Skipped (not on Bitget/Gate.io):* {', '.join(skipped)}"
        return report
    except Exception as e:
        print(f"⚠️ Gemini busy ({e}), using rule-based report.")
        return build_fallback_report(results, skipped)


# --- MAIN EXECUTION ---
print(f"🚀 Scanning {len(WATCHLIST)} pairs for 2–8h Bitsgap Grid setups...")
results = []
skipped = []

for sym in WATCHLIST:
    data = analyze_pair(sym)
    if data:
        results.append(data)
        print(f"✓ {sym}: 1H={data['trend_1h']} 4H={data['trend_4h']} ADX={data['adx_1h']} ATR%={data['atr_pct_1h']}%")
    else:
        skipped.append(sym)
        print(f"✗ {sym}: No futures feed available")

if results:
    final_msg = generate_ai_report(results, skipped)
    send_whatsapp(final_msg)
else:
    print("❌ No pairs could be fetched.")
