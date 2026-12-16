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
WATCHLIST = ["FIGHTUSDT"]
INTERVAL = "15m"

def send_whatsapp(message_text):
    url = f"https://graph.facebook.com/v27.0/{WHATSAPP_PHONE_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": MY_WHATSAPP_NUMBER,
        "type": "text",
        "text": {"body": message_text}
    }
    res = requests.post(url, headers=headers, json=payload)
    if res.status_code == 200:
        print("✅ WhatsApp alert sent!")
    else:
        print(f"❌ WhatsApp Error ({res.status_code}): {res.text}")

def fetch_futures_candles(symbol, interval="15m", limit=150):
    # 1. Try Binance USD-M Futures first
    try:
        res = requests.get(
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=10
        )
        if res.status_code == 200:
            df = pd.DataFrame(res.json(), columns=[
                "Time", "Open", "High", "Low", "Close", "Volume",
                "Close_time", "Quote_vol", "Trades", "Taker_buy_base", "Taker_buy_quote", "Ignore"
            ])
            df["Time"] = pd.to_datetime(df["Time"], unit="ms")
            df = df.set_index("Time")
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = df[col].astype(float)
            print(f"📡 Data source for {symbol} ({interval}): Binance Futures")
            return df
    except Exception:
        pass

    # 2. Fallback to Bitget Futures (unrestricted on GitHub servers)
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
            timeout=10
        )
        if res.status_code == 200 and res.json().get("code") == "00000":
            data = res.json()["data"]
            df = pd.DataFrame(data, columns=[
                "Time", "Open", "High", "Low", "Close", "Volume", "Quote_vol"
            ])
            df["Time"] = pd.to_datetime(df["Time"].astype(float), unit="ms")
            df = df.set_index("Time").sort_index()
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = df[col].astype(float)
            print(f"📡 Data source for {symbol} ({interval}): Bitget Futures")
            return df
    except Exception:
        pass

    # 3. Fallback to Gate.io Futures
    try:
        gate_symbol = symbol.replace("USDT", "_USDT")
        res = requests.get(
            "https://api.gateio.ws/api/v4/futures/usdt/candlesticks",
            params={"contract": gate_symbol, "interval": interval, "limit": limit},
            timeout=10
        )
        if res.status_code == 200:
            data = res.json()
            df = pd.DataFrame(data)
            df["Time"] = pd.to_datetime(df["t"].astype(float), unit="s")
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
            df = df.set_index("Time").sort_index()
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = df[col].astype(float)
            print(f"📡 Data source for {symbol} ({interval}): Gate.io Futures")
            return df
    except Exception:
        pass

    print(f"⚠️ All futures feeds failed for {symbol} ({interval})")
    return None

def get_1h_trend(symbol):
    df_1h = fetch_futures_candles(symbol, interval="1h", limit=60)
    if df_1h is None or len(df_1h) < 50:
        return "UNKNOWN"
    ema20 = df_1h['Close'].ewm(span=20, adjust=False).mean().iloc[-2]
    ema50 = df_1h['Close'].ewm(span=50, adjust=False).mean().iloc[-2]
    return "BULLISH" if ema20 > ema50 else "BEARISH"

def get_indicators(symbol):
    df = fetch_futures_candles(symbol, INTERVAL)
    if df is None or len(df) < 50:
        return None

    delta = df['Close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    df['VWAP'] = (tp * df['Volume']).groupby(df.index.date).cumsum() / df['Volume'].groupby(df.index.date).cumsum()

    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()

    up_move = df['High'].diff()
    down_move = -df['Low'].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    plus_di = 100 * (plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10)
    df['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    df['ATR'] = atr

    latest = df.iloc[-2]
    recent = df.iloc[-22:-1]
    price = float(latest['Close'])
    atr_val = float(latest['ATR'])

    return {
        "symbol": symbol,
        "price": round(price, 6),
        "rsi": round(float(latest['RSI']), 2),
        "adx": round(float(latest['ADX']), 2),
        "atr": round(atr_val, 6),
        "macd": round(float(latest['MACD']), 6),
        "macd_signal": round(float(latest['MACD_Signal']), 6),
        "ema_20": round(float(latest['EMA_20']), 6),
        "ema_50": round(float(latest['EMA_50']), 6),
        "vwap": round(float(latest['VWAP']), 6),
        "swing_high": round(float(recent['High'].max()), 6),
        "swing_low": round(float(recent['Low'].min()), 6),
        "grid_lower": round(price - (2.5 * atr_val), 6),
        "grid_upper": round(price + (2.5 * atr_val), 6),
        "trend_1h": get_1h_trend(symbol)
    }

def analyze_with_ai(data):
    prompt = f"""
    You are a Futures Grid trading specialist for Bitsgap. Analyze {data['symbol']} ({INTERVAL} + 1H filter):
    - Close Price: {data['price']} | 1H Trend: {data['trend_1h']}
    - ADX (14): {data['adx']} (<25 Ranging, 25-40 Healthy Trend, >40 Overextended/Risky)
    - ATR (14): {data['atr']} | Suggested Grid Range: {data['grid_lower']} - {data['grid_upper']}
    - 20-Candle Swing Low/High: {data['swing_low']} / {data['swing_high']}
    - VWAP: {data['vwap']} | EMA 20: {data['ema_20']} | EMA 50: {data['ema_50']}
    - RSI (14): {data['rsi']} | MACD: {data['macd']} (Signal: {data['macd_signal']})

    Reply with a concise Bitsgap Setup Card (max 5 lines):
    - Recommended Bot: (LONG GRID / SHORT GRID / NEUTRAL GRID / WAIT)
    - Regime: (e.g., Ranging, Healthy Uptrend, or Overextended - avoid if ADX > 40)
    - Suggested Range: {data['grid_lower']} - {data['grid_upper']}
    - Stop-Loss / Invalidation: (exact price level based on VWAP or Swing High/Low)
    - Note: (1 short line explaining why)
    """
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text.strip()

for symbol in WATCHLIST:
    stats = get_indicators(symbol)
    if stats:
        print(f"{symbol} | Close: {stats['price']} | ADX: {stats['adx']} | RSI: {stats['rsi']} | 1H: {stats['trend_1h']}")
        ai_reply = analyze_with_ai(stats)
        alert_msg = (
            f"📊 *{symbol} ({INTERVAL} Grid Check)*\n"
            f"Price: {stats['price']} | ADX: {stats['adx']} | RSI: {stats['rsi']} | 1H: {stats['trend_1h']}\n\n"
            f"{ai_reply}"
        )
        send_whatsapp(alert_msg)
