import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# ================= CẤU HÌNH =================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "6761562694").strip()

WATCHLIST = [
    "SPY", "QQQ", "DIA", "IWM",
    "ES=F", "NQ=F",
    "NVDA", "AAPL", "MSFT", "TSLA",
    "META", "AMZN", "GOOGL", "AMD"
]

MIN_CONFLUENCE = 2
ATR_SL_MULT = 1.5
RR_TP1 = 1.5
RR_TP2 = 3.0


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema34"] = df["Close"].ewm(span=34, adjust=False).mean()
    df["ema89"] = df["Close"].ewm(span=89, adjust=False).mean()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    df["high20"] = df["High"].shift(1).rolling(20).max()
    df["low20"] = df["Low"].shift(1).rolling(20).min()
    df["vol_ma20"] = df["Volume"].shift(1).rolling(20).mean()
    return df


def check_rsi_divergence(df: pd.DataFrame, pos: int, lookback: int = 20):
    window = df.iloc[pos - lookback : pos + 1]
    older = window.iloc[:-5]
    curr = df.iloc[pos]
    if older.empty:
        return False, False

    min_low_idx = older["Low"].idxmin()
    max_high_idx = older["High"].idxmax()

    bull_div = (
        curr["Low"] <= older.loc[min_low_idx, "Low"]
        and curr["rsi"] > older.loc[min_low_idx, "rsi"] + 2
        and curr["rsi"] < 45
    )
    bear_div = (
        curr["High"] >= older.loc[max_high_idx, "High"]
        and curr["rsi"] < older.loc[max_high_idx, "rsi"] - 2
        and curr["rsi"] > 55
    )
    return bull_div, bear_div


def analyze_ticker(symbol: str):
    df = yf.Ticker(symbol).history(period="60d", interval="1h", prepost=False)
    if df.empty or len(df) < 210:
        return None

    df = add_indicators(df)
    now_tz = pd.Timestamp.now(tz=df.index.tz)
    pos = len(df) - 2 if (now_tz - df.index[-1]) < pd.Timedelta(minutes=58) else len(df) - 1

    curr = df.iloc[pos]
    prev = df.iloc[pos - 1]
    atr = curr["atr"]
    if pd.isna(atr) or atr == 0:
        return None

    long_reasons, short_reasons = [], []

    # 1. EMA
    ema_cross_up = (
        (prev["ema34"] <= prev["ema89"] and curr["ema34"] > curr["ema89"])
        or (prev["ema50"] <= prev["ema200"] and curr["ema50"] > curr["ema200"])
    )
    ema_pullback_up = (
        curr["ema34"] > curr["ema89"]
        and curr["Low"] <= curr["ema34"] + 0.25 * atr
        and curr["Close"] > curr["ema34"]
        and curr["Close"] > curr["Open"]
    )
    if ema_cross_up:
        long_reasons.append("EMA cắt lên (34/89 hoặc 50/200)")
    elif ema_pullback_up:
        long_reasons.append("Pullback bật lên từ EMA34")

    ema_cross_dn = (
        (prev["ema34"] >= prev["ema89"] and curr["ema34"] < curr["ema89"])
        or (prev["ema50"] >= prev["ema200"] and curr["ema50"] < curr["ema200"])
    )
    ema_pullback_dn = (
        curr["ema34"] < curr["ema89"]
        and curr["High"] >= curr["ema34"] - 0.25 * atr
        and curr["Close"] < curr["ema34"]
        and curr["Close"] < curr["Open"]
    )
    if ema_cross_dn:
        short_reasons.append("EMA cắt xuống (34/89 hoặc 50/200)")
    elif ema_pullback_dn:
        short_reasons.append("Pullback bị từ chối tại EMA34")

    # 2. RSI & Phân kỳ
    bull_div, bear_div = check_rsi_divergence(df, pos)
    if bull_div:
        long_reasons.append(f"Phân kỳ dương RSI ({curr['rsi']:.1f})")
    elif curr["rsi"] <= 30 or (prev["rsi"] < 30 and curr["rsi"] >= 30):
        long_reasons.append(f"RSI vùng quá bán ({curr['rsi']:.1f})")

    if bear_div:
        short_reasons.append(f"Phân kỳ âm RSI ({curr['rsi']:.1f})")
    elif curr["rsi"] >= 70 or (prev["rsi"] > 70 and curr["rsi"] <= 70):
        short_reasons.append(f"RSI vùng quá mua ({curr['rsi']:.1f})")

    # 3. MACD
    if (prev["macd"] <= prev["macd_signal"] and curr["macd"] > curr["macd_signal"]) or (
        prev["macd_hist"] <= 0 and curr["macd_hist"] > 0
    ):
        long_reasons.append("MACD cắt lên / Histogram chuyển dương")

    if (prev["macd"] >= prev["macd_signal"] and curr["macd"] < curr["macd_signal"]) or (
        prev["macd_hist"] >= 0 and curr["macd_hist"] < 0
    ):
        short_reasons.append("MACD cắt xuống / Histogram chuyển âm")

    # 4. Breakout + Volume
    vol_spike = (curr["vol_ma20"] > 0) and (curr["Volume"] > 1.5 * curr["vol_ma20"])
    if curr["Close"] > curr["high20"] and vol_spike:
        long_reasons.append(f"Breakout đỉnh H1 kèm Volume x{curr['Volume']/curr['vol_ma20']:.1f}")
    if curr["Close"] < curr["low20"] and vol_spike:
        short_reasons.append(f"Breakdown đáy H1 kèm Volume x{curr['Volume']/curr['vol_ma20']:.1f}")

    # 5. Liquidity Sweep
    if curr["Low"] < curr["low20"] and curr["Close"] > curr["low20"]:
        long_reasons.append("Liquidity Sweep (quét đáy rút chân)")
    if curr["High"] > curr["high20"] and curr["Close"] < curr["high20"]:
        short_reasons.append("Liquidity Sweep (quét đỉnh rút râu)")

    # 6. Pinbar / Engulfing tại vùng cản
    body = abs(curr["Close"] - curr["Open"])
    candle_range = curr["High"] - curr["Low"]
    upper_wick = curr["High"] - max(curr["Open"], curr["Close"])
    lower_wick = min(curr["Open"], curr["Close"]) - curr["Low"]

    near_support = any(
        abs(curr["Low"] - lvl) <= 0.5 * atr
        for lvl in [curr["low20"], curr["ema34"], curr["ema89"], curr["ema200"]]
    )
    near_resistance = any(
        abs(curr["High"] - lvl) <= 0.5 * atr
        for lvl in [curr["high20"], curr["ema34"], curr["ema89"], curr["ema200"]]
    )

    if candle_range > 0:
        bull_pinbar = lower_wick >= 2 * max(body, 1e-6) and upper_wick <= 0.3 * candle_range
        bull_engulf = (
            prev["Close"] < prev["Open"]
            and curr["Close"] > curr["Open"]
            and curr["Open"] <= prev["Close"]
            and curr["Close"] >= prev["Open"]
        )
        if near_support and (bull_pinbar or bull_engulf):
            pat = "Pinbar tăng" if bull_pinbar else "Bullish Engulfing"
            long_reasons.append(f"Nến {pat} tại vùng hỗ trợ")

        bear_pinbar = upper_wick >= 2 * max(body, 1e-6) and lower_wick <= 0.3 * candle_range
        bear_engulf = (
            prev["Close"] > prev["Open"]
            and curr["Close"] < curr["Open"]
            and curr["Open"] >= prev["Close"]
            and curr["Close"] <= prev["Open"]
        )
        if near_resistance and (bear_pinbar or bear_engulf):
            pat = "Pinbar giảm" if bear_pinbar else "Bearish Engulfing"
            short_reasons.append(f"Nến {pat} tại vùng kháng cự")

    if len(long_reasons) >= MIN_CONFLUENCE and len(long_reasons) > len(short_reasons):
        direction, reasons = "LONG", long_reasons
    elif len(short_reasons) >= MIN_CONFLUENCE and len(short_reasons) > len(long_reasons):
        direction, reasons = "SHORT", short_reasons
    else:
        return None

    entry = curr["Close"]
    risk = ATR_SL_MULT * atr
    if direction == "LONG":
        sl, tp1, tp2 = entry - risk, entry + risk * RR_TP1, entry + risk * RR_TP2
    else:
        sl, tp1, tp2 = entry + risk, entry - risk * RR_TP1, entry - risk * RR_TP2

    return {
        "symbol": symbol,
        "time": df.index[pos].strftime("%Y-%m-%d %H:%M %Z"),
        "direction": direction,
        "score": len(reasons),
        "reasons": reasons,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "atr": atr,
    }


def send_telegram(message: str):
    if not TELEGRAM_TOKEN:
        raise ValueError("Chưa cấu hình TELEGRAM_TOKEN trong GitHub Secrets.")
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def run_scanner():
    signals = []
    for sym in WATCHLIST:
        try:
            res = analyze_ticker(sym)
            if res:
                signals.append(res)
        except Exception as e:
            print(f"Lỗi khi quét {sym}: {e}")

    if not signals:
        print("Chưa có mã nào đạt đủ điểm hợp lưu trong nến H1 gần nhất.")
        return

    for s in signals:
        icon = "🟢" if s["direction"] == "LONG" else "🔴"
        reasons_text = "\n".join(f"• {r}" for r in s["reasons"])
        msg = (
            f"{icon} <b>{s['direction']} | {s['symbol']} (H1)</b>\n"
            f"📊 Hợp lưu: <b>{s['score']}/6 tiêu chí</b> | ATR(14): {s['atr']:.2f}\n"
            f"🕒 Nến đóng: {s['time']}\n\n"
            f"<b>Tín hiệu kích hoạt:</b>\n{reasons_text}\n\n"
            f"🎯 <b>Kế hoạch tham khảo:</b>\n"
            f"• Entry: <code>{s['entry']:.2f}</code>\n"
            f"• SL (1.5x ATR): <code>{s['sl']:.2f}</code>\n"
            f"• TP1 (1.5R): <code>{s['tp1']:.2f}</code>\n"
            f"• TP2 (3.0R): <code>{s['tp2']:.2f}</code>"
        )
        send_telegram(msg)
        print(f"Đã gửi tín hiệu {s['direction']} cho {s['symbol']}")


if __name__ == "__main__":
    run_scanner()
