import os
import time
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# ================= CẤU HÌNH =================
VN_TZ = timezone(timedelta(hours=7))

TELEGRAM_TOKEN = (os.getenv("TELEGRAM_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "6761562694").strip()
BINANCE_BASE_URL = (os.getenv("BINANCE_BASE_URL") or "https://fapi.binance.com").strip().rstrip("/")
EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "workflow_dispatch")

# Danh sách mã Futures trên Binance (TradFi/Cổ phiếu Mỹ + Kim loại + Crypto)
BINANCE_WATCHLIST = [
MIN_TRADFI_VOL_USDT = 20_000_000    # Nâng từ 5M lên 20M: chỉ lấy mã TradFi dòng tiền lớn
MAX_TRADFI_SYMBOLS = 120
MIN_CRYPTO_VOL_USDT = 100_000_000   # Nâng từ 30M lên 100M: chỉ lấy Top Crypto thanh khoản dày
MAX_CRYPTO_SYMBOLS = 60

MIN_CONFLUENCE = 3                  # Nâng từ 2 lên 3: bắt buộc ít nhất 3/6 tiêu chí cùng chiều
MAX_SIGNALS_PER_REPORT = 5          # Chỉ lấy tối đa Top 5 kèo chất nhất mỗi giờ
ATR_SL_MULT = 1.5
RR_TP1 = 1.5
RR_TP2 = 3.0
SEND_EMPTY_REPORT = False           # Tắt báo tự động lúc không có kèo
MIN_CONFLUENCE = 2       # Số tiêu chí hợp lưu tối thiểu (2 hoặc 3)
ATR_SL_MULT = 1.5        # Khoảng cách SL theo bội số ATR(14)
RR_TP1 = 1.5             # Mục tiêu TP1 (1.5R)
RR_TP2 = 3.0             # Mục tiêu TP2 (3.0R)
SEND_EMPTY_REPORT = True # True: mỗi giờ luôn báo 1 dòng kể cả khi chưa có kèo; False: chỉ báo khi có kèo


class BinanceGeoBlockError(Exception):
    pass


def fmt_price(p: float) -> str:
    if p >= 1000:
        return f"{p:,.1f}"
    if p >= 1:
        return f"{p:.2f}"
    if p >= 0.01:
        return f"{p:.4f}"
    return f"{p:.6f}"


# ================= LẤY DỮ LIỆU NẾN (GIỜ VN) =================
def fetch_binance_klines(symbol: str, interval: str, limit: int = 250) -> pd.DataFrame | None:
    url = f"{BINANCE_BASE_URL}/fapi/v1/klines"
    resp = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=15)

    if resp.status_code == 451:
        raise BinanceGeoBlockError("Binance chặn IP máy chủ GitHub tại Mỹ (HTTP 451).")
    if resp.status_code == 400:
        print(f"Bỏ qua {symbol} ({interval}): mã không tồn tại trên Binance Futures.")
        return None
    resp.raise_for_status()

    raw = resp.json()
    if not raw or len(raw) < 100:
        return None

    # Bỏ nến cuối nếu chưa đóng cửa hoàn toàn
    now_ms = int(time.time() * 1000)
    if int(raw[-1][6]) > now_ms:
        raw = raw[:-1]

    df = pd.DataFrame(raw, columns=[
        "open_time", "Open", "High", "Low", "Close", "Volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)

    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert(VN_TZ)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_yfinance_klines(symbol: str, interval: str) -> pd.DataFrame | None:
    period = "60d" if interval == "1h" else "180d"
    df = yf.Ticker(symbol).history(period=period, interval="1h", prepost=True)
    if df.empty:
        return None

    df = df[~df.index.duplicated(keep="last")]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(VN_TZ)
    else:
        df.index = df.index.tz_convert(VN_TZ)

    if interval == "4h":
        df = df.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

    now_vn = pd.Timestamp.now(tz=VN_TZ)
    min_age = pd.Timedelta(minutes=58 if interval == "1h" else 238)
    if len(df) > 1 and (now_vn - df.index[-1]) < min_age:
        df = df.iloc[:-1]

    return df if len(df) >= 95 else None


# ================= CHỈ BÁO & PHÂN TÍCH 6 TIÊU CHÍ =================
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
        (df["Low"] - prev_close).abs(),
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


def analyze_df(df: pd.DataFrame, symbol: str, tf_label: str):
    if df is None or len(df) < 95:
        return None

    pos = len(df) - 1
    tf_hours = 1 if tf_label == "H1" else 4
    close_dt = df.index[pos] + pd.Timedelta(hours=tf_hours)

    # Khi chạy tự động mỗi giờ, bỏ qua nến cũ (ví dụ thị trường đóng cửa nghỉ lễ/cuối tuần) để không báo lặp
    if EVENT_NAME == "schedule":
        max_stale = pd.Timedelta(hours=2 if tf_label == "H1" else 5)
        if (pd.Timestamp.now(tz=VN_TZ) - close_dt) > max_stale:
            return None

    df = add_indicators(df)
    curr = df.iloc[pos]
    prev = df.iloc[pos - 1]
    atr = curr["atr"]
    if pd.isna(atr) or atr == 0:
        return None

    long_reasons, short_reasons = [], []
    has_ema200 = len(df) >= 200

    # 1. EMA (34/89 & 50/200)
    ema_cross_up = (prev["ema34"] <= prev["ema89"] and curr["ema34"] > curr["ema89"]) or (
        has_ema200 and prev["ema50"] <= prev["ema200"] and curr["ema50"] > curr["ema200"]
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

    ema_cross_dn = (prev["ema34"] >= prev["ema89"] and curr["ema34"] < curr["ema89"]) or (
        has_ema200 and prev["ema50"] >= prev["ema200"] and curr["ema50"] < curr["ema200"]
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
        long_reasons.append(f"RSI quá bán ({curr['rsi']:.1f})")

    if bear_div:
        short_reasons.append(f"Phân kỳ âm RSI ({curr['rsi']:.1f})")
    elif curr["rsi"] >= 70 or (prev["rsi"] > 70 and curr["rsi"] <= 70):
        short_reasons.append(f"RSI quá mua ({curr['rsi']:.1f})")

    # 3. MACD
    if (prev["macd"] <= prev["macd_signal"] and curr["macd"] > curr["macd_signal"]) or (
        prev["macd_hist"] <= 0 and curr["macd_hist"] > 0
    ):
        long_reasons.append("MACD cắt lên / Histogram dương")

    if (prev["macd"] >= prev["macd_signal"] and curr["macd"] < curr["macd_signal"]) or (
        prev["macd_hist"] >= 0 and curr["macd_hist"] < 0
    ):
        short_reasons.append("MACD cắt xuống / Histogram âm")

    # 4. Breakout + Volume đột biến
    vol_spike = pd.notna(curr["vol_ma20"]) and curr["vol_ma20"] > 0 and curr["Volume"] > 1.5 * curr["vol_ma20"]
    if curr["Close"] > curr["high20"] and vol_spike:
        long_reasons.append(f"Breakout đỉnh {tf_label} + Vol x{curr['Volume'] / curr['vol_ma20']:.1f}")
    if curr["Close"] < curr["low20"] and vol_spike:
        short_reasons.append(f"Breakdown đáy {tf_label} + Vol x{curr['Volume'] / curr['vol_ma20']:.1f}")

    # 5. Quét râu thanh khoản (Liquidity Sweep)
    if curr["Low"] < curr["low20"] and curr["Close"] > curr["low20"]:
        long_reasons.append("Liquidity Sweep (quét đáy rút chân)")
    if curr["High"] > curr["high20"] and curr["Close"] < curr["high20"]:
        short_reasons.append("Liquidity Sweep (quét đỉnh rút râu)")

    # 6. Pinbar / Engulfing tại vùng cản
    body = abs(curr["Close"] - curr["Open"])
    candle_range = curr["High"] - curr["Low"]
    upper_wick = curr["High"] - max(curr["Open"], curr["Close"])
    lower_wick = min(curr["Open"], curr["Close"]) - curr["Low"]

    sup_levels = [curr["low20"], curr["ema34"], curr["ema89"]] + ([curr["ema200"]] if has_ema200 else [])
    res_levels = [curr["high20"], curr["ema34"], curr["ema89"]] + ([curr["ema200"]] if has_ema200 else [])
    near_support = any(abs(curr["Low"] - lvl) <= 0.5 * atr for lvl in sup_levels)
    near_resistance = any(abs(curr["High"] - lvl) <= 0.5 * atr for lvl in res_levels)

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
            long_reasons.append(f"{pat} tại hỗ trợ")

        bear_pinbar = upper_wick >= 2 * max(body, 1e-6) and lower_wick <= 0.3 * candle_range
        bear_engulf = (
            prev["Close"] > prev["Open"]
            and curr["Close"] < curr["Open"]
            and curr["Open"] >= prev["Close"]
            and curr["Close"] <= prev["Open"]
        )
        if near_resistance and (bear_pinbar or bear_engulf):
            pat = "Pinbar giảm" if bear_pinbar else "Bearish Engulfing"
            short_reasons.append(f"{pat} tại kháng cự")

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
        "tf": tf_label,
        "close_time": close_dt.strftime("%d/%m %H:%M VN"),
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

    # Tự động chia nhỏ nếu bản tin vượt quá giới hạn 4096 ký tự của Telegram
    chunks = []
    while len(message) > 3900:
        cut = message.rfind("\n\n", 0, 3900)
        if cut == -1:
            cut = 3900
        chunks.append(message[:cut])
        message = message[cut:].lstrip()
    chunks.append(message)

    for chunk in chunks:
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML"}
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()


def run_scanner():
    now_vn = datetime.now(VN_TZ)
    now_str = now_vn.strftime("%H:%M %d/%m/%Y (Giờ VN)")

    # Tự động quét H1 mỗi giờ; quét thêm H4 đúng giờ đóng nến H4 Binance (03, 07, 11, 15, 19, 23h VN)
    utc_hour = datetime.now(timezone.utc).hour
    intervals = [("1h", "H1")]
    if EVENT_NAME != "schedule" or utc_hour % 4 == 0:
        intervals.append(("4h", "H4"))

    tf_str = " + ".join(tf for _, tf in intervals)
    signals = []
    use_fallback = False

    # 1. Ưu tiên lấy dữ liệu trực tiếp Binance Futures
    for interval, tf_label in intervals:
        if use_fallback:
            break
        for sym in BINANCE_WATCHLIST:
            try:
                df = fetch_binance_klines(sym, interval)
                res = analyze_df(df, sym, tf_label)
                if res:
                    signals.append(res)
            except BinanceGeoBlockError as e:
                print(f"⚠️ {e} -> Tự chuyển sang Yahoo Finance.")
                use_fallback = True
                break
            except Exception as e:
                print(f"Lỗi quét Binance {sym} ({tf_label}): {e}")

    # 2. Tự chuyển Yahoo Finance nếu IP Mỹ của GitHub bị Binance chặn 451
    if use_fallback:
        signals.clear()
        for interval, tf_label in intervals:
            for sym in YFINANCE_FALLBACK:
                try:
                    df = fetch_yfinance_klines(sym, interval)
                    res = analyze_df(df, sym, tf_label)
                    if res:
                        signals.append(res)
                except Exception as e:
                    print(f"Lỗi quét Yahoo {sym} ({tf_label}): {e}")

    source_label = "Yahoo Fallback (IP Mỹ bị Binance chặn 451)" if use_fallback else "Binance Futures"

    if not signals:
        print(f"[{now_str}] Chưa có mã đạt chuẩn ({tf_str} | {source_label}).")
        if SEND_EMPTY_REPORT or EVENT_NAME != "schedule":
            send_telegram(
                f"🕒 <b>{now_str}</b>\n"
                f"📡 Đã quét <b>{tf_str}</b> ({source_label}) — chưa có mã nào đạt từ {MIN_CONFLUENCE}/6 tiêu chí."
            )
        return

    # Ưu tiên xếp kèo H4 và điểm hợp lưu cao lên đầu, gom gọn vào 1 tin nhắn duy nhất
    signals.sort(key=lambda x: (x["tf"] == "H4", x["score"]), reverse=True)

    header = (
        f"🕒 <b>BẢN TIN QUÉT KÈO | {now_str}</b>\n"
        f"📡 Khung: <b>{tf_str}</b> | Nguồn: <b>{source_label}</b>\n"
        f"🔎 Tìm thấy <b>{len(signals)} kèo</b> đạt chuẩn\n"
        f"━━━━━━━━━━━━━━━━━━"
    )

    blocks = [header]
    for s in signals:
        icon = "🟢" if s["direction"] == "LONG" else "🔴"
        tf_badge = "🔥 H4" if s["tf"] == "H4" else "H1"
        reasons_text = "\n".join(f"• {r}" for r in s["reasons"])
        blocks.append(
            f"{icon} <b>{s['direction']} | {s['symbol']} ({tf_badge})</b> — {s['score']}/6 tiêu chí\n"
            f"⏱ Nến đóng: {s['close_time']} | ATR: {fmt_price(s['atr'])}\n"
            f"{reasons_text}\n"
            f"🎯 Entry: <code>{fmt_price(s['entry'])}</code> | SL: <code>{fmt_price(s['sl'])}</code>\n"
            f"💰 TP1: <code>{fmt_price(s['tp1'])}</code> | TP2: <code>{fmt_price(s['tp2'])}</code>"
        )

    send_telegram("\n\n".join(blocks))
    print(f"[{now_str}] Đã gửi bản tin tổng hợp gồm {len(signals)} kèo.")


if __name__ == "__main__":
    run_scanner()
