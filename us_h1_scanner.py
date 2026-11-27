import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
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

# Bộ lọc chặt toàn sàn Binance Futures
MIN_TRADFI_VOL_USDT = 20_000_000    # TradFi có Volume 24h >= 20 triệu USDT
MAX_TRADFI_SYMBOLS = 120
MIN_CRYPTO_VOL_USDT = 100_000_000   # Crypto có Volume 24h >= 100 triệu USDT
MAX_CRYPTO_SYMBOLS = 60

MIN_CONFLUENCE = 3                  # Bắt buộc ít nhất 3/6 tiêu chí cùng chiều
MAX_SIGNALS_PER_REPORT = 5          # Tối đa Top 5 kèo mạnh nhất mỗi bản tin
ATR_SL_MULT = 1.5                   # SL theo 1.5x ATR(14)
RR_TP1 = 1.5                        # Mục tiêu TP1 (1.5R)
RR_TP2 = 3.0                        # Mục tiêu TP2 (3.0R)
SEND_EMPTY_REPORT = False           # Im lặng khi chạy tự động mà không có kèo

# Nguồn dự phòng (tự động chạy nếu IP Mỹ của GitHub bị Binance chặn lỗi 451)
YFINANCE_FALLBACK = [
    ("SOXL", "TradFi"), ("SOXS", "TradFi"), ("NVDA", "TradFi"), ("TSLA", "TradFi"),
    ("AAPL", "TradFi"), ("MSFT", "TradFi"), ("META", "TradFi"), ("AMZN", "TradFi"),
    ("GOOGL", "TradFi"), ("AMD", "TradFi"), ("SPY", "TradFi"), ("QQQ", "TradFi"),
    ("GC=F", "TradFi"), ("SI=F", "TradFi"),
    ("BTC-USD", "Crypto"), ("ETH-USD", "Crypto"), ("SOL-USD", "Crypto"), ("XRP-USD", "Crypto"),
]

_thread_local = threading.local()


class BinanceGeoBlockError(Exception):
    pass


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def fmt_price(p: float) -> str:
    if p >= 1000:
        return f"{p:,.1f}"
    if p >= 1:
        return f"{p:.2f}"
    if p >= 0.01:
        return f"{p:.4f}"
    return f"{p:.6f}"


def fmt_vol(v: float) -> str:
    if v >= 1e9:
        return f"${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"${v / 1e6:.0f
