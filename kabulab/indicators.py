"""テクニカル指標の計算（全銘柄をまとめて、銘柄ごとの時系列で計算する）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(down != 0, 100.0)


def _per_code(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c, h, l, o, v = g["close"], g["high"], g["low"], g["open"], g["volume"].astype(float)
    prev_c = c.shift(1)

    for n in (5, 25, 75):
        g[f"sma{n}"] = c.rolling(n, min_periods=n).mean()
    g["dev25"] = (c / g["sma25"] - 1) * 100
    g["dev75"] = (c / g["sma75"] - 1) * 100
    g["sma25_slope5"] = (g["sma25"] / g["sma25"].shift(5) - 1) * 100

    g["rsi14"] = _rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    g["macd"] = ema12 - ema26
    g["macd_signal"] = g["macd"].ewm(span=9, adjust=False).mean()
    g["macd_hist"] = g["macd"] - g["macd_signal"]

    mid = c.rolling(20, min_periods=20).mean()
    sd = c.rolling(20, min_periods=20).std()
    g["bb_upper"], g["bb_lower"] = mid + 2 * sd, mid - 2 * sd
    g["bb_pctb"] = (c - g["bb_lower"]) / (g["bb_upper"] - g["bb_lower"])
    g["bb_width"] = (g["bb_upper"] - g["bb_lower"]) / mid * 100

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    g["atr14"] = tr.rolling(14, min_periods=14).mean()
    g["atr_pct"] = g["atr14"] / c * 100

    g["turnover"] = c * v
    g["avg_turnover20"] = g["turnover"].rolling(20, min_periods=5).mean()
    g["avg_vol20"] = v.shift(1).rolling(20, min_periods=5).mean()
    g["vol_ratio"] = v / g["avg_vol20"].replace(0, np.nan)

    g["chg1d"] = (c / prev_c - 1) * 100
    g["chg5d"] = (c / c.shift(5) - 1) * 100
    g["chg20d"] = (c / c.shift(20) - 1) * 100
    g["gap_pct"] = (o / prev_c - 1) * 100

    g["high20_prev"] = h.shift(1).rolling(20, min_periods=10).max()
    g["low20_prev"] = l.shift(1).rolling(20, min_periods=10).min()
    g["high250_prev"] = h.shift(1).rolling(250, min_periods=120).max()
    g["low250_prev"] = l.shift(1).rolling(250, min_periods=120).min()
    g["dist_high250"] = (c / g["high250_prev"] - 1) * 100

    rng = (h - l).replace(0, np.nan)
    body_top = np.maximum(o, c)
    body_bot = np.minimum(o, c)
    g["upper_wick"] = (h - body_top) / rng
    g["lower_wick"] = (body_bot - l) / rng
    g["body"] = (c - o) / rng  # +1=大陽線、-1=大陰線

    up = (c > prev_c).astype(int)
    g["up_streak"] = up.groupby((up != up.shift()).cumsum()).cumsum() * up

    above = (g["sma5"] > g["sma25"]).astype(int)
    g["gc_5_25"] = (above.diff() == 1)
    g["dc_5_25"] = (above.diff() == -1)
    g["gc_5_25_recent"] = g["gc_5_25"].rolling(3, min_periods=1).max().astype(bool)
    g["perfect_order"] = (g["sma5"] > g["sma25"]) & (g["sma25"] > g["sma75"])
    g["days"] = np.arange(1, len(g) + 1)
    return g


def compute(prices: pd.DataFrame) -> pd.DataFrame:
    """全銘柄の指標付き時系列を返す。"""
    if prices.empty:
        return prices
    parts = [_per_code(g) for _, g in prices.groupby("code", sort=False)]
    return pd.concat(parts, ignore_index=True)


def latest(ind: pd.DataFrame) -> pd.DataFrame:
    """各銘柄の最新日の行だけを返す（最新の営業日に値がない銘柄は除く）。"""
    if ind.empty:
        return ind
    last_day = ind["date"].max()
    snap = ind.sort_values("date").groupby("code").tail(1)
    snap = snap[snap["date"] == last_day]
    return snap.reset_index(drop=True)
