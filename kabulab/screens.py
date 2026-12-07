"""スクリーニングの型。各関数は最新スナップショット（1銘柄1行）を受け取り、真偽の Series を返す。

型を足すときは SCREENS に (キー, 表示名, 説明, 関数) を追加する。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _liquid(s: pd.DataFrame) -> pd.Series:
    return s["avg_turnover20"] >= config.MIN_AVG_TURNOVER


def breakout(s: pd.DataFrame) -> pd.Series:
    """直近20日高値を出来高2倍以上で上抜け、上ヒゲは短い"""
    return (
        (s["close"] > s["high20_prev"])
        & (s["vol_ratio"] >= 2)
        & (s["upper_wick"].fillna(0) <= 0.4)
        & (s["close"] > s["sma25"])
    )


def new_high(s: pd.DataFrame) -> pd.Series:
    """52週高値を更新（高値圏での強い動き）"""
    return (s["close"] > s["high250_prev"]) & (s["vol_ratio"] >= 1.2)


def volume_surge(s: pd.DataFrame) -> pd.Series:
    """出来高が平常の3倍以上で陽線（資金流入の初動）"""
    return (s["vol_ratio"] >= 3) & (s["chg1d"] > 0) & (s["body"] > 0) & (s["upper_wick"].fillna(0) <= 0.5)


def pullback25(s: pd.DataFrame) -> pd.Series:
    """上昇トレンド中に25日線まで押して反発（押し目）"""
    near = (s["low"] <= s["sma25"] * 1.01) & (s["close"] >= s["sma25"])
    trend = (s["sma25_slope5"] > 0) & (s["close"] > s["sma75"])
    return near & trend & s["rsi14"].between(40, 65) & (s["body"] > -0.3)


def golden_cross(s: pd.DataFrame) -> pd.Series:
    """5日線が25日線を3日以内に上抜け、出来高も増加"""
    return s["gc_5_25_recent"] & (s["vol_ratio"] >= 1.5) & (s["close"] > s["sma5"])


def squeeze_break(s: pd.DataFrame) -> pd.Series:
    """ボリンジャーバンドが細った後に上に放れる"""
    return (s["bb_width"] <= 12) & (s["close"] > s["bb_upper"]) & (s["vol_ratio"] >= 1.5)


def oversold_rebound(s: pd.DataFrame) -> pd.Series:
    """売られすぎ（25日線から-10%以下、RSI30以下）から下ヒゲで反発"""
    return (s["dev25"] <= -10) & (s["rsi14"] <= 35) & (s["lower_wick"].fillna(0) >= 0.4) & (s["chg1d"] > 0)


SCREENS = [
    ("breakout", "ブレイク", "20日高値を出来高2倍以上で上抜け", breakout),
    ("new_high", "52週高値", "52週高値を更新", new_high),
    ("volume_surge", "出来高急増", "出来高3倍以上の陽線", volume_surge),
    ("pullback25", "25日線押し目", "上昇トレンド中の25日線反発", pullback25),
    ("golden_cross", "GC(5/25)", "5日線が25日線を上抜け", golden_cross),
    ("squeeze_break", "スクイーズ放れ", "BB収縮後に上放れ", squeeze_break),
    ("oversold_rebound", "売られすぎ反発", "乖離-10%以下・RSI低位から下ヒゲ反発", oversold_rebound),
]

# 注意の印（買い条件ではなく、高値掴み・過熱などの警告）
def warnings(s: pd.DataFrame) -> pd.Series:
    w = pd.Series([[] for _ in range(len(s))], index=s.index)
    rules = [
        (s["dev25"] >= 25, "25日線から+25%以上乖離（過熱）"),
        (s["rsi14"] >= 80, "RSI80以上"),
        (s["upper_wick"].fillna(0) >= 0.6, "長い上ヒゲ"),
        (s["chg5d"] >= 40, "5日で+40%以上"),
        (s["avg_turnover20"] < config.MIN_AVG_TURNOVER, "売買代金が少ない"),
        (s["days"] < 75, "上場から日が浅い（75日未満）"),
    ]
    for mask, text in rules:
        for i in s.index[mask.fillna(False)]:
            w.at[i] = w.at[i] + [text]
    return w


def apply(snapshot: pd.DataFrame) -> pd.DataFrame:
    s = snapshot.copy()
    liquid = _liquid(s)
    hits = []
    for key, label, _desc, fn in SCREENS:
        m = fn(s).fillna(False) & liquid
        s[f"scr_{key}"] = m
        hits.append(np.where(m, label, ""))
    s["screens"] = ["・".join(x for x in row if x) for row in zip(*hits)] if hits else ""
    s["n_screens"] = s[[f"scr_{k}" for k, *_ in SCREENS]].sum(axis=1)
    s["warnings"] = warnings(s).map(lambda x: "・".join(x))
    s["focus_price"] = s["close"].between(config.FOCUS_PRICE_MIN, config.FOCUS_PRICE_MAX)
    # 並べ替え用の目安点（型の数・出来高・トレンド。高すぎる過熱は減点）
    score = (
        s["n_screens"] * 10
        + np.clip(np.log2(s["vol_ratio"].clip(lower=0.1)), -2, 3) * 3
        + s["perfect_order"].astype(int) * 3
        - (s["dev25"] >= 25).astype(int) * 5
        - (s["upper_wick"].fillna(0) >= 0.6).astype(int) * 3
    )
    s["score"] = score.round(1)
    return s
