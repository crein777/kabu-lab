"""株価（日足）の取得と保存。

保存形式は 1 つの Parquet（列: date, code, open, high, low, close, volume）。
終値は分割調整済み・配当未調整（証券会社のチャートと同じ見え方）。
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .universe import to_ticker

log = logging.getLogger(__name__)

COLUMNS = ["date", "code", "open", "high", "low", "close", "volume"]


def load_store(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        return df[COLUMNS]
    return pd.DataFrame(columns=COLUMNS)


def save_store(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(date.today() - timedelta(days=config.HISTORY_DAYS))
    df = df[df["date"] >= cutoff].sort_values(["code", "date"])
    df = df.astype({"open": "float32", "high": "float32", "low": "float32", "close": "float32"})
    df["volume"] = df["volume"].astype("int64")
    df.to_parquet(path, index=False, compression="zstd")


def _download_chunk(tickers: list[str], start: date, threads: bool | int = 8) -> pd.DataFrame:
    import yfinance as yf

    try:
        yf.set_tz_cache_location("/tmp/py-yfinance-cache")
    except Exception:  # noqa: BLE001
        pass
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            raw = yf.download(
                tickers,
                start=start.isoformat(),
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                threads=threads,
                progress=False,
            )
            log.info("  %d 銘柄要求 → 受信 %s", len(tickers), getattr(raw, "shape", None))
            return _tidy(raw, tickers)
        except Exception as e:  # noqa: BLE001
            wait = 10 * attempt
            log.warning("取得失敗（%d/%d回目）: %s。%d秒待って再試行", attempt, config.MAX_RETRIES, e, wait)
            time.sleep(wait)
    return pd.DataFrame(columns=COLUMNS)


def _tidy(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    frames = []
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t not in level0:
                continue
            sub = raw[t]
            frames.append(_one(sub, t))
    else:  # 1 銘柄だけのとき
        frames.append(_one(raw, tickers[0]))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def _one(sub: pd.DataFrame, ticker: str) -> pd.DataFrame:
    sub = sub.rename(columns=str.lower)
    need = ["open", "high", "low", "close", "volume"]
    if not set(need) <= set(sub.columns):
        return pd.DataFrame(columns=COLUMNS)
    sub = sub[need].dropna(subset=["close"])
    sub = sub[sub["volume"].fillna(0) >= 0]
    if sub.empty:
        return pd.DataFrame(columns=COLUMNS)
    out = sub.reset_index().rename(columns={"Date": "date", "index": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["code"] = ticker.removesuffix(".T")
    out["volume"] = out["volume"].fillna(0)
    return out[COLUMNS]


def update_prices(store: pd.DataFrame, codes: list[str], full: bool = False) -> tuple[pd.DataFrame, dict]:
    """保存済みの株価に新しい日足を足す。分割などで過去値がずれた銘柄は全期間を取り直す。"""
    today = date.today()
    stats = {"requested": len(codes), "fetched": 0, "failed": [], "refetched_full": []}
    have = set(store["code"].unique()) if not store.empty else set()
    last_date = store["date"].max().date() if not store.empty else None

    new_codes = [c for c in codes if full or c not in have or last_date is None]
    old_codes = [c for c in codes if c not in new_codes]

    full_start = today - timedelta(days=config.HISTORY_DAYS)
    inc_start = (last_date - timedelta(days=config.REFETCH_OVERLAP_DAYS)) if last_date else full_start

    fetched = []
    for label, group, start in (("新規・全期間", new_codes, full_start), ("差分", old_codes, inc_start)):
        if not group:
            continue
        log.info("%s: %d 銘柄を %s から取得", label, len(group), start)
        for i in range(0, len(group), config.CHUNK_SIZE):
            chunk = group[i : i + config.CHUNK_SIZE]
            df = _download_chunk([to_ticker(c) for c in chunk], start)
            got = set(df["code"].unique()) if not df.empty else set()
            stats["failed"].extend(sorted(set(chunk) - got))
            fetched.append(df)
            time.sleep(config.CHUNK_SLEEP)

    # 取りこぼした銘柄を、並列なしでもう一度だけ取る
    if stats["failed"]:
        retry = stats["failed"]
        log.info("取りこぼし %d 銘柄を再取得", len(retry))
        stats["failed"] = []
        for i in range(0, len(retry), 20):
            chunk = retry[i : i + 20]
            start = inc_start if chunk[0] in old_codes else full_start
            df = _download_chunk([to_ticker(c) for c in chunk], start, threads=False)
            got = set(df["code"].unique()) if not df.empty else set()
            stats["failed"].extend(sorted(set(chunk) - got))
            fetched.append(df)
            time.sleep(config.CHUNK_SLEEP)

    new = pd.concat([f for f in fetched if not f.empty], ignore_index=True) if fetched else pd.DataFrame(columns=COLUMNS)
    if new.empty:
        log.error("株価を1件も取得できませんでした（失敗 %d 銘柄）", len(stats["failed"]))
        return store, stats
    new["date"] = pd.to_datetime(new["date"])
    stats["fetched"] = int(new["code"].nunique())

    # 分割・訂正の検出：重なった期間で終値がずれていたら、その銘柄は全期間を取り直す
    if not store.empty and not full:
        overlap = new.merge(store, on=["code", "date"], suffixes=("", "_old"))
        if not overlap.empty:
            diff = (overlap["close"] - overlap["close_old"]).abs() / overlap["close_old"].replace(0, np.nan)
            changed = sorted(overlap.loc[diff > config.ADJUSTMENT_TOLERANCE, "code"].unique())
            if changed:
                log.info("過去の株価がずれた銘柄（分割など）: %s。全期間を取り直します", changed)
                redo = []
                for i in range(0, len(changed), config.CHUNK_SIZE):
                    chunk = changed[i : i + config.CHUNK_SIZE]
                    redo.append(_download_chunk([to_ticker(c) for c in chunk], full_start))
                    time.sleep(config.CHUNK_SLEEP)
                redo_df = pd.concat(redo, ignore_index=True)
                got = set(redo_df["code"].unique())
                store = store[~store["code"].isin(got)]
                new = pd.concat([new[~new["code"].isin(got)], redo_df], ignore_index=True)
                stats["refetched_full"] = sorted(got)

    merged = pd.concat([store, new], ignore_index=True) if not store.empty else new
    merged["date"] = pd.to_datetime(merged["date"])
    for c in ["open", "high", "low", "close", "volume"]:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged = merged.dropna(subset=["close"]).drop_duplicates(["code", "date"], keep="last")
    return merged[COLUMNS], stats
