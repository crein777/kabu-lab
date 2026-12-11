"""朝の判定の答え合わせ。

朝の分析（Claude）が journal/judgments/YYYY-MM-DD.csv に判定を保存し、ここで成績を計算する。

判定ファイルの列:
    date, code, name, judgment（買い候補/様子見/見送り、値下がり銘柄は反発候補/反発様子見/反発見送り）, price（判定時の株価）, stop（損切りの目安）

計算する項目（1判定1行）:
    - 5分足（yfinance は直近約60日まで）：エントリー時刻以降の高値・安値・終値、
      損切りの目安に届いたか（届いた時刻）、最大の含み益・含み損
    - 日足（蓄積した prices.parquet）：翌営業日・3営業日後・5営業日後の終値での騰落率
    - 当日の終値は日足（大引けの板寄せを含む）を使う。5分足の最後の足（15:20〜15:25）は
      大引けを含まないため、日足が取れないときだけの代わりにする

引け後の振り返り用に、あわせて次も出す（REVIEW.md の先頭）:
    - 指数：日経平均（^N225）と、TOPIX・東証グロース250は連動ETF（1306・2516）の騰落率。
      Yahoo の無料データには TOPIX とグロース250の指数そのものが無いため、終値の水準は出さない
    - 指定銘柄（--codes）の当日の四本値・前日比と、高値・安値を付けた時刻

使い方:
    python -m kabulab.review --journal journal --store data --out out [--codes 4375,6535]
"""
from __future__ import annotations

import argparse
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import prices
from .universe import to_ticker

log = logging.getLogger("kabulab.review")

ENTRY_TIME = "09:40"          # 判定を出す時刻。これ以降の値動きで答え合わせする
INTRADAY_MAX_AGE_DAYS = 55    # yfinance の5分足が取れる範囲（約60日）より少し短く
JUDGMENTS = ["買い候補", "様子見", "見送り", "反発候補", "反発様子見", "反発見送り"]
HORIZONS = (1, 3, 5)

# Yahoo の東証のデータは約20分遅れ。この時刻より前に取った当日の値は大引け前の暫定値
FINAL_AFTER = "15:50"
# 引け後の振り返りで使う指数。TOPIX・グロース250は Yahoo に指数が無いので連動ETFの騰落率で代える
INDEXES = [
    ("日経平均", "^N225", "指数"),
    ("TOPIX", "1306.T", "連動ETF 1306 の騰落率"),
    ("東証グロース250", "2516.T", "連動ETF 2516 の騰落率"),
]
QUOTE_COLS = ["code", "open", "high", "low", "close", "prev_close", "chg", "high_time", "low_time", "close_src"]
CODE_RE = re.compile(r"^[0-9][0-9A-Z]{3}$")

INTRADAY_COLS = ["high_after", "low_after", "close_day", "stop_hit", "stop_hit_time",
                 "ret_close", "mfe", "mae"]
FWD_COLS = [f"ret_{h}d" for h in HORIZONS]
OUT_COLS = ["date", "code", "name", "judgment", "price", "stop"] + INTRADAY_COLS + FWD_COLS


def load_judgments(journal: Path) -> pd.DataFrame:
    files = sorted((journal / "judgments").glob("*.csv"))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, dtype={"code": str})
        except Exception as e:  # noqa: BLE001
            log.warning("読めない判定ファイル %s: %s", f.name, e)
            continue
        if "date" not in df:
            df["date"] = f.stem
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["date", "code", "name", "judgment", "price", "stop"])
    j = pd.concat(frames, ignore_index=True)
    j["code"] = j["code"].astype(str).str.strip().str.upper()
    j["date"] = pd.to_datetime(j["date"]).dt.date.astype(str)
    for c in ("price", "stop"):
        j[c] = pd.to_numeric(j.get(c), errors="coerce")
    j["judgment"] = j["judgment"].astype(str).str.strip()
    return j.drop_duplicates(["date", "code"], keep="last").reset_index(drop=True)


def fetch_intraday(codes: list[str], start: date, end: date) -> pd.DataFrame:
    """5分足（列: ts, code, high, low, close）。ts は日本時間（タイムゾーンなし）。"""
    import yfinance as yf

    try:
        yf.set_tz_cache_location("/tmp/py-yfinance-cache-review")
    except Exception:  # noqa: BLE001
        pass
    tickers = [c if c.startswith("^") else to_ticker(c) for c in codes]
    raw = yf.download(tickers, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                      interval="5m", group_by="ticker", auto_adjust=False, progress=False, threads=4)
    return tidy_intraday(raw, tickers)


def tidy_intraday(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    cols = ["ts", "code", "high", "low", "close"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    frames = []
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in set(raw.columns.get_level_values(0)):
                continue
            sub = raw[t]
        else:
            sub = raw
        sub = sub.rename(columns=str.lower)
        if not {"high", "low", "close"} <= set(sub.columns):
            continue
        sub = sub[["high", "low", "close"]].dropna()
        if sub.empty:
            continue
        idx = pd.DatetimeIndex(sub.index)
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Tokyo").tz_localize(None)
        out = sub.reset_index(drop=True)
        out["ts"] = idx
        out["code"] = t.removesuffix(".T")
        frames.append(out[cols])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def parse_codes(text: str | None) -> list[str]:
    """「4375, 6535」のような指定を銘柄コードの一覧に。形の合わないものは捨てる。"""
    out = []
    for c in re.split(r"[,\s]+", (text or "").strip().upper()):
        c = c.removesuffix(".T")
        if CODE_RE.match(c) and c not in out:
            out.append(c)
    return out


def fetch_daily(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """日足（列: ticker, date, open, high, low, close）。指数（^N225）やETFもそのまま渡せる。"""
    import yfinance as yf

    try:
        yf.set_tz_cache_location("/tmp/py-yfinance-cache-review")
    except Exception:  # noqa: BLE001
        pass
    raw = yf.download(tickers, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                      interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=4)
    return tidy_daily(raw, tickers)


def tidy_daily(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    cols = ["ticker", "date", "open", "high", "low", "close"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    frames = []
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in set(raw.columns.get_level_values(0)):
                continue
            sub = raw[t]
        else:
            sub = raw
        sub = sub.rename(columns=str.lower)
        if not {"open", "high", "low", "close"} <= set(sub.columns):
            continue
        sub = sub[["open", "high", "low", "close"]].dropna(how="all")
        if sub.empty:
            continue
        idx = pd.DatetimeIndex(sub.index)
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Tokyo").tz_localize(None)
        out = sub.reset_index(drop=True)
        out["date"] = idx.strftime("%Y-%m-%d")
        out["ticker"] = t
        frames.append(out[cols])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def day_quote(ticker: str, day: str, daily: pd.DataFrame, bars: pd.DataFrame | None = None) -> dict | None:
    """その日の四本値と前日比。終値は日足を使い、日足が欠けたときだけ5分足の最後の値で代える。"""
    d = daily[daily["ticker"] == ticker].sort_values("date") if not daily.empty else daily
    today = d[d["date"] == day] if not d.empty else d
    b = None
    if bars is not None and not bars.empty:
        code = ticker.removesuffix(".T")
        b = bars[(bars["code"] == code) & (bars["ts"].dt.date.astype(str) == day)].sort_values("ts")
        if b.empty:
            b = None
    if today.empty and b is None:
        return None
    row = today.iloc[0] if not today.empty else None
    o = row["open"] if row is not None else np.nan
    h = row["high"] if row is not None else np.nan
    lo = row["low"] if row is not None else np.nan
    c = row["close"] if row is not None else np.nan
    src = "日足"
    if b is not None:
        h = b["high"].max() if pd.isna(h) else h
        lo = b["low"].min() if pd.isna(lo) else lo
        if pd.isna(c):
            c, src = b["close"].iloc[-1], f"5分足 {b['ts'].iloc[-1]:%H:%M}"
    prev = d[d["date"] < day]["close"].dropna() if not d.empty else pd.Series(dtype=float)
    pc = prev.iloc[-1] if len(prev) else np.nan
    ht = lt = None
    if b is not None:
        hm = b["ts"].dt.strftime("%H:%M")
        ht = hm[b["high"] >= b["high"].max()].iloc[0]
        lt = hm[b["low"] <= b["low"].min()].iloc[0]
    return {"open": o, "high": h, "low": lo, "close": c, "prev_close": pc,
            "chg": (c / pc - 1) * 100 if pd.notna(c) and pd.notna(pc) and pc else np.nan,
            "high_time": ht, "low_time": lt, "close_src": src if pd.notna(c) else ""}


def quotes(codes: list[str], day: str, daily: pd.DataFrame, bars: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for c in codes:
        q = day_quote(c + ".T", day, daily, bars)
        rows.append({"code": c, **(q or {})})
    out = pd.DataFrame(rows)
    for col in QUOTE_COLS:
        if col not in out:
            out[col] = np.nan
    return out[QUOTE_COLS]


def market(day: str, daily: pd.DataFrame, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for name, ticker, how in INDEXES:
        q = day_quote(ticker, day, daily, bars) or {}
        rows.append({"name": name, "ticker": ticker, "how": how,
                     "close": q.get("close", np.nan), "chg": q.get("chg", np.nan),
                     "close_src": q.get("close_src", "")})
    return pd.DataFrame(rows)


def use_daily_close(intra: pd.DataFrame, j: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """判定の当日終値を日足（大引け込み）に置き換え、終値までの騰落率を計算し直す。"""
    if intra.empty or daily.empty:
        return intra
    d = daily.assign(code=daily["ticker"].str.removesuffix(".T"))[["code", "date", "close"]]
    d = d.dropna(subset=["close"]).rename(columns={"close": "_dc"})
    m = intra.merge(d, on=["date", "code"], how="left").merge(j[["date", "code", "price"]], on=["date", "code"], how="left")
    has = m["_dc"].notna()
    m.loc[has, "close_day"] = m.loc[has, "_dc"]
    ok = has & m["price"].notna() & (m["price"] > 0)
    m.loc[ok, "ret_close"] = (m.loc[ok, "close_day"] / m.loc[ok, "price"] - 1) * 100
    return m.drop(columns=["_dc", "price"])


def intraday_stats(j: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """判定ごとに、エントリー時刻以降の5分足から成績を出す。"""
    rows = []
    if bars.empty:
        return pd.DataFrame(columns=["date", "code"] + INTRADAY_COLS)
    bars = bars.assign(day=bars["ts"].dt.date.astype(str), hm=bars["ts"].dt.strftime("%H:%M"))
    for r in j.itertuples(index=False):
        b = bars[(bars["code"] == r.code) & (bars["day"] == r.date)].sort_values("ts")
        if b.empty:
            continue
        after = b[b["hm"] >= ENTRY_TIME]
        if after.empty:
            continue
        entry = r.price if pd.notna(r.price) and r.price > 0 else after["close"].iloc[0]
        hi, lo, cl = after["high"].max(), after["low"].min(), b["close"].iloc[-1]
        hit = bool(pd.notna(r.stop) and lo <= r.stop)
        hit_time = after.loc[after["low"] <= r.stop, "hm"].iloc[0] if hit else None
        rows.append({
            "date": r.date, "code": r.code,
            "high_after": hi, "low_after": lo, "close_day": cl,
            "stop_hit": hit, "stop_hit_time": hit_time,
            "ret_close": (cl / entry - 1) * 100,
            "mfe": (hi / entry - 1) * 100,
            "mae": (lo / entry - 1) * 100,
        })
    return pd.DataFrame(rows, columns=["date", "code"] + INTRADAY_COLS)


def forward_returns(j: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """判定日から h 営業日後の終値での騰落率（判定時の株価を基準）。"""
    out = j[["date", "code"]].copy()
    for h in HORIZONS:
        out[f"ret_{h}d"] = np.nan
    if daily.empty:
        return out
    d = daily[daily["code"].isin(set(j["code"]))].copy()
    d["day"] = pd.to_datetime(d["date"]).dt.date.astype(str)
    for i, r in enumerate(j.itertuples(index=False)):
        s = d[d["code"] == r.code].sort_values("day").reset_index(drop=True)
        pos = s.index[s["day"] == r.date]
        if len(pos) == 0 or pd.isna(r.price) or r.price <= 0:
            continue
        p = pos[0]
        for h in HORIZONS:
            if p + h < len(s):
                out.iat[i, out.columns.get_loc(f"ret_{h}d")] = (s.at[p + h, "close"] / r.price - 1) * 100
    return out


def build(journal: Path, daily: pd.DataFrame, intraday: pd.DataFrame | None = None,
          fetch: bool = True, today: date | None = None,
          day_bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """判定一覧に成績を付けた表を作る。以前の結果（review_history.csv）の5分足の値は、
    取り直せない古い日付について引き継ぐ。"""
    today = today or date.today()
    j = load_judgments(journal)
    if j.empty:
        return pd.DataFrame(columns=OUT_COLS)

    hist_path = journal / "review_history.csv"
    old = pd.read_csv(hist_path, dtype={"code": str}) if hist_path.exists() else pd.DataFrame(columns=OUT_COLS)

    recent = j[pd.to_datetime(j["date"]).dt.date >= today - timedelta(days=INTRADAY_MAX_AGE_DAYS)]
    if intraday is None and fetch and not recent.empty:
        start = pd.to_datetime(recent["date"]).min().date()
        try:
            intraday = fetch_intraday(sorted(recent["code"].unique()), start, today)
        except Exception as e:  # noqa: BLE001
            log.warning("5分足の取得に失敗: %s", e)
            intraday = None
    intra = intraday_stats(recent, intraday if intraday is not None else pd.DataFrame())
    if day_bars is None and fetch and not recent.empty:
        start = pd.to_datetime(recent["date"]).min().date()
        try:
            day_bars = fetch_daily([to_ticker(c) for c in sorted(recent["code"].unique())], start, today)
        except Exception as e:  # noqa: BLE001
            log.warning("日足（当日終値）の取得に失敗: %s", e)
            day_bars = None
    if day_bars is not None:
        intra = use_daily_close(intra, recent, day_bars)

    # 今回取れなかった行は、以前の値を引き継ぐ
    if not old.empty:
        keep = old[["date", "code"] + [c for c in INTRADAY_COLS if c in old]]
        keep = keep.merge(intra[["date", "code"]], on=["date", "code"], how="left", indicator=True)
        keep = keep[keep["_merge"] == "left_only"].drop(columns="_merge")
        intra = pd.concat([intra, keep], ignore_index=True)

    fwd = forward_returns(j, daily)
    res = j.merge(intra, on=["date", "code"], how="left").merge(fwd, on=["date", "code"], how="left")
    for c in OUT_COLS:
        if c not in res:
            res[c] = np.nan
    order = {k: i for i, k in enumerate(JUDGMENTS)}
    res = res[OUT_COLS].assign(_o=res["judgment"].map(order).fillna(len(order)))
    res = res.sort_values(["date", "_o", "code"], ascending=[False, True, True]).drop(columns="_o")
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(2)
    return res.reset_index(drop=True)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """判定ごとの通算成績。"""
    rows = []
    for jd in JUDGMENTS + ["全体"]:
        g = res if jd == "全体" else res[res["judgment"] == jd]
        if g.empty:
            continue
        rc = g["ret_close"].dropna()
        row = {
            "判定": jd, "件数": len(g), "日数": g["date"].nunique(),
            "当日終値まで平均%": rc.mean() if len(rc) else np.nan,
            "当日勝率%": (rc > 0).mean() * 100 if len(rc) else np.nan,
            "損切り到達率%": g["stop_hit"].dropna().astype(bool).mean() * 100 if g["stop_hit"].notna().any() else np.nan,
            "最大含み益平均%": g["mfe"].mean(), "最大含み損平均%": g["mae"].mean(),
        }
        for h in HORIZONS:
            s = g[f"ret_{h}d"].dropna()
            row[f"{h}日後平均%"] = s.mean() if len(s) else np.nan
            row[f"{h}日後勝率%"] = (s > 0).mean() * 100 if len(s) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def render_market(mk: pd.DataFrame | None, qt: pd.DataFrame | None, day: str | None,
                  provisional: bool = False) -> list[str]:
    def f(x, fmt):
        return "" if x is None or pd.isna(x) else fmt.format(x)

    if not day or ((mk is None or mk.empty) and (qt is None or qt.empty)):
        return []
    lines = []
    note = "（大引け前に取得した暫定値）" if provisional else ""
    if mk is not None and not mk.empty:
        lines += [f"## 指数（{day}）{note}", "", "| 指数 | 終値 | 前日比 | 出どころ |", "|---|---|---|---|"]
        for r in mk.itertuples(index=False):
            close = f(r.close, "{:,.2f}") if r.how == "指数" else "—"
            if close and close != "—" and str(r.close_src).startswith("5分足"):
                close += f"（{str(r.close_src).removeprefix('5分足 ')}時点。大引けの値ではない）"
            src = r.how if r.how != "指数" else r.ticker
            lines.append(f"| {r.name} | {close or '取得できず'} | {f(r.chg, '{:+.2f}%') or '取得できず'} | {src} |")
        lines += ["", "TOPIX・東証グロース250の指数そのものは無料のデータに無いため、連動ETFの騰落率を載せています"
                  "（指数との差は通常0.1%程度）。終値の水準は別の手段で確認してください。", ""]
    if qt is not None and not qt.empty:
        lines += [f"## 指定銘柄の四本値（{day}）{note}", "",
                  "| コード | 始値 | 高値 | 安値 | 終値 | 前日比 | 高値の時刻 | 安値の時刻 |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in qt.itertuples(index=False):
            if pd.isna(r.close) and pd.isna(r.high):
                lines.append(f"| {r.code} | 取得できず |  |  |  |  |  |  |")
                continue
            close = f(r.close, "{:,.0f}") + ("" if r.close_src in ("日足", "") else f"（{r.close_src}）")
            lines.append(f"| {r.code} | {f(r.open, '{:,.0f}')} | {f(r.high, '{:,.0f}')} | {f(r.low, '{:,.0f}')} | "
                         f"{close} | {f(r.chg, '{:+.1f}%')} | {r.high_time or ''} | {r.low_time or ''} |")
        lines += ["", "時刻は5分足の始まりの時刻です（大引けの板寄せで付いた高値・安値は時刻が出ません）。", ""]
    return lines


def render(res: pd.DataFrame, summ: pd.DataFrame, day: str | None,
           mk: pd.DataFrame | None = None, qt: pd.DataFrame | None = None,
           quote_day: str | None = None, provisional: bool = False) -> str:
    def f(x, fmt="{:+.1f}%"):
        return "" if pd.isna(x) else fmt.format(x)

    lines = ["# 朝の判定の答え合わせ", ""]
    lines += render_market(mk, qt, quote_day, provisional)
    if day:
        d = res[res["date"] == day]
        lines += [f"## {day}（{ENTRY_TIME} 以降の5分足）", "",
                  "| コード | 銘柄 | 判定 | 判定時 | 終値 | 終値まで | 高値まで | 安値まで | 損切り目安 | 到達 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in d.itertuples(index=False):
            hit = "" if pd.isna(r.stop_hit) else (f"割れ {r.stop_hit_time}" if bool(r.stop_hit) else "割れず")
            lines.append(
                f"| {r.code} | {r.name if pd.notna(r.name) else ''} | {r.judgment} | {f(r.price, '{:.0f}')} | "
                f"{f(r.close_day, '{:.0f}')} | {f(r.ret_close)} | {f(r.mfe)} | {f(r.mae)} | "
                f"{f(r.stop, '{:.0f}')} | {hit} |")
        if d["ret_close"].isna().any():
            lines += ["", "空欄は5分足が取れなかった銘柄です。"]
        lines.append("")
    lines += ["## 通算（判定ごと）", ""]
    if summ.empty:
        lines.append("まだ判定がありません。")
    else:
        cols = list(summ.columns)
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in summ.itertuples(index=False):
            lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    lines += ["", "騰落率は判定時の株価を基準にしています（手数料・金利は含みません）。", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--journal", default="journal")
    p.add_argument("--store", default="data")
    p.add_argument("--out", default="out")
    p.add_argument("--day", default=None, help="詳しく表示する日（省略時は最新の判定日）")
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--codes", default="", help="四本値を出す銘柄コード（カンマ区切り。例: 4375,6535）")
    p.add_argument("--quote-day", default=None, help="指数と四本値の日（省略時はデータのある直近の日）")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    journal, out = Path(a.journal), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    daily = prices.load_store(Path(a.store) / "prices.parquet")
    res = build(journal, daily, fetch=not a.no_fetch)
    summ = summarize(res)
    day = a.day or (res["date"].max() if not res.empty else None)

    now = datetime.now()
    codes = parse_codes(a.codes)
    mk = qt = None
    qday = a.quote_day
    provisional = False
    if not a.no_fetch:
        qd = date.fromisoformat(qday) if qday else now.date()
        try:
            dq = fetch_daily([t for _, t, _ in INDEXES] + [to_ticker(c) for c in codes], qd - timedelta(days=10), qd)
        except Exception as e:  # noqa: BLE001
            log.warning("指数・指定銘柄の日足の取得に失敗: %s", e)
            dq = pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close"])
        if not qday:
            # 指定が無ければ、データのある直近の日（休場日に動いたときは前の営業日）
            qday = dq["date"].max() if not dq.empty else qd.isoformat()
            qd = date.fromisoformat(qday)
        provisional = qday == now.date().isoformat() and now.strftime("%H:%M") < FINAL_AFTER
        bars = None
        try:
            bars = fetch_intraday(codes + ["^N225"], qd, qd) if codes else fetch_intraday(["^N225"], qd, qd)
        except Exception as e:  # noqa: BLE001
            log.warning("指定銘柄の5分足の取得に失敗: %s", e)
        mk = market(qday, dq, bars)
        qt = quotes(codes, qday, dq, bars) if codes else None
        if qt is not None:
            qt.to_csv(out / "review_quotes.csv", index=False)
        mk.to_csv(out / "review_market.csv", index=False)

    res.to_csv(journal / "review_history.csv", index=False)
    summ.to_csv(out / "review_summary.csv", index=False)
    md = render(res, summ, day, mk, qt, qday, provisional)
    (out / "REVIEW.md").write_text(md, encoding="utf-8")
    (journal / "REVIEW.md").write_text(md, encoding="utf-8")
    log.info("答え合わせ: 判定 %d 件（%s 日分）、表示日 %s", len(res), res["date"].nunique() if len(res) else 0, day)


if __name__ == "__main__":
    main()
