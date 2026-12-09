"""場中（朝）の候補探し：全銘柄の当日の値動きを取得し、前日までの日足とつないでチャートの状態を判定する。

使い方:
    python -m kabulab.morning --store data --out out_morning

前日までの株価は store/prices.parquet（毎晩の処理が更新）を使い、当日分だけ yfinance から取る。
当日の足は途中経過（Yahoo の約20分遅れ）。出来高は経過時間で1日分に換算して倍率を出す。
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts, config, indicators, prices, screens, universe

log = logging.getLogger("kabulab.morning")
JST = timezone(timedelta(hours=9))

# 値下がり銘柄（反発狙い）の対象：当日の下落率がこれ以下
LOSER_MAX_CHG = -4.0

# 当日の取得対象：前日終値がこの範囲の銘柄（いつもの価格帯の少し外側まで）
PREFILTER_MIN, PREFILTER_MAX = 70, 1400
DATA_DELAY_MIN = 20  # Yahoo の遅延（分）


def session_fraction(now: datetime) -> float:
    """当日の取引時間（9:00-11:30, 12:30-15:30 = 330分）のうち、データ時点までに経過した割合。"""
    t = (now - timedelta(minutes=DATA_DELAY_MIN)).time()
    def mins(a: dtime, b: dtime) -> float:
        return max(0.0, (datetime.combine(now.date(), b) - datetime.combine(now.date(), a)).total_seconds() / 60)
    am = mins(dtime(9, 0), min(t, dtime(11, 30))) if t > dtime(9, 0) else 0
    pm = mins(dtime(12, 30), min(t, dtime(15, 30))) if t > dtime(12, 30) else 0
    return float(np.clip((am + pm) / 330, 0.02, 1.0))


def run(store_dir: Path, out_dir: Path, today_df: pd.DataFrame | None = None,
        now: datetime | None = None, uni: pd.DataFrame | None = None,
        prev_snapshot: Path | None = None) -> dict:
    now = now or datetime.now(JST)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = prices.load_store(store_dir / "prices.parquet")
    if uni is None:
        uni = pd.read_csv(store_dir / "universe.csv", dtype=str)
    if hist.empty:
        raise SystemExit("蓄積データがありません（毎晩の処理を先に実行してください）")

    last_close = hist.sort_values("date").groupby("code").tail(1).set_index("code")["close"]
    target = sorted(last_close[(last_close >= PREFILTER_MIN) & (last_close <= PREFILTER_MAX)].index)
    target = [c for c in target if c in set(uni["code"])]
    log.info("当日分を取得: %d 銘柄", len(target))

    if today_df is None:
        got, stats = prices.update_prices(hist[hist["code"].isin(target)], target)
        today_df = got[got["date"] > hist["date"].max()]
    else:
        stats = {}
    if today_df.empty:
        summary = {"status": "no_today_data", "generated_at": now.isoformat(timespec="seconds"),
                   "message": "当日の株価がまだありません（寄り前・休場日・取得元の遅れ）"}
        (out_dir / "morning.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        log.warning(summary["message"])
        return summary

    today = today_df["date"].max()
    frac = session_fraction(now) if today.date() == now.date() else 1.0
    combined = pd.concat([hist[hist["code"].isin(today_df["code"].unique())], today_df], ignore_index=True)
    combined = combined.drop_duplicates(["code", "date"], keep="last")
    ind = indicators.compute(combined)
    snap = indicators.latest(ind)
    snap = snap[snap["date"] == today]

    # 出来高は経過時間で1日分に換算
    snap["vol_ratio_raw"] = snap["vol_ratio"]
    snap["vol_ratio"] = snap["vol_ratio"] / frac
    snap["turnover_est"] = snap["turnover"] / frac

    snap = snap.merge(uni, on="code", how="left")
    snap["margin_flag"] = np.nan
    if prev_snapshot and Path(prev_snapshot).exists():
        prev = pd.read_csv(prev_snapshot, dtype={"code": str})
        snap = snap.drop(columns="margin_flag").merge(prev[["code", "margin_flag", "screens"]].rename(
            columns={"screens": "prev_screens"}), on="code", how="left")
    else:
        snap["prev_screens"] = np.nan
    snap = screens.apply(snap)

    focus = snap[snap["close"].between(config.FOCUS_PRICE_MIN, config.FOCUS_PRICE_MAX)
                 & (snap["turnover"] >= config.MIN_AVG_TURNOVER * frac)].copy()
    focus["stop_atr"] = (focus["close"] - 1.5 * focus["atr14"]).round()
    focus["vs_sma25"] = ((focus["close"] / focus["sma25"] - 1) * 100).round(1)
    focus["chart"] = focus.apply(_chart_text, axis=1)
    focus["pick_score"] = _pick_score(focus)
    # 並び：上昇率の高い順（いつもの見方）。別に型の点数順も出す
    gainers = focus.sort_values("chg1d", ascending=False).head(50)
    cols = ["code", "name", "market", "close", "chg1d", "gap_pct", "turnover", "turnover_est", "vol_ratio",
            "vs_sma25", "dev75", "rsi14", "atr14", "stop_atr", "high20_prev", "high250_prev", "perfect_order",
            "chart", "screens", "prev_screens", "warnings", "margin_flag", "score", "pick_score"]
    cols = [c for c in cols if c in gainers.columns]
    out = gainers[cols].copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(2)
    out.to_csv(out_dir / "morning.csv", index=False)

    picks = out.sort_values("pick_score", ascending=False).head(10)["code"].tolist()
    # チャートは値上がり率の上位20に加え、形で選んだ picks（上位20の外にあることがある）にも作る
    chart_codes = list(dict.fromkeys(out["code"].head(20).tolist() + picks))
    # 値下がり銘柄（一時的な下げの反発狙い）
    mkt_med = float(snap.loc[snap["avg_turnover20"] >= config.MIN_AVG_TURNOVER, "chg1d"].median())
    losers = _losers(focus, mkt_med)
    lcols = ["code", "name", "market", "close", "chg1d", "gap_pct", "low", "turnover_est", "vol_ratio",
             "vs_sma25", "dev25", "rsi14", "atr14", "stop_rebound", "prev_chg20", "chart", "warnings",
             "margin_flag", "rebound_notes", "rebound_score"]
    lout = losers[[c for c in lcols if c in losers.columns]].copy()
    lnum = lout.select_dtypes("number").columns
    lout[lnum] = lout[lnum].round(2)
    lout.to_csv(out_dir / "morning_losers.csv", index=False)
    rebound_picks = lout.sort_values("rebound_score", ascending=False).head(8)["code"].tolist()
    chart_codes = list(dict.fromkeys(chart_codes + lout["code"].head(10).tolist() + rebound_picks))
    made = charts.draw(ind, chart_codes, out_dir / "charts")
    summary = {
        "status": "ok",
        "generated_at": now.isoformat(timespec="seconds"),
        "data_date": today.date().isoformat(),
        "session_fraction": round(frac, 3),
        "note": f"株価は約{DATA_DELAY_MIN}分遅れ。出来高倍率は経過時間で1日分に換算",
        "fetched": stats.get("fetched"), "failed": len(stats.get("failed", [])) if stats else 0,
        "top": out.head(20).replace({np.nan: None}).to_dict(orient="records"),
        "picks": picks,
        "market_median_chg": round(mkt_med, 2),
        "market_selloff": bool(mkt_med <= -1.5),
        "losers": lout.head(20).replace({np.nan: None}).to_dict(orient="records"),
        "rebound_picks": rebound_picks,
        "charts": made,
    }
    (out_dir / "morning.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    log.info("完了: %s（経過 %.0f%%）候補 %d、チャート %d", today.date(), frac * 100, len(out), len(made))
    return summary


def _losers(focus: pd.DataFrame, mkt_med: float) -> pd.DataFrame:
    """値下がり銘柄に、一時的な下げかどうかの目安（バックテスト BACKTEST.md の「急落銘柄」の結果にもとづく）を付ける。

    過去の成績（2024/10〜2026/12、下落日の終値で買った場合）:
      - 市場全体が大きく下げた日（全面安）の急落は、数日で戻ることが多い
      - -15%以下（ストップ安近辺）、直前20日で+30%以上の急騰の後、出来高5倍以上は、続落しやすい
      - 市場が平穏な日に個別だけが下げたものは、平均では戻らない（材料の確認が必須）
    """
    f = focus[focus["chg1d"] <= LOSER_MAX_CHG].copy()
    if f.empty:
        return f.assign(prev_chg20=np.nan, stop_rebound=np.nan, rebound_notes="", rebound_score=0.0)
    f["prev_chg20"] = ((1 + f["chg20d"] / 100) / (1 + f["chg1d"] / 100) - 1) * 100
    prev_close = f["close"] / (1 + f["chg1d"] / 100)
    # 損切りの目安：当日安値の少し下（安値を割ったら下げ止まりの読みが外れたと見る）
    f["stop_rebound"] = (f["low"] - 0.3 * f["atr14"]).round()
    selloff = mkt_med <= -1.5
    rules = [
        (pd.Series(selloff, index=f.index), "全面安の日（市場全体の下げ）", 3),
        (f["chg1d"].between(-15, -6, inclusive="right"), "下落率-6〜-15%", 2),
        (f["chg1d"] <= -15, "ストップ安近辺（続落しやすい）", -4),
        (f["prev_chg20"] >= 30, "急騰の後の反落（続落しやすい）", -3),
        (f["vol_ratio"] >= 5, "出来高5倍以上（材料の可能性）", -2),
        (f["lower_wick"] >= 0.4, "安値から戻している（下ヒゲ）", 1),
        ((f["rsi14"] <= 30) | (f["dev25"] <= -15), "売られすぎ", 1),
        (prev_close < f["sma75"], "前日から75日線の下", 0),
        (f["margin_flag"].notna() if "margin_flag" in f else pd.Series(False, index=f.index), "信用規制あり", -3),
    ]
    score = pd.Series(0.0, index=f.index)
    notes = pd.Series([[] for _ in range(len(f))], index=f.index)
    for mask, text, pt in rules:
        mask = mask.fillna(False).astype(bool)
        score += mask.astype(int) * pt
        for i in f.index[mask]:
            notes.at[i] = notes.at[i] + [text]
    f["rebound_score"] = score
    f["rebound_notes"] = notes.map(lambda x: "・".join(x))
    return f.sort_values("chg1d")


def _pick_score(f: pd.DataFrame) -> pd.Series:
    """チャートの形の目安点（上昇率ランキングの中での並べ替え用。重みは振り返りで調整する）。"""
    s = pd.Series(0.0, index=f.index)
    s += f["perfect_order"].fillna(False).astype(int) * 3
    s += (f["close"] > f["high20_prev"]).fillna(False).astype(int) * 3
    s += (f["close"] > f["high250_prev"]).fillna(False).astype(int) * 2
    s += np.clip(np.log2(f["vol_ratio"].clip(lower=0.1)), -2, 4).fillna(0)
    s += np.clip(np.log10(f["turnover"].clip(lower=1) / 1e8), -1, 1.5).fillna(0) * 2  # 売買代金1億円を基準
    s += f["prev_screens"].notna().astype(int) * 2 if "prev_screens" in f else 0
    s -= (f["close"] < f["sma75"]).fillna(False).astype(int) * 3
    s -= (f["vs_sma25"] >= 25).fillna(False).astype(int) * 3
    s -= (f["upper_wick"] >= 0.6).fillna(False).astype(int) * 2
    s -= (f["chg1d"] >= 25).fillna(False).astype(int) * 2
    s -= f["margin_flag"].notna().astype(int) * 3 if "margin_flag" in f else 0
    return s.round(1)


def _chart_text(r: pd.Series) -> str:
    parts = []
    if pd.notna(r.get("sma25")):
        parts.append(f"25日線{(r['close'] / r['sma25'] - 1) * 100:+.0f}%")
    if pd.notna(r.get("sma75")) and r["close"] < r["sma75"]:
        parts.append("75日線の下")
    if pd.notna(r.get("high250_prev")) and r["close"] > r["high250_prev"]:
        parts.append("52週高値更新")
    elif pd.notna(r.get("high20_prev")) and r["close"] > r["high20_prev"]:
        parts.append("20日高値ブレイク")
    if bool(r.get("perfect_order")):
        parts.append("パーフェクトオーダー")
    if pd.notna(r.get("upper_wick")) and r["upper_wick"] >= 0.6:
        parts.append("長い上ヒゲ")
    if pd.isna(r.get("sma25")):
        parts.append("履歴が短い（新規上場など）")
    return "・".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", default="data")
    p.add_argument("--out", default="out_morning")
    p.add_argument("--prev-snapshot", default=None, help="前夜の snapshot.csv（信用規制の印と前日の型）")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(Path(a.store), Path(a.out), prev_snapshot=Path(a.prev_snapshot) if a.prev_snapshot else None)


if __name__ == "__main__":
    main()
