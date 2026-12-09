"""型ごとのバックテスト（蓄積した日足で、過去のすべての日に型を当てはめる）。

前提:
    - 型が出た日（t）の終値で判定し、翌営業日（t+1）の寄り付きで買う
    - 出口は t+1 の終値（デイトレ相当）、t+3・t+5 の終値（数日持ち）
    - 手数料・金利・スリッページは含まない。売買代金20日平均5,000万円以上の銘柄だけ
    - 今の上場銘柄だけで計算するため、上場廃止銘柄は入らない（成績はやや良く出る）

使い方:
    python -m kabulab.backtest --store data --out out
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, indicators, prices, screens

log = logging.getLogger("kabulab.backtest")

EXITS = {"翌日終値": 1, "3日後終値": 3, "5日後終値": 5}
RECENT_DAYS = 120  # 直近の期間（営業日）


def add_forward(ind: pd.DataFrame) -> pd.DataFrame:
    """翌日寄り付きで買った場合の騰落率（%）を付ける。"""
    ind = ind.sort_values(["code", "date"]).copy()
    g = ind.groupby("code", sort=False)
    entry = g["open"].shift(-1)
    ind["entry_open"] = entry
    ind["next_gap"] = (entry / ind["close"] - 1) * 100
    for label, h in EXITS.items():
        ind[f"r_{h}"] = (g["close"].shift(-h) / entry - 1) * 100
    # 翌日の安値が寄り付きから何%下にあったか（損切りの置き場所の参考）
    ind["next_low"] = (g["low"].shift(-1) / entry - 1) * 100
    return ind


def signals(ind: pd.DataFrame) -> pd.DataFrame:
    """全行に型の判定を付ける（screens と同じ条件）。"""
    s = ind
    liquid = screens._liquid(s)
    for key, _label, _desc, fn in screens.SCREENS:
        s[f"scr_{key}"] = fn(s).fillna(False) & liquid
    s["overheat"] = (
        (s["dev25"] >= 25) | (s["rsi14"] >= 80) | (s["upper_wick"].fillna(0) >= 0.6) | (s["chg5d"] >= 40)
    ).fillna(False)
    s["focus_price"] = s["close"].between(config.FOCUS_PRICE_MIN, config.FOCUS_PRICE_MAX)
    s["liquid"] = liquid.fillna(False)
    return s


def _stats(r: pd.DataFrame) -> dict:
    out = {"件数": int(len(r))}
    for label, h in EXITS.items():
        x = r[f"r_{h}"].dropna()
        if x.empty:
            continue
        out[f"{label}_勝率%"] = round((x > 0).mean() * 100, 1)
        out[f"{label}_平均%"] = round(x.mean(), 2)
        out[f"{label}_中央値%"] = round(x.median(), 2)
    x = r["r_1"].dropna()
    if len(x):
        wins, losses = x[x > 0].sum(), -x[x < 0].sum()
        out["翌日_損益比"] = round(wins / losses, 2) if losses > 0 else np.nan
    out["翌日ギャップ平均%"] = round(r["next_gap"].mean(), 2) if len(r) else np.nan
    return out


NEED = ["date", "code", "open", "high", "low", "close", "avg_turnover20", "high20_prev", "high250_prev",
        "vol_ratio", "upper_wick", "lower_wick", "body", "sma5", "sma25", "sma75", "sma25_slope5", "chg1d",
        "chg5d", "rsi14", "gc_5_25_recent", "bb_width", "bb_upper", "dev25"]


def run_backtest(ind: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    full = ind
    ind = signals(add_forward(ind[[c for c in NEED if c in ind.columns]]))
    valid = ind[ind["entry_open"].notna() & (ind["entry_open"] > 0)]
    days = np.sort(valid["date"].unique())
    recent_from = days[-RECENT_DAYS] if len(days) > RECENT_DAYS else days[0] if len(days) else None

    rows = []
    groups = [("全銘柄（流動性あり）", valid["liquid"])] + [
        (label, valid[f"scr_{key}"]) for key, label, *_ in screens.SCREENS
    ]
    for name, mask in groups:
        for band, bmask in (("全価格帯", True), ("100〜1000円", valid["focus_price"])):
            for heat, hmask in (("すべて", True), ("過熱を除く", ~valid["overheat"])):
                if name.startswith("全銘柄") and heat != "すべて":
                    continue
                m = mask & bmask & hmask
                for period, pmask in (("全期間", True), (f"直近{RECENT_DAYS}日", valid["date"] >= recent_from)):
                    r = valid[m & pmask]
                    rows.append({"型": name, "価格帯": band, "条件": heat, "期間": period, **_stats(r)})
    table = pd.DataFrame(rows)
    meta = {
        "from": str(pd.Timestamp(days[0]).date()) if len(days) else None,
        "to": str(pd.Timestamp(days[-1]).date()) if len(days) else None,
        "trading_days": int(len(days)),
        "recent_from": str(pd.Timestamp(recent_from).date()) if recent_from is not None else None,
        "codes": int(valid["code"].nunique()),
    }
    try:
        meta["dip"] = dip_table(full)
    except Exception as e:  # noqa: BLE001
        log.warning("急落銘柄の集計に失敗: %s", e)
    return table, meta


def dip_table(ind: pd.DataFrame, recent_days: int = RECENT_DAYS) -> list[dict]:
    """急落銘柄（当日-6%以下）を下落日の終値で買った場合の成績を、条件ごとに出す。

    朝の「値下がり銘柄（反発狙い）」の判定の根拠。売りは翌日寄り付き・翌日終値・3日後・5日後の終値。
    同じ日に集中しやすい（全面安の日など）ので、日ごとに平均してからの平均（日別平均）も付ける。
    """
    cols = [c for c in NEED + ["chg20d", "gap_pct"] if c in ind.columns]
    x = ind[cols].sort_values(["code", "date"]).copy()
    g = x.groupby("code", sort=False)
    x["o1"] = (g["open"].shift(-1) / x["close"] - 1) * 100
    for h in (1, 3, 5):
        x[f"c{h}"] = (g["close"].shift(-h) / x["close"] - 1) * 100
    x["prev_chg20"] = ((1 + x["chg20d"] / 100) / (1 + x["chg1d"] / 100) - 1) * 100
    liquid = x["avg_turnover20"] >= config.MIN_AVG_TURNOVER
    x["mkt"] = x["date"].map(x[liquid].groupby("date")["chg1d"].median())
    u = x[liquid & x["close"].between(config.FOCUS_PRICE_MIN, config.FOCUS_PRICE_MAX) & x["c5"].notna()]
    days = np.sort(u["date"].unique())
    if not len(days):
        return []
    recent_from = days[-recent_days] if len(days) > recent_days else days[0]
    d = u[(u["chg1d"] <= -6)]
    mid = d["chg1d"] > -15
    calm = d["mkt"] > -1.5
    ok = mid & (d["prev_chg20"] < 30) & (d["vol_ratio"] < 5)
    groups = [
        ("基準：全銘柄（その日の終値で買う）", pd.Series(True, index=u.index), u),
        ("急落 -6%以下 すべて", pd.Series(True, index=d.index), d),
        ("-6〜-15%", mid, d),
        ("-15%以下（ストップ安近辺）", ~mid, d),
        ("全面安の日（市場の中央値-1.5%以下）", ~calm, d),
        ("市場は平穏で個別だけ下落", calm, d),
        ("直前20日で+30%以上の急騰の後", d["prev_chg20"] >= 30, d),
        ("出来高5倍以上", d["vol_ratio"] >= 5, d),
        ("安値から戻した（下ヒゲ0.4以上）", d["lower_wick"] >= 0.4, d),
        ("良い形（-6〜-15%・急騰後でない・出来高5倍未満）", ok, d),
        ("　うち全面安の日", ok & ~calm, d),
        ("　うち平穏な日（材料の確認が必須）", ok & calm, d),
    ]
    rows = []
    for name, mask, base in groups:
        for period, pmask in (("全期間", True), (f"直近{recent_days}日", base["date"] >= recent_from)):
            r = base[mask & pmask]
            row = {"条件": name, "期間": period, "件数": int(len(r)), "日数": int(r["date"].nunique())}
            for k, lab in (("o1", "翌朝寄り"), ("c1", "翌日"), ("c3", "3日後"), ("c5", "5日後")):
                v = r[k].dropna()
                row[f"{lab}_平均%"] = round(v.mean(), 2) if len(v) else np.nan
                row[f"{lab}_勝率%"] = round((v > 0).mean() * 100, 1) if len(v) else np.nan
            row["5日後_日別平均%"] = round(r.groupby("date")["c5"].mean().mean(), 2) if len(r) else np.nan
            rows.append(row)
    return rows


def render(table: pd.DataFrame, meta: dict) -> str:
    lines = [
        "# 型ごとのバックテスト",
        "",
        f"- 期間: {meta['from']} 〜 {meta['to']}（{meta['trading_days']} 営業日、{meta['codes']} 銘柄）",
        "- 型が出た日の翌営業日の寄り付きで買い、翌日終値・3日後終値・5日後終値で売った場合",
        "- 手数料・金利は含みません。今の上場銘柄だけで計算しています（上場廃止銘柄は入らない）",
        "",
    ]
    key = table[(table["価格帯"] == "100〜1000円")]
    for period in key["期間"].unique():
        t = key[key["期間"] == period]
        lines += [f"## 100〜1000円・{period}", "",
                  "| 型 | 条件 | 件数 | 翌日勝率 | 翌日平均 | 3日後勝率 | 3日後平均 | 5日後勝率 | 5日後平均 | 翌日損益比 | 翌日ギャップ |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t.to_dict(orient="records"):
            def g(k, fmt="{:.1f}%"):
                v = r.get(k)
                return "" if v is None or pd.isna(v) else fmt.format(v)
            lines.append(
                f"| {r['型']} | {r['条件']} | {r['件数']} | {g('翌日終値_勝率%')} | {g('翌日終値_平均%', '{:+.2f}%')} | "
                f"{g('3日後終値_勝率%')} | {g('3日後終値_平均%', '{:+.2f}%')} | {g('5日後終値_勝率%')} | "
                f"{g('5日後終値_平均%', '{:+.2f}%')} | {g('翌日_損益比', '{:.2f}')} | {g('翌日ギャップ平均%', '{:+.2f}%')} |")
        lines.append("")
    dip = meta.get("dip") or []
    if dip:
        lines += ["## 急落銘柄（値下がり率上位）を下落日の終値で買った場合（100〜1000円）", "",
                  "朝の「値下がり銘柄（反発狙い）」の判定の根拠。日別平均は、同じ日に集中した影響を除いた値です。", ""]
        for period in dict.fromkeys(r["期間"] for r in dip):
            lines += [f"### {period}", "",
                      "| 条件 | 件数 | 日数 | 翌朝寄り | 翌日 | 3日後 | 5日後 | 5日後勝率 | 5日後の日別平均 |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for r in (r for r in dip if r["期間"] == period):
                def f(k, fmt="{:+.2f}%"):
                    v = r.get(k)
                    return "" if v is None or pd.isna(v) else fmt.format(v)
                lines.append(f"| {r['条件']} | {r['件数']} | {r['日数']} | {f('翌朝寄り_平均%')} | {f('翌日_平均%')} | "
                             f"{f('3日後_平均%')} | {f('5日後_平均%')} | {f('5日後_勝率%', '{:.1f}%')} | {f('5日後_日別平均%')} |")
            lines.append("")
    lines += ["「全銘柄（流動性あり）」は比較の基準です。型の成績がこれを上回っていれば、型に意味があると言えます。",
              "件数が少ない（目安100件未満）型の数字は、偶然の影響が大きいので参考程度に見てください。", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", default="data")
    p.add_argument("--out", default="out")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = prices.load_store(Path(a.store) / "prices.parquet")
    if df.empty:
        raise SystemExit("株価データがありません")
    ind = indicators.compute(df)
    table, meta = run_backtest(ind)
    table.to_csv(out / "backtest.csv", index=False)
    (out / "backtest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (out / "BACKTEST.md").write_text(render(table, meta), encoding="utf-8")
    log.info("バックテスト完了: %s", meta)


if __name__ == "__main__":
    main()
