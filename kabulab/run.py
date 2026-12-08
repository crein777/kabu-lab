"""毎晩の処理の入口。

使い方:
    python -m kabulab.run --store data --out out [--full] [--limit N]

store: 株価などの蓄積（prices.parquet, universe.csv, candidates_history.parquet）
out:   その日の結果（summary.json, snapshot.csv, candidates.csv, REPORT.md, charts/）
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

from . import charts, config, indicators, margin, prices, screens, universe

log = logging.getLogger("kabulab")
JST = timezone(timedelta(hours=9))

SNAPSHOT_COLS = [
    "code", "name", "market", "sector33", "date", "open", "high", "low", "close", "volume",
    "chg1d", "chg5d", "chg20d", "gap_pct", "turnover", "avg_turnover20", "vol_ratio",
    "sma5", "sma25", "sma75", "dev25", "dev75", "sma25_slope5", "perfect_order",
    "rsi14", "macd", "macd_signal", "macd_hist", "bb_upper", "bb_lower", "bb_pctb", "bb_width",
    "atr14", "atr_pct", "high20_prev", "low20_prev", "high250_prev", "low250_prev", "dist_high250",
    "upper_wick", "lower_wick", "body", "up_streak", "days",
    "margin_flag", "focus_price", "screens", "n_screens", "warnings", "score",
]


def run(store_dir: Path, out_dir: Path, full: bool = False, limit: int | None = None,
        prices_df: pd.DataFrame | None = None, uni: pd.DataFrame | None = None,
        margin_df: pd.DataFrame | None = None) -> dict:
    store_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 銘柄一覧
    if uni is None:
        uni = universe.fetch_universe(store_dir / "universe.csv")
    codes = uni["code"].tolist()[: limit or None]

    # 2. 株価の更新
    stats: dict = {}
    if prices_df is None:
        store = prices.load_store(store_dir / "prices.parquet")
        prices_df, stats = prices.update_prices(store, codes, full=full)
        prices.save_store(prices_df, store_dir / "prices.parquet")
    prices_df = prices_df[prices_df["code"].isin(codes)]
    log.info("取得結果: %s", {k: (v if not isinstance(v, list) else len(v)) for k, v in stats.items()})
    if prices_df.empty:
        raise SystemExit("株価データがありません。取得元（yfinance）の状態を確認してください")

    # 3. 指標と最新スナップショット
    prices_df = prices_df.assign(date=pd.to_datetime(prices_df["date"]))
    ind = indicators.compute(prices_df)
    snap = indicators.latest(ind)

    # 4. 信用規制
    if margin_df is None:
        margin_df = margin.fetch_margin_flags()
    snap = snap.merge(uni, on="code", how="left").merge(margin_df, on="code", how="left")

    # 5. スクリーニング
    snap = screens.apply(snap)
    snap = snap.sort_values("score", ascending=False)

    data_date = snap["date"].max().date().isoformat() if not snap.empty else None
    cols = [c for c in SNAPSHOT_COLS if c in snap.columns]
    out_snap = snap[cols].copy()
    out_snap["date"] = out_snap["date"].dt.date.astype(str)
    num = out_snap.select_dtypes("number").columns
    out_snap[num] = out_snap[num].round(3)
    out_snap.to_csv(out_dir / "snapshot.csv", index=False)

    cand = out_snap[out_snap["n_screens"] > 0]
    cand.to_csv(out_dir / "candidates.csv", index=False)

    # 6. 候補の履歴（後でバックテスト・答え合わせに使う）
    hist_path = store_dir / "candidates_history.parquet"
    hist_new = cand[["date", "code", "close", "screens", "score", "focus_price"]]
    if hist_path.exists():
        hist = pd.read_parquet(hist_path)
        hist = pd.concat([hist[hist["date"] != data_date], hist_new], ignore_index=True)
    else:
        hist = hist_new
    hist.to_parquet(hist_path, index=False)

    # 7. チャート（いつもの価格帯の候補を優先）
    focus = cand[cand["focus_price"]]
    chart_codes = focus["code"].tolist() + [c for c in cand["code"] if c not in set(focus["code"])]
    made = charts.draw(ind, chart_codes, out_dir / "charts")

    # 8. まとめ
    summary = {
        "data_date": data_date,
        "generated_at": datetime.now(JST).isoformat(timespec="seconds"),
        "universe": len(codes),
        "with_prices": int(snap["code"].nunique()),
        "fetch": {k: (v if not isinstance(v, list) else len(v)) for k, v in stats.items()},
        "fetch_failed_codes": stats.get("failed", [])[:200],
        "margin_flags": int(margin_df["code"].nunique()) if not margin_df.empty else 0,
        "screens": {},
        "focus_top": focus.head(30)[["code", "name", "close", "chg1d", "vol_ratio", "screens", "warnings", "score"]]
        .to_dict(orient="records"),
        "charts": made,
    }
    for key, label, desc, _fn in screens.SCREENS:
        hit = snap[snap[f"scr_{key}"]]
        summary["screens"][key] = {
            "label": label, "desc": desc, "count": int(len(hit)),
            "focus_count": int(hit["focus_price"].sum()),
            "top_focus": hit[hit["focus_price"]].head(15)["code"].tolist(),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    (out_dir / "REPORT.md").write_text(render_report(summary), encoding="utf-8")

    # 9. 型ごとのバックテスト（失敗しても夜の処理は止めない）
    try:
        from . import backtest

        table, meta = backtest.run_backtest(ind)
        table.to_csv(out_dir / "backtest.csv", index=False)
        (out_dir / "backtest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        (out_dir / "BACKTEST.md").write_text(backtest.render(table, meta), encoding="utf-8")
        log.info("バックテスト: %s", meta)
    except Exception as e:  # noqa: BLE001
        log.warning("バックテストに失敗（夜の処理は続行）: %s", e)
    log.info("完了: %s 時点 %d 銘柄、候補 %d、チャート %d", data_date, summary["with_prices"], len(cand), len(made))
    return summary


def render_report(s: dict) -> str:
    lines = [
        f"# kabu-lab レポート（{s['data_date']} 終値時点）",
        "",
        f"- 作成: {s['generated_at']}",
        f"- 対象: {s['universe']} 銘柄（株価あり {s['with_prices']}）／信用規制・日々公表 {s['margin_flags']} 件",
        "",
        "## 型ごとの該当数（売買代金20日平均5,000万円以上）",
        "",
        "| 型 | 内容 | 全体 | 100〜1000円 |",
        "|---|---|---|---|",
    ]
    for v in s["screens"].values():
        lines.append(f"| {v['label']} | {v['desc']} | {v['count']} | {v['focus_count']} |")
    lines += ["", "## 100〜1000円の上位候補", "", "| コード | 銘柄 | 終値 | 前日比 | 出来高倍率 | 型 | 注意 |", "|---|---|---|---|---|---|---|"]
    for r in s["focus_top"]:
        lines.append(
            f"| {r['code']} | {r.get('name') or ''} | {r['close']:.0f} | {r['chg1d']:+.1f}% | "
            f"{r['vol_ratio']:.1f} | {r['screens']} | {r['warnings'] or ''} |"
        )
    lines += ["", "チャート画像は charts/ にあります。投資判断はご自身で行ってください。", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", default="data")
    p.add_argument("--out", default="out")
    p.add_argument("--full", action="store_true", help="全銘柄を全期間取り直す")
    p.add_argument("--limit", type=int, default=None, help="試験用：先頭N銘柄だけ")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(Path(a.store), Path(a.out), full=a.full, limit=a.limit)


if __name__ == "__main__":
    main()
