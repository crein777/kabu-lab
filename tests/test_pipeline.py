"""ネットワークなしで、合成の株価データで処理全体が動くことを確かめる。

    python -m pytest -q tests
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from kabulab import prices, run, universe


def _synthetic(n_codes: int = 30, n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    rows = []
    for i in range(n_codes):
        code = f"{1300 + i}"
        p = rng.uniform(150, 900)
        for j, d in enumerate(dates):
            drift = 0.004 if i % 3 == 0 else 0.0
            p *= 1 + rng.normal(drift, 0.02)
            o = p * (1 + rng.normal(0, 0.005))
            h = max(o, p) * (1 + abs(rng.normal(0, 0.01)))
            l = min(o, p) * (1 - abs(rng.normal(0, 0.01)))
            v = int(rng.uniform(1e5, 5e5) * (6 if (i % 5 == 0 and j == n_days - 1) else 1))
            rows.append((d, code, o, h, l, p, v))
    # 最終日に強いブレイクを1銘柄に作る
    df = pd.DataFrame(rows, columns=prices.COLUMNS)
    last = df["date"].max()
    m = (df["code"] == "1300") & (df["date"] == last)
    df.loc[m, ["open", "high", "low", "close", "volume"]] = [
        df.loc[m, "close"].values[0], df["high"].max() * 1.02, df.loc[m, "close"].values[0], df["high"].max() * 1.01, 3_000_000
    ]
    return df


def test_run_end_to_end(tmp_path):
    px = _synthetic()
    uni = pd.DataFrame({"code": px["code"].unique(), "name": "テスト", "market": "グロース", "sector33": "-", "size": "-"})
    mflags = pd.DataFrame({"code": ["1301"], "margin_flag": ["規制"]})
    s = run.run(tmp_path / "data", tmp_path / "out", prices_df=px, uni=uni, margin_df=mflags)
    snap = pd.read_csv(tmp_path / "out" / "snapshot.csv", dtype={"code": str})
    assert len(snap) == 30
    assert snap["sma25"].notna().all()
    assert "1300" in set(pd.read_csv(tmp_path / "out" / "candidates.csv", dtype={"code": str})["code"])
    assert snap.loc[snap["code"] == "1301", "margin_flag"].iloc[0] == "規制"
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["with_prices"] == 30
    assert (tmp_path / "out" / "REPORT.md").exists()
    assert len(list((tmp_path / "out" / "charts").glob("*.png"))) >= 1
    assert (tmp_path / "data" / "candidates_history.parquet").exists()


def test_store_roundtrip_and_tidy(tmp_path):
    px = _synthetic(3, 50)
    prices.save_store(px, tmp_path / "p.parquet")
    back = prices.load_store(tmp_path / "p.parquet")
    assert len(back) == len(px)
    # yfinance の多段列の形を模した変換
    t = px[px["code"] == "1300"].set_index("date")[["open", "high", "low", "close", "volume"]]
    t.columns = ["Open", "High", "Low", "Close", "Volume"]
    t.index.name = "Date"
    raw = pd.concat({"1300.T": t}, axis=1)
    tidy = prices._tidy(raw, ["1300.T", "9999.T"])
    assert set(tidy["code"]) == {"1300"}


def test_parse_jpx_list():
    raw = pd.DataFrame(
        {
            "日付": ["20261130"] * 4,
            "コード": ["7203", "462A", "1305", "6840"],
            "銘柄名": ["トヨタ", "ファンディーノ", "ETF", "ＡＫＩＢＡ"],
            "市場・商品区分": ["プライム（内国株式）", "グロース（内国株式）", "ETF・ETN", "スタンダード（内国株式）"],
            "33業種区分": ["輸送用機器", "証券", "-", "電気機器"],
            "規模区分": ["TOPIX Core30", "-", "-", "-"],
        }
    )
    df = universe.parse_jpx_list(raw)
    assert list(df["code"]) == ["7203", "462A", "6840"]
    assert universe.to_ticker("462A") == "462A.T"


def test_morning(tmp_path):
    from datetime import datetime, timedelta, timezone
    from kabulab import morning

    px = _synthetic()
    last = px["date"].max()
    hist, today = px[px["date"] < last], px[px["date"] == last].copy()
    today["volume"] = (today["volume"] * 0.3).astype(int)  # 場中の途中経過
    store = tmp_path / "data"
    prices.save_store(hist, store / "prices.parquet")
    uni = pd.DataFrame({"code": px["code"].unique(), "name": "テスト", "market": "グロース", "sector33": "-", "size": "-"})
    now = datetime.combine(last.date(), datetime.min.time()).replace(hour=10, tzinfo=timezone(timedelta(hours=9)))
    s = morning.run(store, tmp_path / "m", today_df=today, now=now, uni=uni)
    assert s["status"] == "ok"
    assert 0.1 < s["session_fraction"] < 0.2
    m = pd.read_csv(tmp_path / "m" / "morning.csv", dtype={"code": str})
    assert {"chart", "stop_atr", "vs_sma25"} <= set(m.columns)
    assert (tmp_path / "m" / "morning.json").exists()


def test_backtest_runs():
    from kabulab import backtest, indicators

    df = _synthetic(n_codes=20, n_days=300)
    ind = indicators.compute(df)
    table, meta = backtest.run_backtest(ind)
    assert meta["trading_days"] > 200
    base = table[(table["型"] == "全銘柄（流動性あり）") & (table["価格帯"] == "全価格帯") & (table["期間"] == "全期間")]
    assert base["件数"].iloc[0] > 1000
    assert "翌日終値_勝率%" in table.columns
    md = backtest.render(table, meta)
    assert "型ごとのバックテスト" in md


def test_review_with_intraday(tmp_path):
    from datetime import date

    from kabulab import review

    j = tmp_path / "journal" / "judgments"
    j.mkdir(parents=True)
    (j / "2026-12-08.csv").write_text(
        "date,code,name,judgment,price,stop\n"
        "2026-12-08,4375,セーフィー,買い候補,670,640\n"
        "2026-12-08,4288,アズジェント,見送り,642,568\n", encoding="utf-8")
    ts = pd.date_range("2026-12-08 09:00", "2026-12-08 15:25", freq="5min")
    bars = []
    for code, base, dip in (("4375", 660, 650), ("4288", 640, 520)):
        for k, t in enumerate(ts):
            low = dip if t.strftime("%H:%M") == "10:30" else base - 5
            bars.append((t, code, base + 10, low, base + (k % 3)))
    intraday = pd.DataFrame(bars, columns=["ts", "code", "high", "low", "close"])
    daily = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"] * 2),
        "code": ["4375"] * 4 + ["4288"] * 4,
        "open": 1.0, "high": 1.0, "low": 1.0, "volume": 1,
        "close": [668, 680, 690, 700, 602, 590, 580, 570],
    })
    res = review.build(tmp_path / "journal", daily, intraday=intraday, fetch=False, today=date(2026, 12, 9))
    s = res.set_index("code")
    assert not bool(s.at["4375", "stop_hit"])
    assert bool(s.at["4288", "stop_hit"]) and s.at["4288", "stop_hit_time"] == "10:30"
    assert abs(s.at["4375", "ret_1d"] - (680 / 670 - 1) * 100) < 0.01
    assert pd.isna(s.at["4375", "ret_5d"])
    summ = review.summarize(res)
    assert set(summ["判定"]) >= {"買い候補", "見送り", "全体"}
    md = review.render(res, summ, "2026-12-08")
    assert "割れ 10:30" in md


def test_review_quotes_and_market():
    from kabulab import review

    assert review.parse_codes("4375, 6535 ,abc 4375.T 130A") == ["4375", "6535", "130A"]
    daily = pd.DataFrame({
        "ticker": ["4375.T", "4375.T", "^N225", "^N225", "1306.T", "1306.T"],
        "date": ["2026-12-10", "2026-12-11"] * 3,
        "open": [674, 652, 59722, 58816, 410.7, 399.5],
        "high": [677, 661, 60446, 58869, 412.3, 402.0],
        "low": [663, 645, 59214, 57559, 406.8, 396.8],
        "close": [672, 649, 59814.04, np.nan, 409.8, 396.9],
    })
    ts = pd.date_range("2026-12-11 09:00", "2026-12-11 15:25", freq="5min")
    bars = pd.DataFrame({"ts": list(ts) * 2, "code": ["4375"] * len(ts) + ["^N225"] * len(ts),
                         "high": [650.0] * len(ts) + [57600.0] * len(ts),
                         "low": [648.0] * len(ts) + [57560.0] * len(ts),
                         "close": [647.0] * len(ts) + [57595.53] * len(ts)})
    bars.loc[3, "high"] = 661.0   # 09:15 に高値
    bars.loc[10, "low"] = 645.0   # 09:50 に安値
    qt = review.quotes(["4375", "9999"], "2026-12-11", daily, bars)
    r = qt.set_index("code").loc["4375"]
    assert (r["open"], r["high"], r["low"], r["close"]) == (652, 661, 645, 649)  # 終値は日足（大引け込み）
    assert abs(r["chg"] - (649 / 672 - 1) * 100) < 1e-9
    assert r["high_time"] == "09:15" and r["low_time"] == "09:50"
    assert pd.isna(qt.set_index("code").loc["9999", "close"])
    mk = review.market("2026-12-11", daily, bars).set_index("name")
    assert mk.at["日経平均", "close"] == 57595.53 and mk.at["日経平均", "close_src"] == "5分足 15:25"
    assert abs(mk.at["TOPIX", "chg"] - (396.9 / 409.8 - 1) * 100) < 1e-9
    assert pd.isna(mk.at["東証グロース250", "chg"])
    md = review.render(pd.DataFrame(columns=review.OUT_COLS), pd.DataFrame(), None, mk.reset_index(), qt, "2026-12-11")
    assert "## 指数（2026-12-11）" in md and "連動ETF 1306 の騰落率" in md
    assert "57,595.53（15:25時点。大引けの値ではない）" in md
    assert "| 4375 | 652 | 661 | 645 | 649 | -3.4% | 09:15 | 09:50 |" in md
    assert "| 9999 | 取得できず |" in md


def test_review_daily_close_replaces_5min_close(tmp_path):
    from datetime import date

    from kabulab import review

    j = tmp_path / "journal" / "judgments"
    j.mkdir(parents=True)
    (j / "2026-12-11.csv").write_text("date,code,name,judgment,price,stop\n2026-12-11,4375,セーフィー,買い候補,650,630\n",
                                      encoding="utf-8")
    ts = pd.date_range("2026-12-11 09:00", "2026-12-11 15:20", freq="5min")
    intraday = pd.DataFrame({"ts": ts, "code": "4375", "high": 655.0, "low": 646.0, "close": 647.0})
    day_bars = pd.DataFrame({"ticker": ["4375.T"], "date": ["2026-12-11"], "open": [652], "high": [661],
                             "low": [645], "close": [649.0]})
    res = review.build(tmp_path / "journal", pd.DataFrame(columns=prices.COLUMNS), intraday=intraday,
                       fetch=False, today=date(2026, 12, 11), day_bars=day_bars)
    r = res.iloc[0]
    assert r["close_day"] == 649 and abs(r["ret_close"] - (649 / 650 - 1) * 100) < 0.01


def test_morning_losers_and_dip_backtest(tmp_path):
    from datetime import datetime, timedelta, timezone

    from kabulab import backtest, indicators, morning

    px = _synthetic(30, 300, seed=1)
    last = px["date"].max()
    hist, today = px[px["date"] < last].copy(), px[px["date"] == last].copy()
    # 1銘柄を当日 -9% に（売買代金の条件を満たすよう出来高も十分に）
    m = today["code"] == "1302"
    prev = hist[hist["code"] == "1302"]["close"].iloc[-1]
    today.loc[m, ["open", "high", "low", "close"]] = [prev * 0.97, prev * 0.98, prev * 0.88, prev * 0.91]
    hist["volume"] = hist["volume"] * 5
    today["volume"] = today["volume"] * 5
    (tmp_path / "data").mkdir()
    prices.save_store(hist, tmp_path / "data" / "prices.parquet")
    uni = pd.DataFrame({"code": px["code"].unique(), "name": "テスト", "market": "グロース"})
    now = datetime.combine(last.date(), datetime.min.time(), timezone(timedelta(hours=9))) + timedelta(hours=15, minutes=50)
    s = morning.run(tmp_path / "data", tmp_path / "out", today_df=today, now=now, uni=uni)
    assert "market_median_chg" in s and "rebound_picks" in s
    lo = pd.read_csv(tmp_path / "out" / "morning_losers.csv", dtype={"code": str})
    assert (lo["chg1d"] <= morning.LOSER_MAX_CHG).all()
    if "1302" in set(lo["code"]):
        r = lo[lo["code"] == "1302"].iloc[0]
        assert "下落率-6〜-15%" in r["rebound_notes"] and r["stop_rebound"] < r["close"]

    table, meta = backtest.run_backtest(indicators.compute(px))
    assert isinstance(meta.get("dip"), list) and meta["dip"][0]["条件"].startswith("基準")
    assert "急落銘柄" in backtest.render(table, meta)
