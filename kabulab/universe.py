"""JPX の上場銘柄一覧から対象銘柄（プライム・スタンダード・グロースの内国株式）を作る。"""
from __future__ import annotations

import io
import re
import logging
from pathlib import Path

import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)

JPX_PAGE_URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
JPX_FALLBACK_URLS = [
    "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx",
    "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
]
UA = {"User-Agent": "kabu-lab/0.1"}


def _list_urls() -> list[str]:
    """JPX のページからダウンロードファイルの URL を探す（拡張子やパスが変わっても追従する）。"""
    urls = []
    try:
        html = requests.get(JPX_PAGE_URL, timeout=30, headers=UA).text
        for href in re.findall(r'href="([^"]*data_j\.xlsx?)"', html):
            urls.append(href if href.startswith("http") else "https://www.jpx.co.jp" + href)
    except Exception as e:  # noqa: BLE001
        log.warning("JPX のページを読めませんでした: %s", e)
    return urls + [u for u in JPX_FALLBACK_URLS if u not in urls]


def fetch_universe(cache_path: Path) -> pd.DataFrame:
    """銘柄一覧を返す。取得に失敗したら前回の保存分を使う。

    列: code, name, market, sector33, size
    """
    try:
        res = None
        for url in _list_urls():
            r = requests.get(url, timeout=60, headers=UA)
            if r.ok:
                res = r
                break
        if res is None:
            raise RuntimeError("JPX 銘柄一覧のファイルが見つかりません")
        raw = pd.read_excel(io.BytesIO(res.content), dtype=str)
        df = parse_jpx_list(raw)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        log.info("JPX 銘柄一覧を取得: %d 銘柄", len(df))
        return df
    except Exception as e:  # noqa: BLE001
        log.warning("JPX 銘柄一覧の取得に失敗（%s）。前回分を使います", e)
        if cache_path.exists():
            return pd.read_csv(cache_path, dtype=str)
        raise


def parse_jpx_list(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {c: c.strip() for c in raw.columns}
    raw = raw.rename(columns=cols)
    df = raw[raw["市場・商品区分"].isin(config.MARKETS.keys())].copy()
    out = pd.DataFrame(
        {
            "code": df["コード"].str.strip(),
            "name": df["銘柄名"].str.strip(),
            "market": df["市場・商品区分"].map(config.MARKETS),
            "sector33": df.get("33業種区分", pd.Series(index=df.index, dtype=str)),
            "size": df.get("規模区分", pd.Series(index=df.index, dtype=str)),
        }
    )
    return out.drop_duplicates("code").reset_index(drop=True)


def to_ticker(code: str) -> str:
    return f"{code}.T"
