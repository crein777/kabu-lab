"""JPX の信用取引の規制銘柄（委託保証金率の引上げ等）と日々公表銘柄を取得する。"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

log = logging.getLogger(__name__)

URLS = {
    "規制": "https://www.jpx.co.jp/markets/equities/margin-reg/index.html",
    "日々公表": "https://www.jpx.co.jp/markets/equities/margin-daily/index.html",
}


def _codes_from_tables(html: str) -> list[tuple[str, str]]:
    out = []
    try:
        tables = pd.read_html(io.StringIO(html))
    except ValueError:
        return out
    for t in tables:
        cols = [str(c) for c in t.columns]
        code_col = next((c for c in cols if "コード" in c), None)
        if code_col is None:
            continue
        name_col = next((c for c in cols if "銘柄" in c), None)
        for _, row in t.iterrows():
            code = str(row[code_col]).strip().split(".")[0]
            if len(code) == 4:
                out.append((code, str(row[name_col]) if name_col else ""))
    return out


def fetch_margin_flags() -> pd.DataFrame:
    """列: code, margin_flag（規制 / 日々公表）。取得できなければ空。"""
    rows = []
    for label, url in URLS.items():
        try:
            res = requests.get(url, timeout=30, headers={"User-Agent": "kabu-lab/0.1"})
            res.raise_for_status()
            res.encoding = res.apparent_encoding
            for code, _name in _codes_from_tables(res.text):
                rows.append({"code": code, "margin_flag": label})
            log.info("信用%s: %d 件", label, sum(1 for r in rows if r["margin_flag"] == label))
        except Exception as e:  # noqa: BLE001
            log.warning("信用%sの取得に失敗: %s", label, e)
    if not rows:
        return pd.DataFrame(columns=["code", "margin_flag"])
    df = pd.DataFrame(rows)
    # 規制を優先して 1 銘柄 1 行に
    df["order"] = df["margin_flag"].map({"規制": 0, "日々公表": 1})
    return df.sort_values("order").drop_duplicates("code")[["code", "margin_flag"]]
