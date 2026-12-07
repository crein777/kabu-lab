"""JPX の信用取引の規制銘柄（委託保証金率の引上げ等）と日々公表銘柄を取得する。"""
from __future__ import annotations

import io
import logging
import re

import pandas as pd
import requests

log = logging.getLogger(__name__)

URLS = {
    "規制": "https://www.jpx.co.jp/markets/equities/margin-reg/index.html",
    "日々公表": "https://www.jpx.co.jp/markets/equities/margin-daily/index.html",
}


CODE_RE = re.compile(r"^[0-9][0-9A-Z]{3}$")


def _codes_from_tables(html: str) -> list[tuple[str, str]]:
    out = []
    try:
        tables = pd.read_html(io.StringIO(html))
    except Exception:  # noqa: BLE001
        tables = []
    log.info("  表 %d 個: %s", len(tables), [list(map(str, t.columns))[:4] for t in tables][:5])
    for t in tables:
        # 列名に「コード」が無くても、値が銘柄コードの形の列を探す
        for col in t.columns:
            vals = t[col].astype(str).str.strip().str.split(".").str[0]
            if len(vals) and vals.map(lambda x: bool(CODE_RE.match(x))).mean() >= 0.5:
                for v in vals:
                    if CODE_RE.match(v):
                        out.append((v, ""))
                break
    if not out:
        # 表として読めないときは HTML から直接拾う
        for v in re.findall(r"<td[^>]*>\s*([0-9][0-9A-Z]{3})\s*</td>", html):
            out.append((v, ""))
    return sorted(set(out))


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
