"""候補銘柄のローソク足チャート（移動平均5/25/75・出来高）を PNG で出す。"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mplfinance as mpf  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

log = logging.getLogger(__name__)

STYLE = mpf.make_mpf_style(
    base_mpf_style="yahoo",
    marketcolors=mpf.make_marketcolors(up="#d93636", down="#2f7ed8", inherit=True),  # 日本式：陽線=赤、陰線=青
    gridstyle=":",
)


def draw(ind: pd.DataFrame, codes: list[str], out_dir: Path, names: dict[str, str] | None = None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for code in codes[: config.MAX_CHARTS]:
        g = ind[ind["code"] == code].sort_values("date").tail(config.CHART_DAYS)
        if len(g) < 30:
            continue
        df = g.set_index("date")[["open", "high", "low", "close", "volume"]]
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
        add = [
            mpf.make_addplot(g.set_index("date")["sma5"], color="#f0a000", width=0.9),
            mpf.make_addplot(g.set_index("date")["sma25"], color="#2ca02c", width=1.1),
            mpf.make_addplot(g.set_index("date")["sma75"], color="#9467bd", width=1.1),
        ]
        last = g.iloc[-1]
        title = f"{code}  close {last['close']:.0f}  ({last['chg1d']:+.1f}%)  vol x{last['vol_ratio']:.1f}"
        path = out_dir / f"{code}.png"
        try:
            mpf.plot(
                df,
                type="candle",
                style=STYLE,
                volume=True,
                addplot=add,
                title=title,
                figsize=(9, 5.5),
                tight_layout=True,
                savefig=dict(fname=str(path), dpi=90),
            )
            made.append(code)
        except Exception as e:  # noqa: BLE001
            log.warning("チャート作成失敗 %s: %s", code, e)
    return made
