"""
backtesting_engine.py - Replays the ranking on past sessions and scores it honestly.

    python backtesting_engine.py             # writes data/backtest_summary.json

For each past session the engine ranks with only what was known that day, buys at the NEXT session's close,
and sells 5 or 20 sessions later. Costs are charged on the part of the list that changes. Known limits are
written into the result, because they decide how far it can be trusted.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import investment_rules as rules
import market_view as mv
from market_features import market_regime

SUMMARY_JSON = mv.DATA_DIR / "backtest_summary.json"
LIMITS = [
    "Older sessions carry today's category and sector, and only companies listed today, so failed companies are missing (survivorship bias).",
    "Company figures and shareholding were first collected on 31 December 2026, so earlier rankings leave out those two parts.",
    "News is stored only from mid-December 2026, so earlier rankings leave out the disclosure and governance scores.",
    "Dividends are not added to returns, and prices are adjusted only when DSE restates the previous close.",
    "Trades are assumed to fill at the closing price. A stock locked at its limit might not be tradable.",
]


def _drawdown(returns: list[float]) -> float:
    wealth = np.cumprod([1.0, *[1 + r / 100 for r in returns]])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min() * 100)


def run(engine, horizon: int = 5) -> dict:
    """Top 10 against DSEX and against all eligible shares, for one holding period."""
    panel = engine.panel
    fwd, mkt = panel.forward(horizon), panel.forward_index(horizon)
    rows, previous = [], set()
    for i, date in enumerate(panel.dates):
        if i + 1 < rules.MIN_SESSIONS or i + horizon + 1 >= len(panel.dates):
            continue
        ranked = engine.rank(date, use_history=False)
        picks = [r for r in ranked["top"] if not r["at_limit"]]
        codes = [r["code"] for r in picks if np.isfinite(fwd.at[date, r["code"]])]
        pool = [c for c, r in ranked["rows"].items() if not r["blocks"] and np.isfinite(fwd.at[date, c])]
        if not codes or not pool:
            continue
        turnover = 1 - len(set(codes) & previous) / len(codes)
        previous = set(codes)
        gross = fwd.loc[date, codes]
        buys = [r["code"] for r in picks if r["signal"] == "BUY" and r["code"] in codes]
        rows.append({"date": date, "names": len(codes), "gross": float(gross.mean()), "net": float(gross.mean() - turnover * 2 * rules.COST_PER_SIDE * 100),
                     "dsex": float(mkt[date]), "pool": float(fwd.loc[date, pool].mean()), "hits": int((gross > 0).sum()),
                     "beat": int((gross > mkt[date]).sum()), "turnover": turnover * 100, "regime": market_regime(engine.index, date)["name"],
                     "largest_sector": max(pd.Series([r["sector"] for r in picks]).value_counts(normalize=True)) * 100,
                     "buys": len(buys), "buy_hits": int((fwd.loc[date, buys] > 0).sum()) if buys else 0})
    d = pd.DataFrame(rows)
    if d.empty:
        need = rules.MIN_SESSIONS + horizon + 1
        return {"horizon": horizon, "ranking_days": 0, "note": f"Needs at least {need} stored sessions; {len(panel.dates)} are stored."}
    # Overlapping holding periods repeat the same days. Only every `horizon`-th ranking is independent.
    alone = d.iloc[::horizon]
    names = d["names"].sum()
    out = {
        "horizon": horizon, "from": d["date"].iloc[0], "to": d["date"].iloc[-1], "ranking_days": len(d), "independent_periods": len(alone),
        "average_return_pct": d["gross"].mean(), "average_net_pct": d["net"].mean(), "dsex_pct": d["dsex"].mean(), "eligible_average_pct": d["pool"].mean(),
        "net_minus_dsex": (d["net"] - d["dsex"]).mean(), "gross_minus_eligible": (d["gross"] - d["pool"]).mean(),
        "hit_ratio_pct": d["hits"].sum() / names * 100, "beat_dsex_pct": d["beat"].sum() / names * 100,
        "buy_signals": int(d["buys"].sum()), "buy_precision_pct": d["buy_hits"].sum() / d["buys"].sum() * 100 if d["buys"].sum() else None,
        "turnover_pct": d["turnover"].mean(), "largest_sector_pct": d["largest_sector"].mean(), "max_drawdown_pct": _drawdown(list(alone["net"])),
        # A Sharpe ratio from a handful of periods is noise, so it needs a year's worth of them.
        "sharpe": float((alone["net"] - rules.RISK_FREE_PCT * horizon / 240).mean() / alone["net"].std() * np.sqrt(240 / horizon)) if len(alone) >= 12 and alone["net"].std() > 0 else None,
        "by_market": {k: {"ranking_days": len(g), "net_pct": g["net"].mean(), "dsex_pct": g["dsex"].mean()} for k, g in d.groupby("regime")},
        "days": d[["date", "gross", "net", "dsex", "pool", "turnover"]].round(3).to_dict("records")}
    out["enough_evidence"] = len(alone) >= 12
    out["note"] = (f"Only {len(alone)} holding periods do not overlap. That is far too few to say whether the ranking works."
                   if len(alone) < 12 else f"Based on {len(alone)} holding periods that do not overlap.")
    return json.loads(json.dumps(out, default=lambda x: x.item() if hasattr(x, "item") else str(x)).replace("NaN", "null"))


def main() -> int:
    import agent
    from stock_scoring_engine import Engine
    if not rules.signals_enabled():
        print("Stock signals are off for this public copy, so the backtest was skipped.")
        return 0
    engine = Engine(agent.load_trades(), agent.load_news())
    result = {"as_of": engine.panel.dates[-1], "sessions": len(engine.panel.dates), "cost_per_side_pct": rules.COST_PER_SIDE * 100, "limits": LIMITS,
              "horizons": {str(n): run(engine, n) for n in rules.HORIZONS}}
    SUMMARY_JSON.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for n, r in result["horizons"].items():
        print(f"{n} sessions: {r['ranking_days']} ranking days. {r['note']}")
        if r["ranking_days"]:
            print(f"   Top 10 net {r['average_net_pct']:+.2f}%, DSEX {r['dsex_pct']:+.2f}%, all eligible {r['eligible_average_pct']:+.2f}%, hit ratio {r['hit_ratio_pct']:.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
