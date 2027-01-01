"""
market_period.py - Market figures over a day, a week, 15 days, a month, a quarter or half a year.

Market(...).period(key) measures one period that ends on the chosen session. A period covers calendar time, so a week is
every session after the same weekday of the week before. Changes run from the last close before the period, and daily
averages are compared with the period of the same length just before it.

Two kinds of data have different reach: DSEX closes go back about a year, while turnover and share prices start when this
project began to store them. Each result says how many of the period's sessions it rests on. Comparisons need at least 80%
of the sessions on both sides, and are None otherwise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from investment_rules import price_limit
from market_features import adjusted_close

# key: (name on the control, adjective in titles, words in a sentence, calendar length)
PERIODS = {
    "daily": ("Daily", "Daily", "the day", None),
    "weekly": ("Weekly", "Weekly", "the week", pd.DateOffset(days=7)),
    "half_month": ("15 days", "15-day", "15 days", pd.DateOffset(days=15)),
    "monthly": ("Monthly", "Monthly", "the month", pd.DateOffset(months=1)),
    "quarterly": ("Quarterly", "Quarterly", "the quarter", pd.DateOffset(months=3)),
    "half_yearly": ("Half-yearly", "Half-yearly", "six months", pd.DateOffset(months=6)),
}
ENOUGH = 0.8  # share of a period's sessions that must be stored before it is compared with another
YEAR = 240  # sessions in a year, as in market_features


def _change(new: float | None, old: float | None) -> float | None:
    return (new / old - 1) * 100 if new is not None and old and new == new and old == old else None


def _mean(values: pd.Series) -> float | None:
    values = values.dropna()
    return float(values.mean()) if len(values) else None


class Market:
    """trades: all stored share prices. market: dse_market_daily.csv. index: DSEX close by date."""

    def __init__(self, trades: pd.DataFrame, market: pd.DataFrame, index: pd.Series, date: str):
        self.date = date
        self.market = market[market["DATE"] <= date].drop_duplicates("DATE", keep="last").set_index("DATE").sort_index()
        self.index = index[index.index <= date].dropna().sort_index()
        t = trades[trades["DATE"] <= date]
        self.stored = sorted(t["DATE"].unique())
        # DSE's own lists of sessions show which stored days are missing.
        self.sessions = sorted(set(self.stored) | set(self.market.index) | set(self.index.index))
        place = {d: i for i, d in enumerate(self.sessions)}
        wide = t.pivot_table(index="DATE", columns="TRADING_CODE", values=["CLOSEP", "YCP", "VALUE_MN", "TRADE", "CHANGE", "PCT_CHANGE"], aggfunc="last").sort_index().astype(float)
        self.value, self.change = wide["VALUE_MN"].fillna(0), wide["CHANGE"].fillna(0)
        self.pct_change = wide["PCT_CHANGE"]
        self.traded = (wide["TRADE"].fillna(0) > 0) & (wide["CLOSEP"] > 0)
        follows = pd.Series([i > 0 and place[d] - place[self.stored[i - 1]] == 1 for i, d in enumerate(self.stored)], self.stored)
        raw, ycp = wide["CLOSEP"].where(self.traded), wide["YCP"].where(wide["YCP"] > 0)
        self.close, factor = adjusted_close(raw, ycp, self.traded, follows)
        self.opening = ycp * factor  # the previous close, on the same adjusted scale as that session's close
        last = t.sort_values("DATE").drop_duplicates("TRADING_CODE", keep="last").set_index("TRADING_CODE")
        self.info = last[["CATEGORY", "SECTOR", "LTP"]]

    def window(self, key: str) -> tuple[list[str], list[str]]:
        """The sessions of a period, and those of the same length of time before it."""
        length = PERIODS[key][3]
        if length is None:
            return self.sessions[-1:], self.sessions[-2:-1]
        end = pd.Timestamp(self.date)
        start, before = ((end - length).strftime("%Y-%m-%d"), (end - length - length).strftime("%Y-%m-%d"))
        prev = [d for d in self.sessions if before < d <= start]
        # Without an older session, the earlier period may have begun before the stored history.
        return [d for d in self.sessions if d > start], prev if prev and prev[0] != self.sessions[0] else []

    def _returns(self, days: list[str], base: str | None) -> tuple[pd.Series, str | None]:
        """Each share's price change over the stored days, and the session whose close it starts from."""
        if len(days) == 1 and [base] == self.sessions[-2:-1]:
            return self.pct_change.loc[days[0]].where(self.traded.loc[days[0]]).dropna(), base  # DSE's own daily change
        first = self.stored.index(days[0])
        end = self.close.loc[days[-1]].where(self.traded.loc[days].any())
        start = self.opening.loc[days].bfill().iloc[0]
        if base in self.stored:
            start, origin = self.close.loc[base].fillna(start), base
        else:  # the first stored session carries the close before it
            origin = self.sessions[self.sessions.index(self.stored[first]) - 1] if self.stored[first] != self.sessions[0] else None
        return ((end / start - 1) * 100).replace([np.inf, -np.inf], np.nan).dropna(), origin

    def period(self, key: str) -> dict[str, Any]:
        days, prev = self.window(key)
        n, before = len(days), [d for d in self.sessions if d < days[0]]
        base = before[-1] if before else None
        out: dict[str, Any] = {"key": key, "name": PERIODS[key][0], "title": PERIODS[key][1], "words": PERIODS[key][2],
                               "from": days[0], "to": days[-1], "base": base, "sessions": n}

        # DSEX over the period
        inside = self.index[self.index.index >= days[0]]
        start = float(self.index[base]) if base in self.index.index else None
        path = ([start] if start else []) + list(inside)
        steps = np.diff(path)
        recent = self.index.tail(max(20, n) + 1).pct_change().dropna()
        out.update(
            dsex=float(inside.iloc[-1]) if len(inside) else None, dsex_base=start,
            dsex_pct=_change(float(inside.iloc[-1]), start) if len(inside) else None,
            dsex_high=(inside.idxmax(), float(inside.max())) if len(inside) else None,
            dsex_low=(inside.idxmin(), float(inside.min())) if len(inside) else None,
            up_days=int((steps > 0).sum()), down_days=int((steps < 0).sum()),
            drawdown=float((path / np.maximum.accumulate(path) - 1).min() * 100) if path else None,
            volatility=float(recent.std() * math.sqrt(YEAR) * 100) if len(recent) >= 20 else None, volatility_days=len(recent))

        # Totals for the whole exchange
        rows, old = self.market.reindex(days), self.market.reindex(prev)
        held, held_old = rows["TURNOVER_MN"].notna().sum(), old["TURNOVER_MN"].notna().sum()
        comparable = held >= ENOUGH * n and len(prev) > 0 and held_old >= ENOUGH * len(prev)
        out.update(market_days=int(held), comparable=bool(comparable))
        for name, col in (("turnover", "TURNOVER_MN"), ("trades", "TRADES"), ("volume", "VOLUME")):
            out[name] = _mean(rows[col])
            out[f"{name}_chg"] = _change(out[name], _mean(old[col])) if comparable else None
        out["ticket"] = out["turnover"] * 1e6 / out["trades"] if out["turnover"] and out["trades"] else None
        equity = _mean(rows["MCAP_EQUITY_MN"])
        out["velocity"] = out["turnover"] * YEAR / equity * 100 if out["turnover"] and equity else None
        for name, col in (("ds30", "DS30"), ("dses", "DSES"), ("mcap", "MCAP_MN")):
            level = self.market[col].get(days[-1]) if col in self.market else None
            out[name] = float(level) if level is not None and level == level else None
            out[f"{name}_pct"] = _change(out[name], self.market[col].get(base)) if base in self.market.index else None

        # Shares and sectors, on the main board
        have, have_old = [d for d in self.stored if d >= days[0]], [d for d in prev if d in self.stored]
        out.update(stock_days=len(have), stock_from=have[0], complete=len(have) >= ENOUGH * n)
        compare = out["complete"] and len(prev) > 0 and len(have_old) >= ENOUGH * len(prev)
        returns, origin = self._returns(have, base)
        value = self.value.loc[have].sum()
        rising = float(self.value.loc[have].where(self.change.loc[have] > 0, 0).sum().sum())
        falling = float(self.value.loc[have].where(self.change.loc[have] < 0, 0).sum().sum())
        total = float(value.sum())
        bench = _change(float(self.index.iloc[-1]), float(self.index[origin])) if origin in self.index.index else None
        out.update(
            stock_base=origin, main_board=total / len(have), adv=int((returns > 0.005).sum()), dec=int((returns < -0.005).sum()),
            unch=int((returns.abs() <= 0.005).sum()), median=float(returns.median()) if len(returns) else None,
            beat=float((returns > bench).mean() * 100) if bench is not None and len(returns) else None,
            money_up=rising / (rising + falling) * 100 if rising + falling else None,
            top10=float(value.nlargest(10).sum()) / total * 100 if total else 0.0)
        average = self.close.rolling(20).mean().iloc[-1].dropna() if len(self.stored) >= 20 else pd.Series(dtype=float)
        out["above20"] = float((self.close.iloc[-1][average.index] > average).mean() * 100) if len(average) else None

        table = self.info.join(pd.DataFrame({"PCT_CHANGE": returns, "VALUE_MN": value / len(have), "TRADE": self.traded.loc[have].sum()}), how="inner")
        table = table.dropna(subset=["PCT_CHANGE"]).reset_index(names="TRADING_CODE")
        out["gainers"] = table.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=False).head(5).to_dict("records")
        out["losers"] = table.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=[True, False]).head(5).to_dict("records")
        out["active"] = table.sort_values("VALUE_MN", ascending=False).head(5).to_dict("records")

        out["returns"] = returns
        if len(days) == 1:  # closes within 0.3 points of the daily price limit
            limit = self.close.iloc[-1].div(1 + returns / 100).dropna().map(price_limit)
            near = returns[returns.abs() >= limit.reindex(returns.index) - 0.3]
            out["at_limit"] = (int((near > 0).sum()), int((near < 0).sum()))

        past = self.value.loc[have_old].mean() if compare else None
        sector_of = self.info["SECTOR"]
        by_sector = value.groupby(sector_of).sum()
        old_total = float(past.sum()) if compare else None
        sectors = []
        for code, traded in by_sector.items():
            g, now = table[table["SECTOR"] == code], float(traded) / len(have)
            then = float(past[sector_of.reindex(past.index) == code].sum()) if compare else None
            share = float(traded) / total * 100 if total else 0.0
            sectors.append({
                "code": code, "value": now, "prev": then, "share": share, "chg_mn": now - then if compare else None,
                "chg_pct": _change(now, then), "share_chg": share - then / old_total * 100 if compare and old_total else None,
                "adv": int((g["PCT_CHANGE"] > 0.005).sum()), "dec": int((g["PCT_CHANGE"] < -0.005).sum()),
                "move": float((g["PCT_CHANGE"] * g["VALUE_MN"]).sum() / g["VALUE_MN"].sum()) if g["VALUE_MN"].sum() else 0.0})
        out["sectors"] = sorted(sectors, key=lambda s: -s["value"])
        return out

    def all(self) -> dict[str, dict[str, Any]]:
        return {key: self.period(key) for key in PERIODS}


def market_pe(accounts: dict[str, dict], prices: pd.Series, sectors: pd.Series) -> tuple[float, int] | None:
    """Market value divided by last audited earnings, for companies that made a profit. Funds are left out.
    A few very large bank losses would otherwise cancel most of the market's profit and make the ratio meaningless."""
    worth = earned = 0.0
    count = 0
    for code, a in accounts.items():
        eps, shares, price = a.get("EPS_AUDITED"), a.get("SHARES_MN"), prices.get(code)
        if not eps or eps <= 0 or not shares or not price or price != price or sectors.get(code) == "MutFund":
            continue
        worth, earned, count = worth + price * shares, earned + eps * shares, count + 1
    return (worth / earned, count) if count >= 100 else None


def value_movers(accounts: dict[str, dict], prices: pd.Series, returns: pd.Series, count: int = 5) -> tuple[list[dict], list[dict]] | None:
    """The shares whose price change added most to, and took most from, total market value, in Tk mn."""
    shares = pd.Series({c: a["SHARES_MN"] for c, a in accounts.items() if a.get("SHARES_MN")}, dtype=float)
    added = (shares * prices * (1 - 1 / (1 + returns / 100))).dropna().sort_values()
    if len(added) < 100:
        return None
    rows = lambda part: [{"TRADING_CODE": c, "ADDED_MN": float(x)} for c, x in part.items()]  # noqa: E731
    return rows(added[added > 0].iloc[::-1].head(count)), rows(added[added < 0].head(count))
