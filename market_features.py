"""
market_features.py - Price, volume and technical measures for every stock and session.

Panel(trades, index, sessions) holds one table per measure (sessions down, trading codes across). Each
value uses only that session and earlier ones, so the same tables serve today's ranking, the backtest and
the prediction models without look-ahead. A measure without enough history is NaN, never a guess.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_rules import price_limit

RETURNS = (1, 3, 7, 30)


def wilder_rsi_table(close: pd.DataFrame, traded: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI for all stocks at once, on sessions the stock traded. Same figures as agent.wilder_rsi()."""
    c, t = close.to_numpy(float), traded.to_numpy(bool)
    out = np.full(c.shape, np.nan)
    last, gain, loss = np.full(c.shape[1], np.nan), np.zeros(c.shape[1]), np.zeros(c.shape[1])
    seen = np.zeros(c.shape[1], int)
    for i in range(len(c)):
        move = t[i] & ~np.isnan(last)
        delta = np.where(move, c[i] - last, 0.0)
        up, down = np.clip(delta, 0, None), np.clip(-delta, 0, None)
        seen += move
        early, late = move & (seen <= period), move & (seen > period)
        gain = np.where(early, gain + up / period, np.where(late, (gain * (period - 1) + up) / period, gain))
        loss = np.where(early, loss + down / period, np.where(late, (loss * (period - 1) + down) / period, loss))
        with np.errstate(divide="ignore", invalid="ignore"):
            rsi = np.where(loss > 1e-12, 100 - 100 / (1 + gain / loss), np.where(gain > 1e-12, 100.0, 50.0))
        out[i] = np.where(seen >= period, rsi, np.nan)
        last = np.where(t[i], c[i], last)
    return pd.DataFrame(out, close.index, close.columns)


def adjusted_close(close: pd.DataFrame, ycp: pd.DataFrame, traded: pd.DataFrame, follows: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closes carried over days without trade and put on today's share count, and the factor used for each session.

    close holds only traded sessions. follows says whether a stored session comes right after the one before it."""
    filled = close.ffill()
    ratio = (ycp / filled.shift(1)).where(traded & (ycp > 0))
    ratio = ratio.where((ratio - 1).abs() > 0.005, 1.0).where(follows, 1.0).fillna(1.0)
    later = ratio.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    return filled * later, later


class Panel:
    def __init__(self, trades: pd.DataFrame, index: pd.Series, sessions: list[str] | None = None):
        """index: DSEX close by date. sessions: DSE's own list of trading days, used to spot missing days."""
        t = trades[["DATE", "TRADING_CODE", "HIGH", "LOW", "CLOSEP", "YCP", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]]
        wide = t.pivot_table(index="DATE", columns="TRADING_CODE", aggfunc="last").sort_index()
        self.dates, self.codes = list(wide.index), list(wide["CLOSEP"].columns)
        get = lambda name: wide[name].astype(float)  # noqa: E731
        trade = get("TRADE").fillna(0)
        self.traded = (trade > 0) & (get("CLOSEP") > 0)
        self.volume, self.value = get("VOLUME").fillna(0), get("VALUE_MN").fillna(0)
        self.raw_close = get("CLOSEP").where(self.traded)
        self.pct_change = get("PCT_CHANGE")
        ycp = get("YCP")

        # Missing days: a multi-day measure over a gap covers more time than its name says.
        official = [d for d in (sessions or self.dates) if self.dates[0] <= d <= self.dates[-1]]
        self.missing = sorted(set(official) - set(self.dates))
        place = {d: i for i, d in enumerate(sorted(set(official) | set(self.dates)))}
        follows = pd.Series([i > 0 and place[d] - place[self.dates[i - 1]] == 1 for i, d in enumerate(self.dates)], self.dates)

        # Corporate actions. If DSE restates the previous close, its ratio adjusts older prices.
        filled = self.raw_close.ffill()
        adjusted, later = adjusted_close(self.raw_close, ycp, self.traded, follows)
        self.adjusted = (later != 1.0).any().any()
        # A move past the daily limit is possible only on a no-limit day, normally after a corporate declaration.
        limit = filled.shift(1).apply(lambda s: s.map(lambda p: price_limit(p) if p == p else np.nan))
        self.limit = limit
        self.beyond_limit = self.pct_change.abs() > limit + 0.6
        self.close = c = adjusted
        self.high = h = (get("HIGH").where(self.traded) * later).where(lambda d: d > 0).fillna(c)
        self.low = lo = (get("LOW").where(self.traded) * later).where(lambda d: d > 0).fillna(c)
        v, val = self.volume, self.value

        f: dict[str, pd.DataFrame] = {}
        daily = c.pct_change(fill_method=None)
        for n in RETURNS:
            f[f"r{n}"] = c.pct_change(n, fill_method=None) * 100
            f[f"vol{n}"] = v.rolling(n).mean()
            f[f"high{n}"], f[f"low{n}"] = h.rolling(n).max(), lo.rolling(n).min()
        f["vol_ratio"] = v / v.shift(1).rolling(30, min_periods=10).mean().replace(0, np.nan)
        f["turnover20"] = val.rolling(20, min_periods=10).mean()
        f["turnover_accel"] = val.rolling(5).mean() / f["turnover20"].replace(0, np.nan)
        f["traded_share"] = self.traded.astype(float).rolling(20, min_periods=10).mean()
        f["trades20"] = trade.rolling(20, min_periods=10).mean()
        f["volatility"] = daily.rolling(20, min_periods=15).std() * np.sqrt(240) * 100
        f["illiquidity"] = (daily.abs() * 100 / val.replace(0, np.nan)).rolling(20, min_periods=10).mean()
        f["from_high30"] = (c / f["high30"] - 1) * 100
        f["from_high52w"] = (c / h.rolling(240).max() - 1) * 100
        f["gap"] = ((lo / h.shift(1) - 1).clip(lower=0) + (h / lo.shift(1) - 1).clip(upper=0)) * 100

        for n in (20, 50, 200):
            f[f"sma{n}"] = c.rolling(n).mean()
        f["sma20_slope"] = (f["sma20"] / f["sma20"].shift(5) - 1) * 100
        ema = lambda s, n: s.ewm(span=n, adjust=False, min_periods=n).mean()  # noqa: E731
        f["ema12"], f["ema26"] = ema(c, 12), ema(c, 26)
        f["macd"] = f["ema12"] - f["ema26"]
        f["macd_signal"] = f["macd"].apply(lambda s: s.dropna().ewm(span=9, adjust=False, min_periods=9).mean())
        f["macd_signal"] = f["macd_signal"].reindex(c.index)
        f["rsi"] = wilder_rsi_table(c, self.traded)
        sd = c.rolling(20).std(ddof=0)
        f["bb_upper"], f["bb_lower"] = f["sma20"] + 2 * sd, f["sma20"] - 2 * sd
        f["bb_position"] = (c - f["bb_lower"]) / (4 * sd).replace(0, np.nan)
        prev = c.shift(1)
        true_range = np.maximum(h - lo, np.maximum((h - prev).abs(), (lo - prev).abs()))
        f["atr"] = true_range.rolling(14).mean()
        f["atr_pct"] = f["atr"] / c * 100
        f["vwap20"] = val.rolling(20).sum() * 1e6 / v.rolling(20).sum().replace(0, np.nan)
        f["resistance"], f["support"] = h.shift(1).rolling(20, min_periods=10).max(), lo.shift(1).rolling(20, min_periods=10).min()
        f["breakout"] = ((c > f["resistance"]) & (f["vol_ratio"] >= 1.5)).astype(float)
        f["breakdown"] = (c < f["support"]).astype(float)
        f["bear_divergence"] = ((c >= c.rolling(15).max()) & (f["rsi"] < f["rsi"].rolling(10, min_periods=5).max() - 5)).astype(float)
        f["bull_divergence"] = ((c <= c.rolling(15).min()) & (f["rsi"] > f["rsi"].rolling(10, min_periods=5).min() + 5)).astype(float)
        f["volume_divergence"] = ((f["r7"] > 3) & (v.rolling(5).mean() < 0.8 * v.rolling(20, min_periods=10).mean())).astype(float)

        self.index = index.sort_index()
        dsex = self.index.reindex(self.dates).ffill()
        self.dsex = dsex
        for n in (7, 20):
            f[f"rel{n}"] = c.pct_change(n, fill_method=None).sub(dsex.pct_change(n, fill_method=None), axis=0) * 100
        market = dsex.pct_change(fill_method=None)
        cov = daily.mul(market, axis=0).rolling(20, min_periods=15).mean() - daily.rolling(20, min_periods=15).mean().mul(
            market.rolling(20, min_periods=15).mean(), axis=0)
        f["beta"] = cov.div(market.rolling(20, min_periods=15).var(ddof=0), axis=0)
        f["at_limit"] = (self.pct_change.abs() >= limit - 0.3).astype(float)
        f["past_limit"] = self.beyond_limit.astype(float).rolling(20, min_periods=1).max()
        self.f = {k: x.replace([np.inf, -np.inf], np.nan) for k, x in f.items()}

    def at(self, date: str) -> pd.DataFrame:
        """All measures on one date, one row per stock."""
        out = pd.DataFrame({k: x.loc[date] for k, x in self.f.items()})
        out["close"], out["volume"], out["value"] = self.raw_close.ffill().loc[date], self.volume.loc[date], self.value.loc[date]
        out["pct_change"], out["traded"] = self.pct_change.loc[date], self.traded.loc[date]
        out["sessions"] = self.traded.loc[:date].sum()
        return out

    def forward(self, days: int) -> pd.DataFrame:
        """Return from the next session's close to `days` sessions after it: a signal made after today's close can only trade tomorrow."""
        return (self.close.shift(-days - 1) / self.close.shift(-1) - 1) * 100

    def forward_index(self, days: int) -> pd.Series:
        return (self.dsex.shift(-days - 1) / self.dsex.shift(-1) - 1) * 100


def market_regime(index: pd.Series, date: str) -> dict:
    """Trend and volatility of DSEX: decides how much risk the engine allows."""
    s = index[index.index <= date].dropna()
    if len(s) < 50:
        return {"name": "Unknown", "score": 50.0, "why": "fewer than 50 sessions of DSEX are stored"}
    now, m50 = s.iloc[-1], s.tail(50).mean()
    m200 = s.tail(200).mean() if len(s) >= 200 else None
    vol = s.pct_change().tail(20).std() * np.sqrt(240) * 100
    above50, above200 = now > m50, m200 is None or now > m200
    name = "Bullish" if above50 and above200 else "Bearish" if not above50 and not (m200 is not None and now > m200) else "Sideways"
    score = {"Bullish": 75.0, "Sideways": 50.0, "Bearish": 20.0}[name] - (10 if vol > 25 else 0)
    why = f"DSEX {now:,.0f} is {'above' if above50 else 'below'} its 50-session average of {m50:,.0f}"
    if m200 is not None:
        why += f" and {'above' if above200 else 'below'} its 200-session average of {m200:,.0f}"
    return {"name": name, "score": score, "why": why, "volatility": float(vol), "r20": float((now / s.iloc[-21] - 1) * 100)}
