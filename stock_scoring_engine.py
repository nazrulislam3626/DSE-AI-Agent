"""
stock_scoring_engine.py - Ranks eligible DSE shares and gives each a signal it can explain.

    python stock_scoring_engine.py                  # today's list; saves the record when signals are on
    python stock_scoring_engine.py --date 2026-12-30

Steps: eligibility gates, seven component scores, the 100-point total, a risk-adjusted score, then the
signal. A part with no data is left out of the total and lowers coverage; it is never filled with a guess.
Rules and limits are in investment_rules.py.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytz

import company_data
import disclosure_analyzer as da
import fundamental_analyzer as fa
import investment_rules as rules
import market_view as mv
from market_features import Panel, market_regime

log = logging.getLogger("engine")
HISTORY_CSV = mv.DATA_DIR / "recommendations.csv"
HISTORY_COLS = ["DATE", "RANK", "TRADING_CODE", "SIGNAL", "SCORE", "RISK_ADJUSTED", "CLOSE", "STOP", "TARGET", "COVERAGE",
                "ENGINE_VERSION", "GENERATED_AT"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def with_history(trades: pd.DataFrame, news: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add optional older data from data/dse_trades_history.csv and data/dse_news_history.csv. The daily files win."""
    path = mv.DATA_DIR / "dse_trades_history.csv"
    if path.exists():
        old = pd.read_csv(path, dtype={"DATE": str, "TRADING_CODE": str}, keep_default_na=False)
        old = old[~old["DATE"].isin(set(trades["DATE"]))]
        for col in ("LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"):
            old[col] = pd.to_numeric(old[col], errors="coerce").fillna(0.0)
        trades = pd.concat([old, trades], ignore_index=True)
    path = mv.DATA_DIR / "dse_news_history.csv"
    if path.exists():
        news = pd.concat([news, pd.read_csv(path, dtype=str, keep_default_na=False)], ignore_index=True).drop_duplicates("NEWS_ID")
    return trades, news


def index_series() -> tuple[pd.Series, list[str]]:
    market, index = mv.load_csv("dse_market_daily.csv", ("DATE", "NEXT_SESSION")), mv.load_csv("dse_index_history.csv")
    s = {d: v for f in (index, market) if "DSEX" in f for d, v in zip(f["DATE"], f["DSEX"]) if pd.notna(v)}
    return pd.Series(s, dtype=float).sort_index(), list(market["DATE"])


def pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True) * 100


def _mean(*parts: float | None) -> float | None:
    got = [p for p in parts if p is not None and p == p]
    return float(np.mean(got)) if got else None


# --------------------------------------------------------------------------- #
# Component scores (0 to 100)
# --------------------------------------------------------------------------- #
def technical_score(x: dict) -> tuple[float | None, list[str], list[str]]:
    """Points for each indicator that can be computed. No single one decides the score."""
    ok = lambda k: x.get(k) is not None and x[k] == x[k]  # noqa: E731
    parts, good, bad = [], [], []

    def add(value: float, text: str = "") -> None:
        parts.append(value)
        if text and value >= 75:
            good.append(text)
        elif text and value <= 25:
            bad.append(text)

    if ok("rsi"):
        add(float(np.interp(x["rsi"], [20, 30, 45, 55, 65, 75, 85], [35, 40, 55, 80, 80, 35, 5])),
            f"RSI is {x['rsi']:.0f}" + (", a healthy range" if 45 <= x["rsi"] <= 68 else ", overbought" if x["rsi"] > 75 else ""))
    if ok("sma20"):
        above = x["adj_close"] > x["sma20"]
        add(80 if above else 20, f"price is {'above' if above else 'below'} its 20-session average")
        if ok("sma20_slope"):
            add(float(np.interp(x["sma20_slope"], [-4, 0, 4], [10, 50, 90])))
    for n in (50, 200):
        if ok(f"sma{n}"):
            above = x["adj_close"] > x[f"sma{n}"]
            add(80 if above else 20, f"price is {'above' if above else 'below'} its {n}-session average")
    if ok("macd_signal"):
        up = x["macd"] > x["macd_signal"]
        add(80 if up else 20, f"MACD is {'above' if up else 'below'} its signal line")
    elif ok("macd"):
        add(65 if x["macd"] > 0 else 35)
    if ok("rel20"):
        add(float(np.interp(x["rel20"], [-15, 0, 15], [10, 50, 90])),
            f"it {'beat' if x['rel20'] > 0 else 'lagged'} DSEX by {abs(x['rel20']):.1f} points over 20 sessions")
    if x.get("breakout"):
        add(90, "it broke above its 20-session high on heavy volume")
    if x.get("breakdown"):
        add(5, "it closed below its 20-session low")
    if x.get("bear_divergence"):
        add(20, "price is at a high but RSI is weaker (bearish divergence)")
    if x.get("bull_divergence"):
        add(75, "price is at a low but RSI is firmer (bullish divergence)")
    return (float(np.mean(parts)) if len(parts) >= 3 else None), good, bad


def risk_plan(x: dict) -> dict:
    """Stop, target and size, so that hitting the stop costs a fixed share of the portfolio."""
    close, atr = x["close"], x.get("atr")
    if atr is None or atr != atr or close <= 0:
        return {}
    gap = float(np.clip(rules.STOP_ATR * atr / close, rules.STOP_MIN, rules.STOP_MAX))
    stop = close * (1 - gap)
    high = x.get("resistance")
    target = high if high == high and high is not None and high > close * 1.02 else close + rules.TARGET_ATR * atr
    money = rules.EXAMPLE_PORTFOLIO_TK
    by_risk, by_size = money * rules.RISK_PER_TRADE / (close - stop), money * rules.MAX_POSITION / close
    by_volume = x["turnover20"] * 1e6 * rules.MAX_ADV_SHARE / close if x.get("turnover20") == x.get("turnover20") else 0
    shares = int(min(by_risk, by_size, by_volume))
    return {"stop": stop, "target": target, "reward_risk": (target / close - 1 - 2 * rules.COST_PER_SIDE) / (gap + 2 * rules.COST_PER_SIDE),
            "shares": shares, "position_tk": shares * close, "stop_pct": gap * 100}


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #
class Engine:
    def __init__(self, trades: pd.DataFrame, news: pd.DataFrame, history: pd.DataFrame | None = None):
        self.trades, self.news = with_history(trades, news)
        self.index, sessions = index_series()
        self.panel = Panel(self.trades, self.index, sessions)
        self.events = da.analyse(self.news)
        if len(self.news):
            self.events = pd.concat([self.events, da.regulatory_mentions(self.news, str(self.trades["DATE"].max()))], ignore_index=True)
        self.history = history if history is not None else load_history()

    def rank(self, date: str, use_history: bool = True) -> dict[str, Any]:
        """Every stock on a date with scores, signal and reasons; and the Top 10."""
        x = self.panel.at(date)
        info = self.trades[self.trades["DATE"] == date].drop_duplicates("TRADING_CODE", keep="last").set_index("TRADING_CODE")
        x = x[x.index.isin(info.index)]
        x["adj_close"] = self.panel.close.loc[date].reindex(x.index)
        for col, key in (("SECTOR", "sector"), ("CATEGORY", "category")):
            x[key] = info[col].reindex(x.index).fillna("")
        events = self.events[self.events["DATE"] <= date]
        by_code = dict(tuple(events[~events["CATEGORY"].isin(da.ROUTINE)].groupby("TRADING_CODE")))
        # The latest ranking may use everything known today. A look back uses only what had been seen by that date.
        latest = date == str(self.trades["DATE"].max())
        known = max(date, datetime.now(pytz.timezone("Asia/Dhaka")).strftime("%Y-%m-%d")) if latest else date
        funds = fa.table(events, x["close"], x["sector"], date, known)
        held, foreign = company_data.holdings(known), company_data.foreign_trades(date)
        recent = foreign[foreign["DATE"].isin([d for d in self.panel.dates if d <= date][-5:])]
        flow = recent.groupby("TRADING_CODE")["NET_MN"].sum()
        regime = market_regime(self.index, date)
        # Days of stored company news only. A regulator's release naming one company says nothing about the others.
        news_days = self.news.loc[self.news["DATE"] <= date, "DATE"].nunique()

        liquid = x[(x["turnover20"] >= rules.MIN_AVG_TURNOVER_MN) & ~x["category"].isin(rules.EXCLUDED_CATEGORIES)]
        momentum = pd.DataFrame({"rel7": pct_rank(liquid["rel7"]), "r30": pct_rank(liquid["r30"]), "vol_ratio": pct_rank(liquid["vol_ratio"]),
                                 "turnover_accel": pct_rank(liquid["turnover_accel"])})
        momentum = momentum.mean(axis=1).where(momentum.notna().sum(axis=1) >= 2)
        size, calm = pct_rank(np.log1p(liquid["turnover20"])), 100 - pct_rank(liquid["illiquidity"])
        volatile = pct_rank(liquid["volatility"])
        breadth = (x["r7"] > 0).where(x["r7"].notna()).groupby(x["sector"]).mean() * 100
        last = self._previous(date) if use_history else {}

        rows = []
        for code, s in x.iterrows():
            v = {**s.to_dict(), "code": code}
            mine = by_code.get(code, self.events.iloc[0:0])
            facts = da.score_company(mine, date)
            f = funds.get(code)
            # Net foreign buying over up to five sessions, as a share of the turnover of the sessions that were reported.
            days = recent.loc[recent["TRADING_CODE"] == code, "DATE"]
            traded = float(self.panel.value[code].reindex(days).sum()) if len(days) and code in self.panel.value else 0.0
            owners = fa.ownership(held.get(code), f.get("shares_mn") if f else None, v["close"], v["sector"], float(flow[code]) / traded * 100 if traded else None)
            tech, good, bad = technical_score(v)
            band_risk = {"Z": 40.0, "B": 8.0}.get(v["category"], 0.0)
            governance = min(100.0, facts["governance_risk"] + band_risk)
            free = _band_float(f)
            scores = {
                "momentum": momentum.get(code), "technical": tech, "fundamental": f["score"] if f else None,
                "ownership": owners["score"] if owners else None,
                "disclosure": facts["disclosure"] if news_days else None, "governance": 100 - governance if news_days else None,
                "liquidity": _mean(size.get(code), calm.get(code), free),
                "market": _mean(regime["score"], breadth.get(v["sector"]))}
            scores = {k: None if s_ is None or s_ != s_ else float(s_) for k, s_ in scores.items()}
            have = sum(rules.WEIGHTS[k] for k, s_ in scores.items() if s_ is not None)
            total = sum(rules.WEIGHTS[k] * s_ for k, s_ in scores.items() if s_ is not None) / have if have else 0.0
            illiquid = 100 - calm.get(code, 0.0) if code in calm.index and calm[code] == calm[code] else 100.0
            swing = volatile.get(code, 100.0)
            swing = 100.0 if swing != swing else swing
            risk = 0.4 * swing + 0.35 * governance + 0.25 * illiquid
            cuts = {"Volatility, governance and liquidity risk": risk * 0.15, "Missing data": (1 - have / 100) * 20}
            v.update(scores=scores, coverage=have / 100, total=total, risk=risk, governance_risk=governance, cuts=cuts,
                     risk_adjusted=max(0.0, total - sum(cuts.values())), fundamentals=f, ownership=owners, foreign=foreign[foreign["TRADING_CODE"] == code], events=mine, good=good, bad=bad,
                     breakers=facts["breakers"], limit=rules.price_limit(v["close"] / (1 + (v["pct_change"] or 0) / 100)) if v["close"] == v["close"] else np.nan,
                     risk_level="High" if risk >= 60 or governance >= 60 else "Medium" if risk >= 35 else "Low", plan=risk_plan(v),
                     previous=last.get(code), trap=fa.value_trap(f, governance) if f else None)
            v["blocks"] = self._gates(v)
            v["signal"], v["unmet"] = self._signal(v, regime)
            self._explain(v, regime)
            rows.append(v)

        eligible = sorted((r for r in rows if not r["blocks"] and r["signal"] not in ("AVOID", "EXIT")), key=lambda r: -r["risk_adjusted"])
        top, passed_over, count = [], [], {}
        for r in eligible:
            if len(top) == rules.TOP_N:
                break
            if count.get(r["sector"], 0) >= rules.MAX_PER_SECTOR:
                passed_over.append(r["code"])
                continue
            count[r["sector"]] = count.get(r["sector"], 0) + 1
            top.append(r)
        for i, r in enumerate(top, 1):
            r["rank"] = i
        why = {}
        for r in rows:
            for b in r["blocks"][:1]:
                why[b.split(" (")[0]] = why.get(b.split(" (")[0], 0) + 1
        return {"date": date, "known": known, "rows": {r["code"]: r for r in rows}, "top": top, "regime": regime, "passed_over": passed_over,
                "listed": len(rows), "eligible": sum(not r["blocks"] for r in rows), "excluded": dict(sorted(why.items(), key=lambda kv: -kv[1])),
                "sessions": sum(d <= date for d in self.panel.dates), "missing_sessions": [d for d in self.panel.missing if d <= date],
                "news_days": news_days, "foreign_market": foreign[foreign["TRADING_CODE"] == "MARKET"], "with_fundamentals": sum(1 for r in rows if r["scores"]["fundamental"] is not None),
                "breadth": breadth, "volatility": regime.get("volatility")}

    def _previous(self, date: str) -> dict[str, dict]:
        h = self.history[self.history["DATE"] < date]
        return {} if h.empty else {r["TRADING_CODE"]: r for r in h[h["DATE"] == h["DATE"].max()].to_dict("records")}

    @staticmethod
    def _gates(v: dict) -> list[str]:
        out = []
        if v["category"] in rules.EXCLUDED_CATEGORIES:
            out.append(f"{v['category']} category")
        if v["breakers"]:
            out.append("Serious verified event (" + ", ".join(v["breakers"]).lower() + ")")
        if not v["traded"]:
            out.append("Did not trade")
        if v["sessions"] < rules.MIN_SESSIONS:
            out.append(f"Too little price history ({int(v['sessions'])} of {rules.MIN_SESSIONS} sessions)")
        elif not v["turnover20"] >= rules.MIN_AVG_TURNOVER_MN:
            out.append(f"Too little trading (Tk {v['turnover20']:.1f} mn a day on average)")
        elif v["traded_share"] < rules.MIN_TRADED_SHARE:
            out.append("Trades too rarely")
        return out

    @staticmethod
    def _signal(v: dict, regime: dict) -> tuple[str, list[str]]:
        held = (v["previous"] or {}).get("SIGNAL") in ("BUY", "HOLD")
        stop = (v["previous"] or {}).get("STOP")
        if v["breakers"]:
            return "EXIT", ["a verified event breaks the investment case: " + ", ".join(v["breakers"]).lower()]
        if held and stop and stop == stop and v["close"] < float(stop):
            return "EXIT", [f"the close fell below the recorded stop of Tk {float(stop):.2f}"]
        if v["blocks"]:
            return "AVOID", v["blocks"]
        f, s = v["fundamentals"], v["scores"]
        score = v["risk_adjusted"]
        surprise = v["r7"] == v["r7"] and v["r7"] >= rules.RUN_UP_PCT and not (v["events"]["DIRECTION"] > 0).any()
        v["unexplained_run"] = surprise
        if v["governance_risk"] >= rules.AVOID_GOVERNANCE_RISK:
            return "AVOID", ["governance risk is too high"]
        if surprise:
            return "AVOID", [f"it rose {v['r7']:.0f}% in 7 sessions with no verified disclosure to explain it"]
        if f and f.get("pe") and f["pe"] > rules.MAX_PE:
            return "AVOID", [f"its P/E of {f['pe']:,.0f}" + (", on the lower of its audited EPS and this year's pace," if f.get("eps_annualised") is not None and f.get("eps_audited") is not None else "") + f" is above the limit of {rules.MAX_PE:.0f}"]
        if score < rules.WATCH_SCORE:
            return "AVOID", [f"its risk-adjusted score of {score:.0f} is below {rules.WATCH_SCORE}"]
        window = v["events"][v["events"]["CATEGORY"] == "Record date and trading notice"]
        need = [text for met, text in (
            (score >= rules.BUY_SCORE, f"risk-adjusted score of {rules.BUY_SCORE} or more (now {score:.1f})"),
            (s["fundamental"] is not None and f["verified"], "verified EPS, NAV and other company figures"),
            (s["fundamental"] is None or s["fundamental"] >= rules.BUY_MIN_FUNDAMENTAL, "stronger fundamentals"),
            (v["coverage"] >= rules.BUY_MIN_COVERAGE, f"data behind at least {rules.BUY_MIN_COVERAGE:.0%} of the score (now {v['coverage']:.0%})"),
            ((s["technical"] or 0) >= rules.BUY_MIN_TECHNICAL, "a stronger technical score"),
            (v["governance_risk"] <= rules.BUY_MAX_GOVERNANCE_RISK, "lower governance risk"),
            (v["sessions"] >= rules.BUY_MIN_SESSIONS, f"{rules.BUY_MIN_SESSIONS} sessions of prices (now {int(v['sessions'])})"),
            (not v["rsi"] > rules.RSI_OVERBOUGHT, f"RSI below {rules.RSI_OVERBOUGHT} (now {v['rsi']:.0f})"),
            (not v["at_limit"], "a session that does not end at the daily price limit"),
            (v["plan"].get("reward_risk", 0) >= rules.BUY_MIN_REWARD_RISK, f"a reward of at least {rules.BUY_MIN_REWARD_RISK} times the risk after costs"),
            (regime["name"] not in ("Bearish", "Unknown"), "a market that is not falling"),
            (window.empty, "the record date to pass"),
            (not v["past_limit"], "adjusted prices after a possible corporate action"),
            (v["trap"] is None, "the value-trap warning to clear")) if not met]
        if not need:
            return "BUY", []
        if held and score >= rules.HOLD_SCORE:
            return "HOLD", need
        return "WATCH", need

    @staticmethod
    def _explain(v: dict, regime: dict) -> None:
        """Short reasons for and against, strongest first, from the figures only."""
        good, bad, f = list(v["good"]), list(v["bad"]), v["fundamentals"]
        num = lambda k: v.get(k) is not None and v[k] == v[k]  # noqa: E731
        if num("r7") and num("rel7") and v["rel7"] > 3:
            good.insert(0, f"it rose {v['r7']:.1f}% in 7 sessions, {v['rel7']:.1f} points more than DSEX" if v["r7"] > 0 else "it fell less than DSEX over 7 sessions")
        if num("vol_ratio") and v["vol_ratio"] >= 1.5:
            good.append(f"volume on the day was {v['vol_ratio']:.1f} times its average")
        for e in sorted(v["events"].to_dict("records"), key=lambda e: (-e["MATERIALITY"], e["DATE"])):
            if e["DIRECTION"] and e["MATERIALITY"] >= 2:
                (good if e["DIRECTION"] > 0 else bad).append(f"{e['CATEGORY'][0].lower() + e['CATEGORY'][1:]} on {mv.day_label(e['DATE'])}"
                                                             if not e["CATEGORY"].startswith("EPS") else f"{e['CATEGORY']} on {mv.day_label(e['DATE'])}")
        if f and f.get("nav_discount") is not None:
            (good if f["nav_discount"] < -10 else bad if f["nav_discount"] > 10 else []).append(
                f"it trades {abs(f['nav_discount']):.0f}% {'below' if f['nav_discount'] < 0 else 'above'} its NAV")
        elif f and f.get("pe"):
            (good if f["pe"] <= 15 else bad if f["pe"] > 25 else []).append(f"P/E is {f['pe']:.1f}")
        o = v["ownership"] or {}
        for who, text in (("sponsor", "sponsors and directors"), ("foreign", "foreign investors"), ("institution", "institutions")):
            move = o.get(f"{who}_change")
            if move is not None and abs(move) >= (0.1 if who == "foreign" else 0.5):
                (good if move > 0 else bad).append(f"{text} {'raised' if move > 0 else 'cut'} their holding by {abs(move):.2f} points in the last month reported")
        if o.get("sponsor") is not None and o["sponsor"] + o["govt"] < 30 and v["sector"] != "MutFund":
            bad.append(f"sponsors and directors hold {o['sponsor']:.1f}%, below the 30% minimum")
        if f and f.get("eps_growth") is not None and abs(f["eps_growth"]) >= 15:
            (good if f["eps_growth"] > 0 else bad).append(f"EPS is {'up' if f['eps_growth'] > 0 else 'down'} {abs(f['eps_growth']):.0f}% ({f.get('growth_basis') or 'year on year'})")
        elif f and f.get("eps") is not None and f["eps"] <= 0:
            bad.append("it makes a loss")
        if v["trap"]:
            bad.append(v["trap"][0].lower() + v["trap"][1:-1])
        if num("rsi") and v["rsi"] < rules.RSI_OVERSOLD:
            bad.append(f"RSI is {v['rsi']:.0f}, oversold")
        if v["volume_divergence"]:
            bad.append("over 5 sessions the price rose while average volume fell")
        if v["at_limit"]:
            bad.append("it closed at or near its daily price limit, so orders may not fill")
        if v["past_limit"]:
            bad.append("a move beyond the daily limit suggests a corporate action, and older prices are not adjusted")
        if num("volatility") and v["volatility"] > 60:
            bad.append(f"its price swings are large ({v['volatility']:.0f}% a year)")
        if v["scores"]["fundamental"] is None:
            bad.append("no verified company accounts are stored, so its valuation is unknown")
        if regime["name"] == "Bearish":
            bad.append("the market trend is down")
        unique = lambda items: list(dict.fromkeys(items))  # noqa: E731
        v["good"], v["bad"] = unique(good), unique(bad)
        news = v["events"][(v["events"]["DIRECTION"] != 0)] if len(v["events"]) else v["events"]
        v["driver"] = ("A verified disclosure is on record: " + news.sort_values("DATE").iloc[-1]["TITLE"].partition(":")[2].strip() + "." if len(news)
                       else "No verified disclosure in the stored news explains the move.")
        p = v["plan"]
        v["invalidation"] = (f"A close below Tk {p['stop']:.2f}, " if p else "") + "an adverse audit or regulatory event, or a risk-adjusted score below 50."


def _band_float(f: dict | None) -> float | None:
    """Free float: under 15% is easy to move, over 50% is comfortable."""
    return float(np.interp(f["free_float"], [5, 15, 30, 50], [0, 25, 60, 90])) if f and f.get("free_float") is not None else None


# --------------------------------------------------------------------------- #
# Record of recommendations
# --------------------------------------------------------------------------- #
def load_history() -> pd.DataFrame:
    if not HISTORY_CSV.exists() or HISTORY_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=HISTORY_COLS)
    df = pd.read_csv(HISTORY_CSV, dtype={"DATE": str, "TRADING_CODE": str, "ENGINE_VERSION": str})
    return df.reindex(columns=HISTORY_COLS)


def save_history(result: dict) -> None:
    """One set of rows per date. The first record of a date is kept, so results can't be improved afterwards."""
    old = load_history()
    if result["date"] in set(old["DATE"]):
        log.info("Recommendations for %s are already recorded; the first record is kept.", result["date"])
        return
    stamp = datetime.now(pytz.timezone("Asia/Dhaka")).strftime("%Y-%m-%d %H:%M")
    top = {r["code"] for r in result["top"]}
    # Names that were held yesterday stay on record until they exit, even outside the Top 10.
    extra = [r for c, r in result["rows"].items() if c not in top and (r["previous"] or {}).get("SIGNAL") in ("BUY", "HOLD")]
    new = pd.DataFrame([[result["date"], r.get("rank", ""), r["code"], r["signal"], round(r["total"], 1), round(r["risk_adjusted"], 1), r["close"],
                         round(r["plan"]["stop"], 2) if r["plan"] else "", round(r["plan"]["target"], 2) if r["plan"] else "",
                         round(r["coverage"], 2), rules.ENGINE_VERSION, stamp] for r in [*result["top"], *extra]], columns=HISTORY_COLS)
    if new.empty:
        return
    out = new if old.empty else pd.concat([old, new], ignore_index=True)
    tmp = HISTORY_CSV.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(HISTORY_CSV)


def track_record(history: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """What happened after each recorded recommendation, 5 and 20 sessions on, against DSEX."""
    out = history.copy()
    for n in rules.HORIZONS:
        r, m = panel.forward(n), panel.forward_index(n)
        out[f"RETURN_{n}"] = [r.at[d, c] if d in r.index and c in r.columns else np.nan for d, c in zip(out["DATE"], out["TRADING_CODE"])]
        out[f"EXCESS_{n}"] = out[f"RETURN_{n}"] - [m.get(d, np.nan) for d in out["DATE"]]
    return out


def scorecard(v: dict, result: dict) -> dict:
    """The compact, rounded view given to the AI and to the exports."""
    n = lambda x, d=2: None if x is None or x != x else round(float(x), d)  # noqa: E731
    f, p, o = v["fundamentals"] or {}, v["plan"], v["ownership"] or {}
    return {
        "trading_code": v["code"], "date": result["date"], "rank": v.get("rank"), "signal": v["signal"],
        "score_out_of_100": n(v["total"], 0), "risk_adjusted_score": n(v["risk_adjusted"], 0), "data_coverage_pct": n(v["coverage"] * 100, 0),
        "risk_level": v["risk_level"], "component_scores": {rules.LABELS[k]: n(s, 0) if s is not None else "not available" for k, s in v["scores"].items()},
        "close": n(v["close"]), "returns_pct": {f"{k}_sessions": n(v[f"r{k}"], 1) for k in (1, 3, 7, 30)},
        "pe": n(f.get("pe"), 1), "nav": n(f.get("nav")), "eps": n(f.get("eps")),
        "eps_growth_pct": n(f.get("eps_growth"), 1), "market_value_mn": n(f.get("market_cap_mn"), 0), "free_float_pct": n(f.get("free_float"), 1),
        "shareholding_pct": {k: n(o[k]) for k in ("sponsor", "govt", "institution", "foreign", "public") if k in o}, "shareholding_as_of": o.get("as_of"),
        "shareholding_change_points": {k: n(o[f"{k}_change"]) for k in ("sponsor", "institution", "foreign", "public") if f"{k}_change" in o},
        "estimated_monthly_foreign_net_mn": n(o.get("foreign_net_mn"), 1),
        "supporting": v["good"][:4], "opposing": v["bad"][:4], "still_needed_for_buy": v["unmet"][:5] if v["signal"] in ("WATCH", "HOLD") else [],
        "stop": n(p.get("stop")), "target": n(p.get("target")), "what_would_break_the_case": v["invalidation"],
        "note": "Output of fixed rules. The score is not a probability of profit.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Rank DSE shares.")
    parser.add_argument("--date", help="Trading date YYYY-MM-DD (default: latest).")
    parser.add_argument("--no-save", action="store_true", help="Do not add to data/recommendations.csv.")
    args = parser.parse_args()
    import agent
    logging.basicConfig(force=True, level=logging.INFO, format="%(asctime)s | %(levelname)-7s | engine | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if not rules.signals_enabled():
        log.info("Stock signals are off for this public copy (STOCK_SIGNALS is not 'on'). Nothing was ranked or saved.")
        return 0
    try:
        trades = agent.load_trades()
    except FileNotFoundError as exc:
        log.warning("%s Nothing to rank.", exc)
        return 0
    engine = Engine(trades, agent.load_news())
    date = args.date or str(trades["DATE"].max())
    if date not in engine.panel.dates:
        log.error("Date %s is not stored.", date)
        return 1
    result = engine.rank(date)
    log.info("%s: %d of %d securities eligible, %d ranked. Market: %s.", date, result["eligible"], result["listed"], len(result["top"]), result["regime"]["name"])
    for r in result["top"]:
        log.info("%2d. %-12s %-5s score %.0f, risk-adjusted %.0f, data %.0f%%", r["rank"], r["code"], r["signal"], r["total"], r["risk_adjusted"], r["coverage"] * 100)
    # An older date is a look back, not a recommendation made that day.
    if not args.no_save and date == trades["DATE"].max():
        save_history(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
