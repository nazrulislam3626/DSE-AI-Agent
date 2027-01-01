"""
market_view.py - The daily commentary and sector-flow pages.

  build_facts()     the day's numbers, computed from the stored CSVs
  build_view()      the same numbers for a day, a week, 15 days, a month, a quarter or half a year
  figures_brief()   the day's brief in Markdown, written from those numbers without AI
  period_brief()    the text for the longer periods, written the same way
  commentary_html() page 1: headline, KPI tiles, performance table, sections A/B/C and bottom line
  sectors_html()    page 2: turnover and price change by sector
  regulatory_html() page 3: BSEC and DSE updates, and public offers
  save_page()       all pages as one HTML file in dashboard_output/

The AI writes its brief in the same Markdown layout as figures_brief(). The pages read
that Markdown; any section the AI leaves out is taken from figures_brief().
"""

from __future__ import annotations

import base64
import csv
import html
import io
import re
from datetime import datetime, timedelta
from pathlib import Path
from itertools import groupby
from typing import Any

import pandas as pd

import company_data
import market_period
import regulatory

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PAGE_DIR = BASE_DIR / "dashboard_output"
NO_AI_MARK = "AI commentary unavailable"

SECTOR_NAMES = {
    "MutFund": "Mutual funds", "IT": "IT", "Bank": "Banks", "Textile": "Textiles", "PharmaChem": "Pharma & chemicals",
    "Engineering": "Engineering", "Insurance": "Insurance", "Misc": "Miscellaneous", "FoodAllied": "Food & allied",
    "FuelPower": "Fuel & power", "Tannery": "Tannery", "Cement": "Cement", "Financial In": "Financial institutions",
    "TravelLeisur": "Travel & leisure", "PaperPrint": "Paper & printing", "Telecom": "Telecom",
    "ServRealEst": "Services & real estate", "Ceramic": "Ceramics", "Jute": "Jute",
}


# --------------------------------------------------------------------------- #
# Facts
# --------------------------------------------------------------------------- #
def load_csv(name: str, text_cols: tuple[str, ...] = ("DATE",)) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(text_cols))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in df.columns:
        if col not in text_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("DATE").reset_index(drop=True)


def _num(row: dict, key: str) -> float | None:
    v = row.get(key)
    return None if v is None or pd.isna(v) else float(v)


def _pct(new: float | None, old: float | None) -> float | None:
    return (new / old - 1) * 100 if new is not None and old else None


def day_label(date: str, year: bool = False) -> str:
    d = datetime.strptime(date, "%Y-%m-%d")
    return f"{d.day} {d:%b %Y}" if year else f"{d.day} {d:%b}"


def build_facts(trades: pd.DataFrame, news: pd.DataFrame, date: str) -> dict[str, Any]:
    market = load_csv("dse_market_daily.csv", ("DATE", "NEXT_SESSION"))
    index = load_csv("dse_index_history.csv")
    market, index = market[market["DATE"] <= date], index[index["DATE"] <= date]
    row = market[market["DATE"] == date].iloc[-1].to_dict() if (market["DATE"] == date).any() else {}
    before = market[market["DATE"] < date]
    prev = before.iloc[-1].to_dict() if len(before) else {}

    day = trades[trades["DATE"] == date]
    traded = day[day["TRADE"] > 0]
    dates = sorted(d for d in trades["DATE"].unique() if d <= date)
    # DSE's own list of sessions shows whether any stored day is missing in between.
    official = sorted(set(market["DATE"]) | {date}) if len(market) else dates
    place = official.index(date)
    prev_date = official[place - 1] if place and official[place - 1] in dates else None

    f: dict[str, Any] = {"date": date, "prev_date": prev.get("DATE") or prev_date}
    main_board = float(day["VALUE_MN"].sum())
    f["turnover_mn"] = _num(row, "TURNOVER_MN") or main_board
    f["main_board_mn"] = main_board
    f["off_board_mn"] = max(f["turnover_mn"] - main_board, 0.0)
    f["turnover_chg"] = _pct(f["turnover_mn"], _num(prev, "TURNOVER_MN"))
    f["turnover_series"] = [(d, float(v)) for d, v in zip(market.get("DATE", []), market.get("TURNOVER_MN", []))
                            if pd.notna(v)]
    f["adv"] = int(_num(row, "ADVANCED") if _num(row, "ADVANCED") is not None else (traded["CHANGE"] > 0).sum())
    f["dec"] = int(_num(row, "DECLINED") if _num(row, "DECLINED") is not None else (traded["CHANGE"] < 0).sum())
    f["unch"] = int(_num(row, "UNCHANGED") if _num(row, "UNCHANGED") is not None else (traded["CHANGE"] == 0).sum())
    f["trades"] = int(_num(row, "TRADES") or day["TRADE"].sum())
    f["next_session"] = row.get("NEXT_SESSION") or None
    for key, col in (("dses", "DSES"), ("ds30", "DS30"), ("mcap", "MCAP_MN"), ("trades", "TRADES")):
        f.setdefault(key, _num(row, col))
        f[f"{key}_pct"] = _pct(_num(row, col), _num(prev, col))

    # Index
    series = {d: float(v) for d, v in zip(index.get("DATE", []), index.get("DSEX", [])) if pd.notna(v)}
    series.update({d: float(v) for d, v in zip(market.get("DATE", []), market.get("DSEX", [])) if pd.notna(v)})
    points = sorted(series.items())
    f["dsex"] = series.get(date)
    if f["dsex"] is not None and len(points) > 1:
        close, prior = f["dsex"], points[-2][1]
        f.update(dsex_prev=prior, dsex_chg=close - prior, dsex_pct=_pct(close, prior))
        f.update({k: _num(row, c) for k, c in (("dsex_open", "DSEX_OPEN"), ("dsex_high", "DSEX_HIGH"),
                                               ("dsex_low", "DSEX_LOW"), ("ds30", "DS30"))})
        ds30_prev = _num(prev, "DS30")
        f["ds30_chg"] = f["ds30"] - ds30_prev if f.get("ds30") is not None and ds30_prev else None
        year = date[:4]
        base = [p for p in points if p[0] < f"{year}-01-01"]
        f["ytd"] = ([base[-1]] if base else []) + [p for p in points if p[0].startswith(year)]
        f["ytd_pct"] = _pct(close, base[-1][1]) if base else None
        past = points[:-1]
        if close >= prior:
            hit = [d for d, v in past if v >= close]
            f["since"] = ("highest", hit[-1] if hit else None)
        else:
            hit = [d for d, v in past if v <= close]
            f["since"] = ("lowest", hit[-1] if hit else None)
        recent = past[-60:]
        highs = ([f["dsex_high"]] if f.get("dsex_high") and f["dsex_high"] > close * 1.0005 else [])
        above = [(d, v) for d, v in recent if v > (highs[0] if highs else close) * 1.001]
        f["resistance"] = highs + ([above[-1][1]] if above else [])
        f["resistance_date"] = above[-1][0] if above else None
        below = [prior] if prior < close else ([f["dsex_low"]] if f.get("dsex_low") and f["dsex_low"] < close else [])
        low20 = min(recent[-20:], key=lambda p: p[1]) if recent else None
        f["support"] = below
        f["support_low20"] = low20 if low20 and low20[1] < (below[0] if below else close) else None

    # Stocks
    cols = ["TRADING_CODE", "CATEGORY", "SECTOR", "LTP", "PCT_CHANGE", "TRADE", "VALUE_MN"]
    f["gainers"] = traded.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=False)[cols].head(5).to_dict("records")
    f["losers"] = traded.sort_values(["PCT_CHANGE", "VALUE_MN"],
                                     ascending=[True, False])[cols].head(5).to_dict("records")
    f["active"] = day.sort_values("VALUE_MN", ascending=False)[cols].head(5).to_dict("records")
    f["top10_share"] = float(day["VALUE_MN"].nlargest(10).sum()) / main_board * 100 if main_board else 0.0
    f["near_upper"] = int((traded["PCT_CHANGE"] >= 9.5).sum())
    f["z_gainers"] = [g["TRADING_CODE"] for g in f["gainers"] if g["CATEGORY"] == "Z"]

    # Sectors
    recent_t = trades[trades["DATE"].isin([prev_date, date])]
    value = recent_t.pivot_table(index="SECTOR", columns="DATE", values="VALUE_MN", aggfunc="sum").fillna(0.0)
    weighted = recent_t.assign(W=recent_t["PCT_CHANGE"] * recent_t["VALUE_MN"]).pivot_table(
        index="SECTOR", columns="DATE", values="W", aggfunc="sum").fillna(0.0)
    sectors = []
    for name in value.index:
        now = float(value.at[name, date])
        old = float(value.at[name, prev_date]) if prev_date else None
        members = traded[traded["SECTOR"] == name]
        sectors.append({
            "name": SECTOR_NAMES.get(name, name or "Unclassified"), "code": name, "value": now, "prev": old,
            "share": now / main_board * 100 if main_board else 0.0,
            "chg_mn": now - old if old is not None else None, "chg_pct": _pct(now, old),
            "adv": int((members["CHANGE"] > 0).sum()), "dec": int((members["CHANGE"] < 0).sum()),
            "move": float(weighted.at[name, date]) / now if now else 0.0,
        })
    f["sectors"] = sorted(sectors, key=lambda x: -x["value"])

    # Companies that DSE asked about unusual price or volume moves
    if not news.empty:
        n = news[(news["DATE"] == date) & news["NEWS"].str.contains("unusual price|unusual volume", case=False)]
        f["queried"] = sorted(set(n["TRADING_CODE"]) & set(day["TRADING_CODE"]))
    else:
        f["queried"] = []
    return f


def build_view(trades: pd.DataFrame, news: pd.DataFrame, date: str, period: str = "daily") -> dict[str, Any]:
    """build_facts() with the figures of one period in place of the day's, and every period's own figures in f["periods"].

    Money figures of a longer period are averages per session, so periods of different length can be compared."""
    f = build_facts(trades, news, date)
    market, index = load_csv("dse_market_daily.csv", ("DATE", "NEXT_SESSION")), load_csv("dse_index_history.csv")
    market = market.reindex(columns=["DATE", "TURNOVER_MN", "TRADES", "VOLUME", "MCAP_EQUITY_MN", "MCAP_MN", "DSEX", "DS30", "DSES"])
    levels = {d: float(v) for t in (index, market) for d, v in zip(t.get("DATE", []), t.get("DSEX", [])) if pd.notna(v)}
    periods = market_period.Market(trades, market, pd.Series(levels.values(), index=pd.Index(levels, dtype=str), dtype=float), date).all()
    for p in periods.values():
        for s in p["sectors"]:
            s["name"] = SECTOR_NAMES.get(s["code"], s["code"] or "Unclassified")
    v = periods[period]
    f.update(period=period, v=v, periods=periods, sectors=v["sectors"], gainers=v["gainers"], losers=v["losers"], active=v["active"],
             top10_share=v["top10"], dsex_points=sorted(d for d in levels.items() if d[0] <= date))
    day = trades[trades["DATE"] == date].set_index("TRADING_CODE")
    f["bo"] = bo_accounts(date, v["from"])
    accounts, f["accounts_from"] = overview_accounts(date)
    f["pe"] = market_period.market_pe(accounts, day["CLOSEP"], day["SECTOR"])
    f["value_movers"] = market_period.value_movers(accounts, day["CLOSEP"], v["returns"])
    if period == "daily":
        v.update(adv=f["adv"], dec=f["dec"], unch=f["unch"])  # the whole exchange, where DSE published it
        return f
    f.update(adv=v["adv"], dec=v["dec"], unch=v["unch"], turnover_mn=v["turnover"] or v["main_board"], turnover_chg=v["turnover_chg"],
             main_board_mn=v["main_board"], off_board_mn=max((v["turnover"] or 0) - v["main_board"], 0.0), prev_date=v["base"],
             trades=v["trades"] or 0, trades_pct=v["trades_chg"], dsex_pct=v["dsex_pct"], dsex_prev=v["dsex_base"],
             dsex_chg=v["dsex"] - v["dsex_base"] if v["dsex"] is not None and v["dsex_base"] else None,
             z_gainers=[g["TRADING_CODE"] for g in v["gainers"] if g["CATEGORY"] == "Z"],
             **{f"{k}_pct": v[f"{k}_pct"] for k in ("ds30", "dses", "mcap")})
    if not news.empty:
        n = news[(news["DATE"] >= v["from"]) & (news["DATE"] <= date) & news["NEWS"].str.contains("unusual price|unusual volume", case=False)]
        f["queried"] = sorted(set(n["TRADING_CODE"]) & set(day.index))
    return f


def overview_accounts(date: str) -> tuple[dict[str, dict], str | None]:
    """Company figures known on the date. If too few were stored by then, those first stored in the week after, with the day, so the page can say so.
    Only for this page: the ranking engine never uses a figure before it was known."""
    known = company_data.accounts(date)
    if len(known) >= 100:
        return known, None
    later = company_data.accounts(str((pd.Timestamp(date) + pd.Timedelta(days=7)).date()))
    return (later, max(a["PUBLISHED"] for a in later.values())) if len(later) >= 100 else (known, None)


def bo_accounts(date: str, start: str) -> dict[str, Any] | None:
    """The latest count of investor (BO) accounts, and the change since the last count before the period or, if that is the same one, the count before it."""
    rows = load_csv("bo_accounts.csv", ("DATE", "SOURCE_URL"))
    rows = rows[(rows["DATE"] <= date)].dropna(subset=["BO_ACCOUNTS"]) if "BO_ACCOUNTS" in rows else rows.iloc[:0]
    if rows.empty:
        return None
    last, older = rows.iloc[-1], rows.iloc[:-1]
    before = older[older["DATE"] < start].tail(1) if len(older) else older
    old = before.iloc[0] if len(before) else None
    return {"date": last["DATE"], "count": int(last["BO_ACCOUNTS"]), "url": last["SOURCE_URL"], "since": old["DATE"] if old is not None else None,
            "chg": _pct(float(last["BO_ACCOUNTS"]), float(old["BO_ACCOUNTS"])) if old is not None else None}


def coverage_note(f: dict[str, Any]) -> str:
    """What the figures rest on, when some of the period's sessions are not stored."""
    v, parts = f["v"], []
    if v["market_days"] < v["sessions"]:
        parts.append(f"turnover and trades cover {v['market_days']} of {v['sessions']} sessions")
    if v["stock_days"] < v["sessions"]:
        parts.append(f"share and sector figures cover {v['stock_days']} of {v['sessions']} sessions, from {day_label(v['stock_from'])}")
    return f"In this period, {' and '.join(parts)}. The rest fills in as daily runs add sessions." if parts else ""


# --------------------------------------------------------------------------- #
# Figures-only brief
# --------------------------------------------------------------------------- #
def crore(mn: float) -> str:
    return f"{mn / 10:,.1f}"


def signed(v: float, nd: int = 1, suffix: str = "%") -> str:
    v = round(v, nd)
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v):,.{nd}f}{suffix}"


def _lower(name: str) -> str:
    return name if name == "IT" else name.lower()


def _movers_text(rows: list[dict]) -> str:
    return ", ".join(f"{r['TRADING_CODE']} {signed(r['PCT_CHANGE'])}" for r in rows)


def _since_text(f: dict) -> str:
    if not f.get("since"):
        return ""
    kind, date = f["since"]
    return f", its {kind} close since {day_label(date)}" if date else f", its {kind} close in about a year"


def figures_brief(f: dict[str, Any], reason: str = "") -> str:
    up = [s for s in f["sectors"] if s["share"] >= 5 and s["chg_mn"] is not None]
    riser = max(up, key=lambda s: s["chg_mn"], default=None)
    faller = min(up, key=lambda s: s["chg_mn"], default=None)
    top = f["sectors"][0]
    out: list[str] = []

    if f.get("dsex") is not None and f.get("dsex_chg") is not None:
        chg, pts = f["dsex_chg"], f"{abs(f['dsex_chg']):.0f}"
        verb = "climbs" if f["dsex_pct"] > 0.1 else "slips" if f["dsex_pct"] < -0.1 else None
        lead = f"DSEX {verb} {pts} points" if verb else "DSEX holds steady"
        tail = f"as trade in {riser['name'].lower()} jumps" if riser and riser["chg_mn"] > 0 else f"with {top['name'].lower()} busiest"
        tail = tail.replace("in it ", "in IT ").replace("with it ", "with IT ")
        out += [f"# {lead} {tail}",
                f"> DSEX {'gained' if chg >= 0 else 'lost'} {pts} points ({abs(f['dsex_pct']):.1f}%) to "
                f"{f['dsex']:,.0f}{_since_text(f)}."]
    else:
        out += [f"# {top['name']} lead the day's trade", f"> Turnover was Tk {crore(f['turnover_mn'])} crore."]
    if reason:
        out.append(f"\n_{NO_AI_MARK} ({reason}). This text is written from the figures by fixed rules._")

    balance = "Buyers" if f["adv"] > f["dec"] else "Sellers"
    out.append(f"\n## A. {balance} dominate, {max(f['adv'], f['dec'])} to {min(f['adv'], f['dec'])}")
    text = []
    if f.get("dsex_low") and f.get("dsex_high"):
        text.append(f"DSEX traded between {f['dsex_low']:,.0f} and {f['dsex_high']:,.0f} before closing at {f['dsex']:,.0f}.")
    if f["turnover_chg"] is not None:
        text.append(f"Turnover {'rose' if f['turnover_chg'] >= 0 else 'fell'} {abs(f['turnover_chg']):.1f}% to "
                    f"Tk {crore(f['turnover_mn'])} crore.")
    if f.get("ds30_chg") is not None:
        text.append(f"The large-cap DS30 index moved {signed(f['ds30_chg'], 0, '')} points.")
    out.append(" ".join(text) or f"{f['adv']} securities advanced and {f['dec']} declined.")

    if riser and faller and riser["chg_mn"] > 0 > faller["chg_mn"]:
        out.append(f"\n## B. Trade shifts from {faller['name']} to {riser['name']}")
    else:
        out.append(f"\n## B. {top['name']} take the largest share of trade")
    text = [f"{top['name']} made up {top['share']:.0f}% of main-board trade."]
    if riser and riser["chg_mn"] > 0:
        text.append(f"Turnover in {_lower(riser['name'])} rose {abs(riser['chg_pct']):.0f}%.")
    if faller and faller["chg_mn"] < 0:
        text.append(f"Turnover in {_lower(faller['name'])} fell {abs(faller['chg_pct']):.0f}%.")
    text.append(f"Top gainers: {_movers_text(f['gainers'][:3])}. Weakest: {_movers_text(f['losers'][:2])}.")
    out.append(" ".join(text))

    out.append("\n## C. What to watch\n### Watch")
    if f.get("resistance"):
        out.append("- **Resistance:** " + ", then ".join(f"{v:,.0f}" for v in f["resistance"])
                   + (f" ({day_label(f['resistance_date'])} close)" if f.get("resistance_date") else ""))
    if f.get("support"):
        out.append(f"- **Support:** {f['support'][0]:,.0f}, "
                   + ("the previous close" if f["support"][0] == f.get("dsex_prev") else "the day's low"))
    if f.get("support_low20"):
        d, v = f["support_low20"]
        out.append(f"- **20-session low:** {v:,.0f} on {day_label(d)}")
    if f.get("next_session"):
        out.append(f"- **Next session:** {datetime.strptime(f['next_session'], '%Y-%m-%d'):%A}, {day_label(f['next_session'])}")
    out.append("### Be cautious")
    if f["queried"]:
        out.append(f"- **DSE queries:** {', '.join(f['queried'][:4])} answered questions on unusual moves")
    worst = f["losers"][0] if f["losers"] else None
    if worst and worst["PCT_CHANGE"] <= -5:
        out.append(f"- **Sharp fall:** {worst['TRADING_CODE']} {signed(worst['PCT_CHANGE'])} on Tk {crore(worst['VALUE_MN'])} crore")
    if f["z_gainers"]:
        out.append(f"- **Z category:** {', '.join(f['z_gainers'])} among the top five gainers")
    out.append(f"- **Concentration:** ten stocks took {f['top10_share']:.0f}% of main-board trade")

    tone = "A broad advance" if f["adv"] > 1.5 * f["dec"] else "A broad decline" if f["dec"] > 1.5 * f["adv"] else "A mixed session"
    turn = f", with turnover {'up' if f['turnover_chg'] >= 0 else 'down'} {abs(f['turnover_chg']):.0f}%" if f["turnover_chg"] is not None else ""
    out.append(f"\n**Bottom line:** {tone}{turn} to Tk {f['turnover_mn'] / 10:,.0f} crore.")
    return "\n".join(out) + "\n"


def _span(v: dict[str, Any]) -> str:
    return f"{'in' if v['words'].startswith('the ') else 'over'} {v['words']}"


def _before(v: dict[str, Any]) -> str:
    return f"the {v['words'].removeprefix('the ')} before"


def period_brief(f: dict[str, Any]) -> dict[str, Any]:
    """The text of a longer period, in the form parse_brief() returns."""
    v, top = f["v"], f["sectors"][0]
    large = [s for s in f["sectors"] if s["share"] >= 3]
    best, worst = max(large, key=lambda s: s["move"]), min(large, key=lambda s: s["move"])
    span = _span(v)
    since = f" since {day_label(v['stock_from'])}" if not v["complete"] else ""
    p: dict[str, Any] = {"notes": [], "fixed": True}
    pct = v["dsex_pct"]
    if pct is not None:
        move = f"DSEX {'rises' if pct > 0 else 'falls'} {abs(pct):.1f}% {span}" if abs(pct) >= 0.1 else f"DSEX is little changed {span}"
        p["headline"] = f"{move} with {_lower(top['name'])} busiest"
        p["subhead"] = (f"DSEX moved {signed(f['dsex_chg'], 0, '')} points, from {v['dsex_base']:,.0f} on {day_label(v['base'])} to {v['dsex']:,.0f} on "
                        f"{day_label(v['to'])}. It rose in {v['up_days']} of {v['sessions']} sessions.")
    else:
        p["headline"], p["subhead"] = f"{top['name']} lead trade {span}", f"Turnover averaged Tk {crore(f['turnover_mn'])} crore a session."

    text = []
    if v["dsex_high"]:
        text.append(f"The highest close was {v['dsex_high'][1]:,.0f} on {day_label(v['dsex_high'][0])} and the lowest {v['dsex_low'][1]:,.0f} on {day_label(v['dsex_low'][0])}.")
    if v["turnover"]:
        text.append(f"Turnover averaged Tk {crore(v['turnover'])} crore a session"
                    + ("." if v["turnover_chg"] is None else ", about the same as in the period before." if abs(v["turnover_chg"]) < 1
                       else f", {'up' if v['turnover_chg'] >= 0 else 'down'} {abs(v['turnover_chg']):.0f}% on the period before."))
    if v["median"] is not None:
        text.append(f"The typical share moved {signed(v['median'])}{since}"
                    + (f", and {v['beat']:.0f}% of shares did better than DSEX." if v["beat"] is not None else "."))
    lead = "More shares rose than fell" if v["adv"] > v["dec"] else "More shares fell than rose" if v["dec"] > v["adv"] else "As many shares rose as fell"
    p["A"] = (f"{lead}, {max(v['adv'], v['dec'])} to {min(v['adv'], v['dec'])}{since}", " ".join(text))

    title = f"{best['name']} lead on price, {_lower(worst['name'])} lag" if best is not worst else f"{top['name']} take the largest share of trade"
    text = [f"{top['name']} made up {top['share']:.0f}% of main-board trade{since}."]
    text.append(f"Among the larger sectors, {_lower(best['name'])} moved {signed(best['move'])} and {_lower(worst['name'])} {signed(worst['move'])}.")
    shifts = [s for s in large if s["share_chg"] is not None]
    if shifts:
        up, down = max(shifts, key=lambda s: s["share_chg"]), min(shifts, key=lambda s: s["share_chg"])
        if up["share_chg"] >= 1 and down["share_chg"] <= -1:
            text.append(f"The share of trade grew most in {_lower(up['name'])} ({signed(up['share_chg'], 1, '')} points) and shrank most in {_lower(down['name'])} ({signed(down['share_chg'], 1, '')}).")
    text.append(f"Top gainers: {_movers_text(f['gainers'][:3])}. Weakest: {_movers_text(f['losers'][:2])}.")
    p["B"] = (title, " ".join(text))

    watch, caution = [], []
    if v["dsex_high"] and v["dsex_high"][1] > v["dsex"]:
        watch.append(f"**Resistance:** {v['dsex_high'][1]:,.0f}, the highest close of the period ({day_label(v['dsex_high'][0])})")
    elif f.get("resistance"):
        watch.append(f"**Resistance:** {f['resistance'][0]:,.0f}. DSEX closed at its highest of the period")
    if v["dsex_low"] and v["dsex_low"][1] < v["dsex"]:
        watch.append(f"**Support:** {v['dsex_low'][1]:,.0f}, the lowest close of the period ({day_label(v['dsex_low'][0])})")
    if v["above20"] is not None:
        watch.append(f"**Trend of shares:** {v['above20']:.0f}% are above their own 20-session average")
    if f.get("next_session"):
        watch.append(f"**Next session:** {datetime.strptime(f['next_session'], '%Y-%m-%d'):%A}, {day_label(f['next_session'])}")
    if pct is not None and v["median"] is not None and v["complete"] and pct > 0.5 and v["median"] < 0:
        caution.append("**Narrow advance:** DSEX rose while the typical share fell")
    if v["drawdown"] is not None and v["drawdown"] <= -1:
        caution.append(f"**Setbacks:** the largest fall from a peak was {signed(v['drawdown'])}")
    if f["gainers"] and f["gainers"][0]["PCT_CHANGE"] >= 25:
        g = f["gainers"][0]
        caution.append(f"**Fast rise:** {g['TRADING_CODE']} {signed(g['PCT_CHANGE'])}{since or ' ' + span}")
    if f["queried"]:
        more = len(f["queried"]) - 4
        caution.append(f"**DSE queries:** {', '.join(f['queried'][:4])}{f' and {more} more' if more > 0 else ''} answered questions on unusual moves")
    if f["z_gainers"]:
        caution.append(f"**Z category:** {', '.join(f['z_gainers'])} among the top five gainers")
    caution.append(f"**Concentration:** ten shares took {v['top10']:.0f}% of main-board trade")
    p["watch"], p["caution"] = watch, caution

    tone = "A broad advance" if v["adv"] > 1.5 * v["dec"] else "A broad decline" if v["dec"] > 1.5 * v["adv"] else "A mixed period"
    p["bottom"] = (f"{tone} among shares{since}" + (f", with DSEX {signed(pct)}" if pct is not None else "")
                   + f" and average turnover of Tk {f['turnover_mn'] / 10:,.0f} crore a session.")
    return p


def brief_for(f: dict[str, Any], markdown: str | None) -> dict[str, Any]:
    """The day's brief, or the period's own text. An AI brief covers one day, so it is not used for longer periods."""
    return complete_brief(markdown, f) if f["period"] == "daily" else period_brief(f)


# --------------------------------------------------------------------------- #
# Reading a brief
# --------------------------------------------------------------------------- #
def parse_brief(markdown: str) -> dict[str, Any]:
    body = re.split(r"\n---\s*\n(?=\s*<sub>)", markdown)[0]
    p: dict[str, Any] = {"notes": []}
    if m := re.search(r"^# +(.+)$", body, re.M):
        p["headline"] = m.group(1).strip()
    if m := re.search(r"^> +(.+)$", body, re.M):
        p["subhead"] = m.group(1).strip()
    if m := re.search(r"\*{0,2}Bottom line:?\*{0,2}:?\s*(.+)", body, re.I):
        p["bottom"] = m.group(1).strip()
        body = body.replace(m.group(0), "")
    if m := re.search(rf"_({NO_AI_MARK}.+?)_\s*$", body, re.M):
        p["no_ai"] = m.group(1)
    for block in re.split(r"^## +", body, flags=re.M)[1:]:
        title, _, text = block.partition("\n")
        letter = re.match(r"([ABC])[.):]\s*(.+)", title.strip())
        if letter and letter.group(1) in "AB":
            p[letter.group(1)] = (letter.group(2).strip(), text.strip())
        elif letter:
            for part in re.split(r"^### +", text, flags=re.M)[1:]:
                name, _, rest = part.partition("\n")
                items = [re.sub(r"^[-*•]\s+", "", ln.strip()) for ln in rest.splitlines() if re.match(r"\s*[-*•]\s+", ln)]
                if items:
                    p["caution" if "caut" in name.lower() else "watch"] = items
        elif text.strip():
            p["notes"].append((title.strip(), text.strip()))
    return p


def complete_brief(markdown: str | None, f: dict[str, Any]) -> dict[str, Any]:
    base = parse_brief(figures_brief(f))
    own = parse_brief(markdown or "")
    # Briefs in the old layout have none of the lettered sections; use the figures text for those.
    if "A" not in own and "B" not in own:
        own = {k: v for k, v in own.items() if k == "no_ai"}
    return {**base, **own}


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = """
<style>
.dse{--ink:#0e1a2b;--mut:#55647a;--blue:#1746c8;--navy:#10275f;--soft:#f1f5fb;--line:#d5deec;--up:#0b7a43;--down:#b3202c;
 font-family:Inter,'Segoe UI',system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1120px;margin:0 auto;
 border:1px solid var(--line);border-radius:10px;overflow:hidden;line-height:1.5}
.dse *{box-sizing:border-box}
.dse .hd{background:var(--navy);color:#fff;padding:22px 30px 20px;display:flex;justify-content:space-between;gap:12px 28px;align-items:flex-end;flex-wrap:wrap}
.dse .hd>div:first-child{flex:1 1 0;min-width:min(100%,430px)}
.dse .eye{font-size:13px;font-weight:600;color:#c3d1f0}
.dse .hl{font-size:30px;font-weight:800;line-height:1.18;margin:3px 0 5px;letter-spacing:-.4px;text-wrap:balance}
.dse .sub{font-size:15px;color:#dfe7f8}.dse .hd .up,.dse .hd .down{color:#fff;font-weight:700}
.dse .meta{font-size:13px;color:#c3d1f0;text-align:right}.dse .meta b{color:#fff}
.dse .in{padding:20px 30px 22px;display:flex;flex-direction:column;gap:18px}.dse .in>*{min-width:0}
.dse .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(215px,46%),1fr));gap:10px}
.dse .kpis.x5{grid-template-columns:repeat(auto-fit,minmax(min(172px,46%),1fr))}
.dse .kpis.x3{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.dse .kpis>div{background:var(--soft);border-radius:8px;padding:11px 16px;min-width:0}
.dse .kpis.q>div{background:#fff;border:1px solid var(--line)}
.dse .k{font-size:13px;font-weight:600;color:var(--mut)}
.dse .v{font-size:24px;font-weight:800;line-height:1.3;letter-spacing:-.2px}
.dse .kpis.q .v{font-size:20px}
.dse .v small{white-space:nowrap;font-size:13px;font-weight:700;margin-left:7px;letter-spacing:0}
.dse .n{font-size:13px;color:var(--mut)}
.dse .up{color:var(--up)}.dse .down{color:var(--down)}
.dse .gt{font-size:16px;font-weight:800;margin-bottom:8px;display:flex;justify-content:space-between;align-items:baseline;gap:4px 16px;flex-wrap:wrap}.dse .gt .n{font-weight:500}
.dse .note{border-left:4px solid #e0a000;background:#fdf7e7;border-radius:0 8px 8px 0;padding:9px 14px;font-size:14px}
.dse .sec{border-top:1px solid var(--line);padding-top:16px}
.dse .st{display:flex;align-items:center;gap:11px;font-size:19px;font-weight:800;margin-bottom:6px;line-height:1.25}
.dse .st i{font-style:normal;background:var(--navy);color:#fff;font-size:14px;min-width:28px;height:28px;border-radius:6px;
 display:grid;place-items:center}
.dse .tx{font-size:15.5px;max-width:92ch}
.dse details{margin-top:6px}.dse summary{cursor:pointer;font-size:14px;font-weight:700;color:var(--blue)}
.dse .two{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px;margin-top:14px}
.dse .thr{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px;margin-top:14px}
.dse .panel{border:1px solid var(--line);border-radius:8px;padding:12px 16px;min-width:0}
.dse .pt{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:14px;font-weight:800;margin-bottom:6px}.dse .pt .n{font-weight:500}
.dse svg{display:block;width:100%;height:auto}
.dse svg text{font-family:inherit;font-size:11.5px;fill:#55647a}
.dse svg text.s{fill:#0e1a2b;font-weight:700}
.dse .mr{display:grid;grid-template-columns:106px 1fr 58px;gap:9px;align-items:center;padding:4px 0;font-size:14px}
.dse .mr b{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.dse .mr u{display:block;height:10px;background:#e9eef6;border-radius:0 3px 3px 0;text-decoration:none}
.dse .mr u i{display:block;height:100%;border-radius:0 3px 3px 0}.dse .mr span{text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
.dse .br{display:flex;gap:2px;height:10px;margin:7px 0 4px}.dse .br i{display:block;min-width:3px}
.dse .br i:first-child{border-radius:3px 0 0 3px}.dse .br i:last-child{border-radius:0 3px 3px 0}
.dse .lh{font-size:14px;font-weight:800;color:var(--blue)}.dse .lh.c{color:var(--down)}
.dse ul{margin:4px 0 0;padding-left:18px;font-size:15px}.dse li{margin:3px 0}
.dse .bl{background:var(--soft);border-left:4px solid var(--blue);border-radius:0 8px 8px 0;padding:12px 16px;font-size:15.5px}
.dse .bl b.t{color:var(--blue);margin-right:12px}
.dse .ft{font-size:12.5px;color:var(--mut)}
.dse .scroll{overflow-x:auto}
.dse table{width:100%;border-collapse:collapse;font-size:14.5px;font-variant-numeric:tabular-nums}
.dse th{font-size:13px;color:var(--mut);text-align:right;padding:6px 10px;border-bottom:1.5px solid var(--navy);font-weight:700}
.dse td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
.dse th:first-child,.dse td:first-child{text-align:left;font-weight:700}
.dse td.b{width:170px;min-width:120px}
.dse .heat td{border-bottom:2px solid #fff;border-left:2px solid #fff;padding:7px 10px}.dse .heat td:first-child{border-left:0}
.dse .heat th.on{color:var(--ink);box-shadow:inset 0 -3px 0 var(--blue)}.dse .heat td.on{font-weight:800}
.dse .up-i{display:grid;grid-template-columns:64px 1fr;gap:12px;padding:9px 0;border-bottom:1px solid var(--line);font-size:15px}
.dse .up-i:last-child{border-bottom:0}
.dse .up-i .d{font-size:13px;font-weight:700;color:var(--mut);padding-top:1px;white-space:nowrap}
.dse .up-i a{color:var(--ink);font-weight:600;text-decoration:underline;text-decoration-color:#9db7ec;text-underline-offset:3px}
.dse .up-i p{margin:2px 0 0}
.dse .new{background:var(--blue);color:#fff;font-size:11.5px;font-weight:700;border-radius:4px;padding:1px 6px;margin-left:6px}
</style>
"""


def _rich(text: str) -> str:
    """Escape text, keep **bold**, and colour signed percentages."""
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w.])\+\d[\d,.]*\d?%", lambda m: f'<span class="up">{m.group(0)}</span>', t)
    return re.sub(r"(?<![\w.])[−-]\d[\d,.]*\d?%", lambda m: f'<span class="down">{m.group(0)}</span>', t)


def _paras(text: str) -> str:
    lines = [ln for ln in re.split(r"\n+", text) if ln.strip() and not re.fullmatch(r"[\s|:\-]+", ln)]
    return "<br>".join(_rich(re.sub(r"^\s*[-*•]\s+|^#+\s*", "", ln)) for ln in lines)


def _delta(v: float | None, text: str) -> str:
    if v is None:
        return ""
    mark, cls = ("▲", "up") if v > 0 else ("▼", "down") if v < 0 else ("■", "")
    return f'<small class="{cls}">{mark} {text}</small>'


def _anchor(x: float, width: float) -> str:
    return "start" if x < 45 else "end" if x > width - 45 else "middle"


def _date_marks(dates: list[str]) -> dict[int, str]:
    """Positions and labels for a date axis: months for a long span, days for a short one."""
    days = (datetime.strptime(dates[-1], "%Y-%m-%d") - datetime.strptime(dates[0], "%Y-%m-%d")).days
    if days > 75:
        starts = [i for i, d in enumerate(dates) if i and d[:7] != dates[i - 1][:7]]
        return {i: f"{datetime.strptime(dates[i], '%Y-%m-%d'):%b}" for i in starts[::2 if days > 200 else 1]}
    last, parts = len(dates) - 1, min(4, max(len(dates) - 1, 1))
    return {round(k * last / parts): day_label(dates[round(k * last / parts)]) for k in range(parts + 1)}


def line_svg(points: list[tuple[str, float]], start: str | None = None, h: int = 210) -> str:
    """DSEX closes. With a start date, earlier sessions are drawn pale, so the period stands out."""
    w, l, r, t, b = 470, 42, 14, 24, 24
    vals = [v for _, v in points]
    lo, hi = min(vals), max(vals)
    step = next(s for s in (10, 20, 50, 100, 200, 500, 1000, 2000) if (hi - lo) / s <= 4 or s == 2000)
    y0, y1 = (lo - (hi - lo) * 0.17), (hi + (hi - lo) * 0.08)
    x = lambda i: l + i * (w - l - r) / max(len(points) - 1, 1)  # noqa: E731
    y = lambda v: h - b - (v - y0) / ((y1 - y0) or 1) * (h - t - b)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="DSEX line chart">']
    tick = (int(y0 // step) + 1) * step
    while tick < y1:
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#e3e9f3"/>'
                   f'<text x="{l - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:,}</text>')
        tick += step
    first = max(next((i for i, (d, _) in enumerate(points) if d >= start), 0) - 1, 0) if start else 0  # from the close before the period
    path = lambda a, z: " ".join(f"{x(i):.1f},{y(vals[i]):.1f}" for i in range(a, z))  # noqa: E731
    last = len(points) - 1
    if first:
        out.append(f'<polyline points="{path(0, first + 1)}" fill="none" stroke="#9db7ec" stroke-width="2" stroke-linejoin="round"/>')
    out.append(f'<polygon points="{x(first):.1f},{h - b} {path(first, last + 1)} {x(last):.1f},{h - b}" fill="#1746c8" opacity=".1"/>'
               f'<polyline points="{path(first, last + 1)}" fill="none" stroke="#1746c8" stroke-width="2" stroke-linejoin="round"/>')
    last_x = -99.0
    for i, label in _date_marks([d for d, _ in points]).items():
        if x(i) - last_x > 40:
            last_x = x(i)
            out.append(f'<text x="{x(i):.1f}" y="{h - 7}" text-anchor="{_anchor(x(i), w)}">{label}</text>')
    marks = {last: f"{vals[-1]:,.0f}"}
    for i in ([first] if first else []) + [vals.index(hi), vals.index(lo)]:
        if all(abs(x(i) - x(j)) > 78 for j in marks):
            marks[i] = f"{vals[i]:,.0f} ({day_label(points[i][0])})"
    for i, label in marks.items():
        near = [y(u) for j, u in enumerate(vals) if abs(x(j) - x(i)) < (42 if i != last else 4)]  # keep the label clear of the line
        above, below = min(near) - 9, max(near) + 17
        at = below if i != last and below < h - b + 4 and (below - y(vals[i]) < y(vals[i]) - above or above < 12) else max(above, 12)
        out.append(f'<circle cx="{x(i):.1f}" cy="{y(vals[i]):.1f}" r="4.5" fill="#1746c8" stroke="#fff" stroke-width="2"/>'
                   f'<text class="s" paint-order="stroke" stroke="#fff" stroke-width="3" stroke-linejoin="round" x="{x(i):.1f}" y="{at:.1f}" text-anchor="{_anchor(x(i), w)}">{label}</text>')
    for i, (d, v) in enumerate(points):  # hover targets
        out.append(f'<rect x="{x(i) - 1:.1f}" y="{t}" width="3" height="{h - t - b}" fill="transparent"><title>{day_label(d, True)}: {v:,.2f}</title></rect>')
    return "".join(out) + "</svg>"


def bars_svg(points: list[tuple[str, float]], start: str | None = None, average: float | None = None, h: int = 210) -> str:
    """Turnover. Bars from the start date on are dark; without one, only the last bar is."""
    w, l, r, t, b = 470, 42, 10, 24, 24
    vals = [v for _, v in points]
    top = max(vals) * 1.08
    slot = (w - l - r) / len(points)
    bw = min(24.0, slot - 2)
    y = lambda v: h - b - v / top * (h - t - b)  # noqa: E731
    step = next(s for s in (50, 100, 200, 500, 1000, 2000, 5000) if top / s <= 4 or s == 5000)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Turnover bar chart">']
    for k in range(0, int(top // step) + 1):
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(k * step):.1f}" y2="{y(k * step):.1f}" stroke="#e3e9f3"/>'
                   f'<text x="{l - 6}" y="{y(k * step) + 4:.1f}" text-anchor="end">{k * step:,}</text>')
    labels = []  # drawn last, over the average line
    for i, (d, v) in enumerate(points):
        x0, y0 = l + i * slot + (slot - bw) / 2, y(v)
        last = i == len(points) - 1
        rad = min(4.0, bw / 2)
        dark = d >= start if start else last
        out.append(f'<path d="M{x0:.1f},{h - b} V{y0 + rad:.1f} Q{x0:.1f},{y0:.1f} {x0 + rad:.1f},{y0:.1f} H{x0 + bw - rad:.1f} '
                   f'Q{x0 + bw:.1f},{y0:.1f} {x0 + bw:.1f},{y0 + rad:.1f} V{h - b} Z" fill="{"#1746c8" if dark else "#9db7ec"}">'
                   f'<title>{day_label(d, True)}: Tk {v:,.1f} crore</title></path>')
        xc = x0 + bw / 2
        if last or (v == max(vals) and len(points) - i > 6):
            labels.append(f'<text class="s" paint-order="stroke" stroke="#fff" stroke-width="3" stroke-linejoin="round" x="{xc + (bw / 2 if last else 0):.1f}" y="{y0 - 6:.1f}" text-anchor="{"end" if last else _anchor(xc, w)}">{v:,.0f}</text>')
        if last or (i % 8 == 0 and len(points) - i > 5):
            out.append(f'<text x="{xc + (bw / 2 if last else 0):.1f}" y="{h - 7}" text-anchor="{"end" if last else _anchor(xc, w)}">{day_label(d)}</text>')
    avg = average or sum(vals) / len(vals)
    out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(avg):.1f}" y2="{y(avg):.1f}" stroke="#55647a" stroke-width="1.5" stroke-dasharray="6 4"/>')
    out += labels
    return "".join(out) + "</svg>"


CHART_MONTHS = {"weekly": 3, "half_month": 3, "monthly": 4, "quarterly": 7, "half_yearly": 12}


def chart_panels(f: dict[str, Any], height: int = 210) -> list[tuple[str, str, str]]:
    """Title, side note and SVG of each history chart that has enough data. Both show the time before the period too."""
    out, v, daily = [], f["v"], f["period"] == "daily"
    if daily:
        points, start, title = f.get("ytd") or [], None, f"DSEX, {f['date'][:4]} to date"
        note = f"{signed(f['ytd_pct'])} this year" if f.get("ytd_pct") is not None else ""
    else:
        since = f"{pd.Timestamp(f['date']) - pd.DateOffset(months=CHART_MONTHS[f['period']]):%Y-%m-%d}"
        points, start = [p for p in f["dsex_points"] if p[0] >= since], v["from"]
        title, note = "DSEX closes", f"{signed(v['dsex_pct'])} {_span(v)}" if v["dsex_pct"] is not None else ""
    if len(points) > 5:
        out.append((title, note, line_svg(points, start, height)))
    turnover = [(d, x / 10) for d, x in f["turnover_series"]]
    if len(turnover) > 2:
        if daily:
            turnover = turnover[-40:]
            avg, label = sum(x for _, x in turnover) / len(turnover), f"{len(turnover)}-session average"
        else:
            turnover = turnover[-max(33, v["sessions"]):]
            avg, label = (v["turnover"] or 0) / 10, "average of the period"
        unit = "Turnover, Tk crore"
        if len(turnover) > 45:  # too many bars to tell apart: one for each trading week, which starts on Sunday
            weeks = groupby(turnover, key=lambda p: f"{pd.Timestamp(p[0]).to_period('W-SAT')}")
            turnover = [(g[0][0], sum(x for _, x in g) / len(g)) for g in (list(rows) for _, rows in weeks)]
            unit = "Turnover by week, Tk crore a session"
        out.append((unit, f"dashed: {label}, {avg:,.0f}", bars_svg(turnover, start, avg, height)))
    return out


def diverging_svg(v: float, biggest: float) -> str:
    half = 100.0
    size = abs(v) / biggest * half if biggest else 0
    x0 = half if v >= 0 else half - size
    return (f'<svg viewBox="0 0 200 18" aria-hidden="true"><rect x="0" y="4" width="200" height="10" fill="#eef1f6"/>'
            f'<rect x="{x0:.1f}" y="2" width="{size:.1f}" height="14" rx="2" fill="#1746c8"/>'
            f'<line x1="100" x2="100" y1="0" y2="18" stroke="#0e1a2b" stroke-width="1.5"/></svg>')


def svg_to_images(page: str) -> str:
    """Streamlit removes inline SVG, so the dashboard shows the same charts as embedded images."""
    style = ("<style>text{font-family:Inter,'Segoe UI',system-ui,sans-serif;font-size:11.5px;fill:#55647a}"
             "text.s{fill:#0e1a2b;font-weight:700}</style>")

    def swap(m: re.Match) -> str:
        label = re.search(r'aria-label="([^"]*)"', m.group(1))
        svg = f'<svg xmlns="http://www.w3.org/2000/svg"{m.group(1)}>{style}{m.group(2)}</svg>'
        data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        return f'<img style="display:block;width:100%" alt="{label.group(1) if label else ""}" src="data:image/svg+xml;base64,{data}">'

    return re.sub(r"<svg([^>]*)>(.*?)</svg>", swap, page, flags=re.S)


def _squares(sizes: list[float], x: float, y: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
    """Rectangles with these areas, largest first, filling a box and kept as close to square as possible."""
    if not sizes:
        return []
    scale, side = w * h / sum(sizes), min(w, h)
    worst = lambda row: max(max(side ** 2 * a / sum(row) ** 2, sum(row) ** 2 / (side ** 2 * a)) for a in row)  # noqa: E731
    areas = [s * scale for s in sizes]
    n = 1
    while n < len(areas) and worst(areas[:n + 1]) <= worst(areas[:n]):
        n += 1
    row, thick, out, at = areas[:n], sum(areas[:n]) / side, [], 0.0
    for a in row:
        out.append((x, y + at, thick, a / thick) if w >= h else (x + at, y, a / thick, thick))
        at += a / thick
    return out + (_squares(sizes[n:], x + thick, y, w - thick, h) if w >= h else _squares(sizes[n:], x, y + thick, w, h - thick))


def sector_map(f: dict[str, Any]) -> str:
    """Each sector as a tile: its size is the share of trade, its colour the price change."""
    w, h = 1040, 330
    rows = [s for s in f["sectors"] if s["value"] > 0]
    limit = max(abs(s["move"]) for s in rows) or 1
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Map of sectors by share of trade and price change">']
    for s, (x, y, a, b) in zip(rows, _squares([s["value"] for s in rows], 0, 0, w, h)):
        depth = 0.10 + 0.42 * abs(s["move"]) / limit
        fill = "#0b7a43" if s["move"] > 0 else "#b3202c" if s["move"] < 0 else "#8a97a8"
        out.append(f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{max(a - 2, 1):.1f}" height="{max(b - 2, 1):.1f}" rx="3" fill="{fill}" fill-opacity="{depth:.2f}">'
                   f'<title>{html.escape(s["name"])}: {s["share"]:.1f}% of trade, {signed(s["move"], 2)}</title></rect>')
        lines = [s["name"]]
        if a < len(s["name"]) * 7.6 + 16 and " " in s["name"]:
            lines = s["name"].rsplit(" ", 1)
        if a > max(max(map(len, lines)) * 7.6 + 16, 88) and b > 28 + 16 * len(lines):
            out.append("".join(f'<text class="s" x="{x + 10:.1f}" y="{y + 21 + 16 * i:.1f}" style="font-size:13px">{html.escape(t)}</text>' for i, t in enumerate(lines))
                       + f'<text x="{x + 10:.1f}" y="{y + 21 + 16 * len(lines):.1f}" style="font-size:12px;fill:#0e1a2b">{signed(s["move"])} · {s["share"]:.0f}%</text>')
    return "".join(out) + "</svg>"


def _header(eye: str, title: str, sub: str, meta: str) -> str:
    return (f'<div class="hd"><div><div class="eye">{eye}</div><div class="hl">{title}</div>'
            + (f'<div class="sub">{sub}</div>' if sub else "") + f'</div><div class="meta">{meta}</div></div>')


def _frame(header: str, *body: str) -> str:
    return f'<div class="dse">{header}<div class="in">{"".join(body)}</div></div>'


def span_label(f: dict[str, Any]) -> str:
    """The session of a daily page, or the first and last session of a period."""
    v = f["v"]
    if f["period"] == "daily":
        return f"{datetime.strptime(f['date'], '%Y-%m-%d'):%A}, {day_label(f['date'], True)}"
    return f"{day_label(v['from'], v['from'][:4] != v['to'][:4])} to {day_label(v['to'], True)}"


def _meta(f: dict[str, Any]) -> str:
    v = f["v"]
    if f["period"] == "daily":
        return f"<b>{span_label(f)}</b>" + (f"<br>Change is from {day_label(f['prev_date'])}" if f["prev_date"] else "")
    return f"<b>{span_label(f)}</b><br>{v['sessions']} sessions" + (f", change from the {day_label(v['base'])} close" if v["base"] else "")


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def kpis(f: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every KPI that has data, by key. label and value are text; chg is a signed % change or None; note explains the figure."""
    v, daily = f["v"], f["period"] == "daily"
    part = f"{v['market_days']} of {v['sessions']} sessions" if v["market_days"] < v["sessions"] else ""
    before = "on the session before" if daily else f"on {_before(v)}"
    out: dict[str, dict[str, Any]] = {}

    def add(key: str, label: str, value: str, note: str = "", chg: float | None = None, tone: float | None = None) -> None:
        out[key] = {"label": label, "value": value, "note": note, "chg": chg, "tone": tone}

    if f.get("dsex") is not None:
        add("dsex", "DSEX", f"{f['dsex']:,.2f}", f"{signed(f['dsex_chg'], 2, '')} points" if f.get("dsex_chg") is not None else "", f.get("dsex_pct"))
    chg = f["turnover_chg"]
    add("turnover", "Turnover, Tk crore" if daily else "Average turnover, Tk crore", crore(f["turnover_mn"]), part or (before if chg is not None else "no earlier period to compare"), chg)
    if f.get("mcap"):
        add("mcap", "Market value, Tk lakh crore", f"{f['mcap'] / 1e6:,.2f}", "all listed securities", f["mcap_pct"])
    for key, label in (("ds30", "DS30 (large companies)"), ("dses", "DSES (Shariah)")):
        if f.get(key) is not None:
            add(key, label, f"{f[key]:,.2f}", "", f[f"{key}_pct"])
    if f["trades"]:
        add("trades", "Trades" if daily else "Average trades", f"{f['trades']:,.0f}", part or (before if f["trades_pct"] is not None else ""), f["trades_pct"])
    if f.get("ytd_pct") is not None:
        add("ytd", "DSEX this year", signed(f["ytd_pct"]), f"from {f['ytd'][0][1]:,.0f}", tone=f["ytd_pct"])

    if v["median"] is not None:
        add("median", "Typical share", signed(v["median"], 2), "median price change" + (f" since {day_label(v['stock_from'])}" if not v["complete"] else ""), tone=v["median"])
    if v["beat"] is not None:
        add("beat", "Shares ahead of DSEX", f"{v['beat']:.0f}%", "of main-board shares")
    if v["money_up"] is not None:
        add("money", "Trade in rising shares", f"{v['money_up']:.0f}%", "the rest was in falling shares")
    add("top10", "Ten busiest shares", f"{v['top10']:.0f}%", "of main-board trade")
    if v["above20"] is not None:
        add("above20", "Above 20-session average", f"{v['above20']:.0f}%", f"of shares, on {day_label(f['date'])}")
    if v["volatility"] is not None:
        add("volatility", "DSEX volatility", f"{v['volatility']:.1f}%", f"a year, from {v['volatility_days']} sessions")
    if v.get("at_limit"):
        up, down = v["at_limit"]
        add("limit", "At the daily price limit", f"{up} up, {down} down", "or within 0.3 points of it")
    if not daily and v["drawdown"] is not None:
        add("drawdown", "Largest fall from a peak", signed(v["drawdown"]), f"DSEX rose on {v['up_days']} days, fell on {v['down_days']}")
    if v["velocity"]:
        add("velocity", "Turnover rate", f"{v['velocity']:.0f}%", "of market value, yearly pace")
    if v["ticket"]:
        add("ticket", "Average trade", f"Tk {v['ticket']:,.0f}", "value of one trade")
    if f["bo"]:
        b = f["bo"]
        add("bo", "Investor (BO) accounts", f"{b['count'] / 1e5:,.2f} lakh", f"CDBL, {day_label(b['date'], True)}" + (f"; change since {day_label(b['since'], True)}" if b["since"] else ""), b["chg"])
    if f["pe"]:
        add("pe", "Market P/E", f"{f['pe'][0]:.1f}", f"{f['pe'][1]} profitable companies, audited EPS")
    return out


def _tile(k: dict[str, Any]) -> str:
    tone = "" if not k["tone"] else "up" if k["tone"] > 0 else "down"
    delta = _delta(k["chg"], f"{abs(k['chg']):.2f}%") if k["chg"] is not None else ""
    return (f'<div><div class="k">{k["label"]}</div><div class="v {tone}">{k["value"]}{delta}</div>'
            f'<div class="n">{k["note"] or "&nbsp;"}</div></div>')


def breadth_bar(f: dict[str, Any]) -> str:
    parts = ((f["adv"], "#0b7a43"), (f["unch"], "#b6c0cf"), (f["dec"], "#b3202c"))
    return '<div class="br">' + "".join(f'<i style="flex:{n} 1 0;background:{c}"></i>' for n, c in parts if n) + "</div>"


HEADLINE_KPIS = ("dsex", "turnover", "mcap", "ds30", "dses", "trades", "ytd")
HEALTH_KPIS = ("median", "beat", "money", "top10", "above20", "volatility", "drawdown", "limit", "bo", "pe", "velocity", "ticket")  # the first eight with data, or ten


def _cell(x: float | None, limit: float, on: bool, nd: int = 1) -> str:
    """A table cell shaded by size. The sign is printed, so the colour is never the only cue."""
    if x is None:
        return f'<td class="n{" on" if on else ""}">–</td>'
    depth = min(abs(x) / limit, 1) * 0.34 if limit else 0
    rgb = "11,122,67" if x > 0 else "179,32,44"
    return f'<td class="{"on" if on else ""}" style="background:rgba({rgb},{depth:.2f})">{signed(x, nd)}</td>'


def heat_table(f: dict[str, Any], first: str, rows: list[tuple[str, list[float | None]]], nd: int = 1) -> str:
    """One row per index or sector, one column per period. Each column has its own shading scale."""
    keys = list(f["periods"])
    limits = [max((abs(r[1][i]) for r in rows if r[1][i] is not None), default=0) for i in range(len(keys))]
    head = "".join(f'<th class="{"on" if k == f["period"] else ""}">{market_period.PERIODS[k][0]}</th>' for k in keys)
    body = "".join(f"<tr><td>{html.escape(name)}</td>" + "".join(_cell(x, limits[i], keys[i] == f["period"], nd) for i, x in enumerate(values)) + "</tr>"
                   for name, values in rows)
    return f'<div class="scroll"><table class="heat"><thead><tr><th>{first}</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def performance_rows(f: dict[str, Any]) -> list[tuple[str, list[float | None]]]:
    rows = [(name, [p[key] for p in f["periods"].values()]) for name, key in
            (("DSEX", "dsex_pct"), ("DS30", "ds30_pct"), ("DSES", "dses_pct"), ("Market value", "mcap_pct"))]
    rows.append(("Typical share", [p["median"] if p["complete"] else None for p in f["periods"].values()]))
    return [r for r in rows if any(x is not None for x in r[1])]


def sector_rows(f: dict[str, Any], count: int = 10) -> list[tuple[str, list[float | None]]]:
    by_period = [{s["code"]: s["move"] for s in p["sectors"]} if p["complete"] else {} for p in f["periods"].values()]
    return [(s["name"], [moves.get(s["code"]) for moves in by_period]) for s in [s for s in f["sectors"] if s["value"] > 0][:count]]


def _value_panels(f: dict[str, Any]) -> str:
    if not f["value_movers"]:
        return ""
    up, down = f["value_movers"]
    return (f'<div class="two">{_movers_panel("Lifted the market most", "Tk crore of market value", up, "ADDED_MN")}'
            f'{_movers_panel("Weighed on the market most", "Tk crore of market value", down, "ADDED_MN")}</div>')


def _movers_panel(title: str, note: str, rows: list[dict], key: str) -> str:
    top = max((abs(r[key]) for r in rows), default=0) or 1
    body = ""
    for r in rows:
        x = r[key]
        colour = "#9db7ec" if key == "VALUE_MN" else "#0b7a43" if x >= 0 else "#b3202c"
        text = crore(x) if key == "VALUE_MN" else signed(x / 10, 0, "") if key == "ADDED_MN" else f'<span class="{"up" if x > 0 else "down" if x < 0 else ""}">{signed(x)}</span>'
        body += (f'<div class="mr"><b>{html.escape(r["TRADING_CODE"])}</b><u><i style="width:{max(abs(x) / top * 100, 1):.1f}%;background:{colour}"></i></u><span>{text}</span></div>')
    return f'<div class="panel"><div class="pt"><span>{title}</span><span class="n">{note}</span></div>{body}</div>'


def _long(text: str) -> str:
    """Long AI text: the first sentences, and the rest behind a control."""
    parts = re.split(r"(?<=[a-z)%][.!])\s+(?=[A-Z])", text)
    lead = 2 if len(" ".join(parts[:2])) < 420 else 1
    if len(text) < 480 or len(parts) <= lead:
        return f'<div class="tx">{_paras(text)}</div>'
    return f'<div class="tx">{_paras(" ".join(parts[:lead]))}</div><details><summary>Read more</summary><div class="tx">{_paras(" ".join(parts[lead:]))}</div></details>'


def _footer(text: str) -> str:
    return f'<div class="ft">{text} For information only, not a recommendation to buy or sell any security.</div>'


def commentary_html(f: dict[str, Any], markdown: str | None) -> str:
    p, v, daily = brief_for(f, markdown), f["v"], f["period"] == "daily"
    numbers = kpis(f)
    late = "" if v["complete"] else f" since {day_label(v['stock_from'])}"
    breadth = (f'<div><div class="k">Shares that rose / fell{late}</div><div class="v"><span class="up">{f["adv"]}</span> / <span class="down">{f["dec"]}</span></div>'
               f'{breadth_bar(f)}</div>')
    tiles = [_tile(numbers[k]) for k in HEADLINE_KPIS if k in numbers]
    tiles.insert(min(3, len(tiles)), breadth)
    shown = [k for k in HEALTH_KPIS if k in numbers]
    shown = shown[:10 if len(shown) >= 10 else 8]
    health = "".join(_tile(numbers[k]) for k in shown)
    charts = "".join(f'<div class="panel"><div class="pt"><span>{t}</span><span class="n">{n}</span></div>{svg}</div>' for t, n, svg in chart_panels(f))
    lists = lambda items: "".join(f"<li>{_rich(i)}</li>" for i in items[:5])  # noqa: E731
    notes = "".join(f'<details><summary>{_rich(title)}</summary><div class="tx">{_paras(text)}</div></details>' for title, text in p["notes"])
    note = html.escape(p["no_ai"]) if p.get("no_ai") else "The text is written from the figures by fixed rules." if p.get("fixed") else ""
    if (model := re.search(r"· model: ([^·]+) ·", markdown or "")) and not note:
        note = f"Text written by an AI model, {html.escape(model.group(1))}, and not reviewed. The tiles, tables and charts are calculated from DSE data."
    gap = coverage_note(f)
    bo = f' BO accounts: CDBL data, <a href="{html.escape(f["bo"]["url"])}" target="_blank" rel="noopener">source</a>.' if f["bo"] else ""
    if f["pe"]:
        bo += " Market P/E is our own estimate and leaves out companies that made a loss."
    if f["accounts_from"] and (f["pe"] or f["value_movers"]):
        bo += f" Its company figures, and those behind the shares that lifted or weighed on the market, were stored on {day_label(f['accounts_from'], True)}." if f["pe"] else f" Share counts were stored on {day_label(f['accounts_from'], True)}."
    since = f"since {day_label(v['stock_from'])}" if not v["complete"] else "on the day" if daily else span_label(f)
    return _frame(
        _header(f"{v['title']} market commentary · DSE", html.escape(p["headline"]), _rich(p["subhead"]), _meta(f)),
        f'<div class="note">{gap}</div>' if gap else "",
        f'<div class="kpis">{"".join(tiles)}</div>',
        f'<div><div class="gt">Performance by period<span class="n">change to {day_label(f["date"])}; a dash means too few sessions are stored</span></div>'
        f'{heat_table(f, "", performance_rows(f))}</div>',
        f'<div class="sec"><div class="st"><i>A</i>{_rich(p["A"][0])}</div>{_long(p["A"][1])}<div class="two">{charts}</div></div>',
        f'<div><div class="gt">Market health<span class="n">how widely and how fast the market moved</span></div><div class="kpis q{" x5" if len(shown) == 10 else ""}">{health}</div></div>',
        f'<div class="sec"><div class="st"><i>B</i>{_rich(p["B"][0])}</div>{_long(p["B"][1])}<div class="thr">'
        f'{_movers_panel("Top gainers", since, f["gainers"], "PCT_CHANGE")}{_movers_panel("Weakest", since, f["losers"], "PCT_CHANGE")}'
        f'{_movers_panel("Most traded", "Tk crore" if daily else "Tk crore a session", f["active"], "VALUE_MN")}</div>{_value_panels(f)}</div>',
        f'<div class="sec"><div class="st"><i>C</i>What to watch</div><div class="two" style="margin-top:6px">'
        f'<div><div class="lh">Watch</div><ul>{lists(p.get("watch", []))}</ul></div>'
        f'<div><div class="lh c">Be cautious</div><ul>{lists(p.get("caution", []))}</ul></div></div></div>',
        f'<div class="bl"><b class="t">Bottom line</b>{_rich(p["bottom"])}</div>', f"<div>{notes}</div>" if notes else "",
        _footer(f"{note} Source: Dhaka Stock Exchange. Turnover, trades and indices cover the whole exchange; "
                + ("sector and share figures cover the main board." if daily else "share counts, sector and share figures cover the main board. Dividends are not included in price changes.") + bo))


def sectors_html(f: dict[str, Any]) -> str:
    v, daily = f["v"], f["period"] == "daily"
    rows = [s for s in f["sectors"] if s["value"] > 0]
    shown, rest = rows[:10], rows[10:]
    has_prev = shown[0]["chg_mn"] is not None
    biggest = max((abs(s["share_chg"]) for s in shown if s["share_chg"] is not None), default=0)
    change = lambda s: f"<td>{signed(s['chg_mn'] / 10, 1, '')}</td>" if has_prev else ""  # noqa: E731
    body = ""
    for s in shown:
        body += (f'<tr><td>{html.escape(s["name"])}</td><td>{s["share"]:.1f}%</td><td>{crore(s["value"])}</td>{change(s)}')
        if has_prev:
            body += f'<td class="b">{diverging_svg(s["share_chg"], biggest)}</td><td>{signed(s["share_chg"], 1, "")}</td>'
        body += (f'<td><span class="up">{s["adv"]}</span> / <span class="down">{s["dec"]}</span></td>'
                 f'<td class="{"up" if s["move"] > 0 else "down" if s["move"] < 0 else ""}">{signed(s["move"], 2)}</td></tr>')
    if rest:
        total = lambda key: sum(s[key] for s in rest)  # noqa: E731
        body += (f'<tr><td>{len(rest)} other sectors</td><td>{total("share"):.1f}%</td><td>{crore(total("value"))}</td>'
                 + (f'<td>{signed(total("chg_mn") / 10, 1, "")}</td><td></td><td>{signed(total("share_chg"), 1, "")}</td>' if has_prev else "")
                 + f'<td>{total("adv")} / {total("dec")}</td><td></td></tr>')

    large = [s for s in shown if s["share"] >= 3] or shown
    top, best, worst = shown[0], max(large, key=lambda s: s["move"]), min(large, key=lambda s: s["move"])
    up = sum(1 for s in rows if s["move"] > 0)
    tile = lambda label, value, note: f'<div><div class="k">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>'  # noqa: E731
    tiles = [tile("Main-board turnover", f'Tk {crore(f["main_board_mn"])} cr', f'{"" if daily else "a session, "}plus {crore(f["off_board_mn"])} cr off the main board'),
             tile("Largest sector", html.escape(top["name"]), f'{top["share"]:.1f}% of main-board trade'),
             tile("Sectors that rose", f"{up} of {len(rows)}", "by average price change"),
             tile("Three largest sectors", f'{sum(s["share"] for s in shown[:3]):.0f}%', "of main-board trade"),
             tile("Strongest price change", html.escape(best["name"]), f'<span class="{"up" if best["move"] > 0 else "down"}">{signed(best["move"], 2)}</span>, among larger sectors'),
             tile("Weakest price change", html.escape(worst["name"]), f'<span class="{"up" if worst["move"] > 0 else "down"}">{signed(worst["move"], 2)}</span>, among larger sectors')]
    take = f"{top['name']} led with {top['share']:.0f}% of trade. "
    title = "Sector flows: where trade went"
    if has_prev:
        gain, loss = max(shown, key=lambda s: s["share_chg"]), min(shown, key=lambda s: s["share_chg"])
        points = lambda s: f"{signed(s['share_chg'], 1, '')} points, to {s['share']:.1f}%"  # noqa: E731
        tiles += [tile("Gained most share of trade", html.escape(gain["name"]), points(gain)), tile("Lost most share of trade", html.escape(loss["name"]), points(loss))]
        if gain["share_chg"] >= 1 and loss["share_chg"] <= -1:
            title = f"Trade shifts from {_lower(loss['name'])} to {_lower(gain['name'])}"
            take += (f"{gain['name']} gained the most share of trade ({signed(gain['share_chg'], 1, '')} points) and {_lower(loss['name'])} lost the most ({signed(loss['share_chg'], 1, '')}). ")
    take += f"On price, {_lower(best['name'])} did best among the larger sectors at {signed(best['move'])}" + (f", and {_lower(worst['name'])} worst at {signed(worst['move'])}." if worst is not best else ".")
    against = (day_label(v["base"]) if daily else _before(v)) if v["base"] else ""
    head = ("<tr><th>Sector</th><th>Share of trade</th><th>Tk crore" + ("" if daily else " a session") + "</th>"
            + ('<th>Change, Tk crore</th><th style="text-align:center">Change in share</th><th>Points</th>' if has_prev else "") + "<th>Rose / fell</th><th>Price change*</th></tr>")
    gap = coverage_note(f)
    return _frame(
        _header(f"{v['title']} sector flows · DSE", title, "", _meta(f)),
        f'<div class="note">{gap}</div>' if gap else "", f'<div class="kpis{" x3" if len(tiles) == 6 else ""}">{"".join(tiles)}</div>',
        f'<div><div class="gt">Sector map<span class="n">size: share of trade; colour: price change*, green up and red down</span></div>{sector_map(f)}</div>',
        f'<div><div class="gt">Trade and price by sector<span class="n">{f"changes are against {against}" if has_prev else "no earlier period is stored to compare with"}</span></div>'
        f'<div class="scroll"><table><thead>{head}</thead><tbody>{body}</tbody></table></div></div>',
        f'<div><div class="gt">Price change by period*<span class="n">shaded within each column; a dash means too few sessions are stored</span></div>{heat_table(f, "Sector", sector_rows(f))}</div>',
        f'<div class="bl"><b class="t">Takeaway</b>{_rich(take)}</div>',
        _footer("*Average price change of the sector's shares, weighted by each share's trade value. Main board only. Every trade has a buyer and a seller, so this "
                "shows where trading was busiest, not net buying. Source: Dhaka Stock Exchange."))


def figures_csv(f: dict[str, Any]) -> str:
    """The period's KPIs, performance and sectors as one table, for a spreadsheet."""
    v = f["v"]
    rows = [["Period", v["name"], f"{v['from']} to {v['to']}"], ["Sessions", v["sessions"], coverage_note(f)], ["Shares rose / unchanged / fell", f"{f['adv']} / {f['unch']} / {f['dec']}", ""]]
    rows += [[k["label"], k["value"], "; ".join(t for t in (signed(k["chg"], 2) if k["chg"] is not None else "", k["note"]) if t)] for k in kpis(f).values()]
    rows += [[], ["Price change, %", *(market_period.PERIODS[k][0] for k in f["periods"])]]
    rows += [[name, *("" if x is None else round(x, 2) for x in values)] for name, values in performance_rows(f) + sector_rows(f, 99)]
    rows += [[], ["Sector", "Share of trade, %", "Tk crore a session", "Change in share, points", "Rose", "Fell", "Price change, %"]]
    rows += [[s["name"], round(s["share"], 2), round(s["value"] / 10, 2), "" if s["share_chg"] is None else round(s["share_chg"], 2), s["adv"], s["dec"], round(s["move"], 2)] for s in f["sectors"]]
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def _update_item(row: dict, new_from: str) -> str:
    badge = '<span class="new">New</span>' if row["DATE"] >= new_from else ""
    text = row["NOTE"] or row["DETAILS"]
    return (f'<div class="up-i"><div class="d">{day_label(row["DATE"])}</div><div>'
            f'<a href="{html.escape(row["URL"])}" target="_blank" rel="noopener">{html.escape(row["TITLE"])}</a>{badge}'
            f'<div class="n">{row["SOURCE"]} · {html.escape(row["KIND"])}</div>'
            + (f"<p>{html.escape(text)}</p>" if text else "") + "</div></div>")


def regulatory_html(date: str, days: int = 30) -> str:
    """BSEC and DSE updates in the days up to a date, and the latest public offers."""
    updates, offers, status = regulatory.load()
    day = datetime.strptime(date, "%Y-%m-%d")
    since, new_from = (f"{day - timedelta(days=n):%Y-%m-%d}" for n in (days, 3))
    updates, offers = updates[updates["DATE"] <= date], offers[offers["DATE"] <= date]
    recent = updates[updates["DATE"] >= since]
    offer_news = recent["DETAILS"].str.contains(r"Mentions .*(?:IPO|QIO|rights issue)")
    drafts = updates[updates["KIND"] == "Draft rule"]
    due = pd.to_datetime(drafts["DETAILS"].str.replace("Comments due by ", ""), format="%d %B, %Y", errors="coerce")
    drafts = drafts[(due >= day) | (drafts["DATE"] >= since)]
    press = recent["KIND"] == "Press release"
    rules = recent[~press & (recent["KIND"] != "Draft rule")]

    def section(letter: str, title: str, rows: pd.DataFrame, empty: str, after: str = "") -> str:
        items = "".join(_update_item(r, new_from) for r in rows.head(12).to_dict("records"))
        return (f'<div class="sec"><div class="st"><i>{letter}</i>{title}</div>'
                f'{items or f"<div class=n>{empty}</div>"}{after}</div>')

    body = "".join(
        f'<tr><td>{html.escape(o["COMPANY"])}</td><td>{html.escape(o["TYPE"])}</td><td>{day_label(o["DATE"], True)}</td>'
        f'<td>{day_label(o["OPEN"], True) if o["OPEN"] else ""}</td><td>{day_label(o["CLOSE"], True) if o["CLOSE"] else ""}</td>'
        f'<td>{html.escape(o["AMOUNT_CRORE"])}</td></tr>' for o in offers.head(6).to_dict("records"))
    table = (f'<div class="lh" style="margin-top:14px">Latest entries in BSEC\'s own offer lists</div><div class="scroll"><table><thead><tr><th>Company</th><th>Type</th>'
             f'<th>Consent</th><th>Opens</th><th>Closes</th><th>Tk crore</th></tr></thead><tbody>{body}</tbody></table></div>'
             '<div class="n" style="margin-top:6px">BSEC adds a company here some time after giving consent, so new approvals show up first in the press releases above. '
             "Applications still under review are not published.</div>") if body else ""
    failed = [name for name, s in status.items() if not s.get("ok")]
    read = max((s.get("last_read", "") for s in status.values()), default="")
    warn = f'<div class="bl"><b class="t">Not updated</b>{html.escape(", ".join(failed))} could not be read in the last run. Older entries are shown.</div>' if failed else ""
    return _frame(
        _header("Regulatory updates · BSEC and DSE", "Rules, approvals and public offers",
                f"{len(rules)} rules, orders and approvals and {int(press.sum())} press releases in the last {days} days",
                f"Up to <b>{day_label(date, True)}</b>" + (f"<br>Sources read {read}" if read else "")),
        warn
        + section("A", "IPOs, QIOs and rights issues", recent[press & offer_news], f"No press release mentioned one in the last {days} days.", table)
        + section("B", "New rules, orders and approvals", rules, f"None in the last {days} days.")
        + section("C", "Draft rules", drafts, "No draft is open for comment.")
        + section("D", "Other press releases", recent[press & ~offer_news], f"None in the last {days} days.")
        + '<div class="ft">Source: Bangladesh Securities and Exchange Commission and Dhaka Stock Exchange. English summaries are not official; the linked document is. '
        "Most press releases are scanned in Bangla, and names in them are picked out by text recognition, which can miss or misread some.</div>")


def save_page(trades: pd.DataFrame, news: pd.DataFrame, date: str, markdown: str) -> Path:
    f = build_view(trades, news, date)
    latest = date == trades["DATE"].max()
    reg_date = regulatory.dhaka_now().strftime("%Y-%m-%d") if latest else date  # updates also come out between sessions
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>DSE daily report {date}</title>{CSS}<style>body{{margin:0;padding:24px 12px;background:#e6ebf3}}.dse+.dse{{margin-top:24px}}"
            f"@media print{{body{{background:#fff;padding:0}}}}</style></head><body>{commentary_html(f, markdown)}{sectors_html(f)}{regulatory_html(reg_date)}</body></html>")
    PAGE_DIR.mkdir(exist_ok=True)
    path = PAGE_DIR / f"daily_report_{date}.html"
    path.write_text(page, encoding="utf-8")
    (PAGE_DIR / "daily_report.html").write_text(page, encoding="utf-8")
    return path
