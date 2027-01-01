"""
infographic.py - Market infographic for a day or a longer period, as PDF, Word and PNG, on one page or two.

    python infographic.py                     # latest session, both versions, all formats
    python infographic.py --date 2026-12-29 --pages 1 --formats pdf png
    python infographic.py --period weekly     # also half_month, monthly, quarterly, half_yearly, or all

It uses the same stored data and the same calculations as the dashboard (market_view.build_view)
and needs no AI model. Files go to dashboard_output/, which is not tracked in git.

Drawing uses a Chromium browser that is already on the computer: Edge on Windows, Chrome or
Chromium elsewhere. Set BROWSER_PATH if it is installed in an unusual place.
"""

from __future__ import annotations

import argparse
import html
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

import market_period
import market_view as mv
import regulatory

log = logging.getLogger("infographic")
FORMATS = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "png": "image/png",
}
PAGES = {1: "1 page (summary)", 2: "2 pages (full report)"}
PAGE_W, PAGE_H = 794, 1123  # A4 at 96 dpi
REG_DAYS = 30
SECTORS = 6
FLAT, TALL = 165, 168  # height of the charts on the one-page and the two-page version
TOP = 5  # rows in the one-page sector list
BRIEF_ITEMS = 3  # news, updates and watch points on the one-page version
NAVY = "#10275f"
BLUE, GREEN, RED, ORANGE = "#1746c8", "#0b7a43", "#b3202c", "#a4521a"

# (topic, words in the title, rank). The first match wins; rank 1 is shown first and rank None is only counted.
NEWS_TOPICS = (
    ("Fund net asset values", r"\bNAV\b", None),
    ("Credit ratings", r"credit rating", 9),
    ("Queries on unusual moves", r"query|unusual", 2),
    ("Trading dates", r"record date|spot news|price limit", None),
    ("Dividend payments made", r"disburse", 8),
    ("Dividends and results", r"dividend|\bEPS\b|earnings|financial statement|interim audit", 1),
    ("Use of IPO money", r"IPO proceeds", 8),  # a routine monthly report
    ("Auditor remarks", r"qualified opinion|emphasis of matter|going concern|auditor", 3),
    ("Bonds and capital raising", r"bond|sukuk|rights|\bIPO\b|certificate|coupon|BSEC", 4),
    ("Sponsor, director shares", r"sponsor|director.*(?:share|buy|sale)|(?:share|buy|sale).*director|share transfer|transfer (?:of shares|intention)", 5),
    ("AGMs and EGMs", r"\b[AE]GM\b", 6),
)
OTHER_TOPIC = ("Other company news", "", 7)


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #
def short(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def pick_news(trades: pd.DataFrame, news: pd.DataFrame, date: str, limit: int = 6, since: str | None = None) -> dict[str, Any]:
    """The main company disclosures of the day, or of the time since a date, and how many there were on each topic."""
    out: dict[str, Any] = {"items": [], "topics": [], "total": 0}
    if news.empty:
        return out
    # Exchange-wide messages and broker notices repeat every day and are not about a listed company.
    since = since or date
    day = news[(news["DATE"] >= since) & (news["DATE"] <= date) & ~news["TRADING_CODE"].isin(["EXCH", "REGL", ""])
               & ~news["TITLE"].str.contains(r"^(?:DSE|BSEC) NEWS|Authorized Representative", case=False)]
    before = news[news["DATE"] < since]
    if len(before):  # some notices are sent again every session
        last = before[before["DATE"] == before["DATE"].max()]
        day = day[~day["TITLE"].isin(set(last["TITLE"]) - set(last.loc[last["TITLE"].str.contains(r"\bNAV\b"), "TITLE"]))]
    if since < date:  # the same notice on several days counts once, apart from fund values, which change
        day = day[~day.duplicated(["TRADING_CODE", "TITLE"], keep="last") | day["TITLE"].str.contains(r"\bNAV\b")]
    value = trades[(trades["DATE"] >= since) & (trades["DATE"] <= date)].groupby("TRADING_CODE")["VALUE_MN"].sum()
    counts: dict[str, int] = {}
    ranked = []
    for row in day.to_dict("records"):
        title = re.sub(r"^[^:]{1,14}:\s*", "", row["TITLE"]).strip()
        topic, _, rank = next((t for t in NEWS_TOPICS if re.search(t[1], title, re.I)), OTHER_TOPIC)
        if re.match(r"\s*\(Cont", row["NEWS"]):
            continue
        counts[topic] = counts.get(topic, 0) + 1
        if rank is not None:
            ranked.append((rank, -value.get(row["TRADING_CODE"], 0.0), row["TIME"], row["TRADING_CODE"], title, row["NEWS"]))
    seen: set[str] = set()
    for _, _, _, code, title, text in sorted(ranked):
        if code not in seen and len(out["items"]) < limit:
            seen.add(code)
            out["items"].append({"code": code, "title": short(title, 80), "text": short(text, 210)})
    out["total"] = sum(counts.values())
    counts.pop(OTHER_TOPIC[0], None)
    out["topics"] = sorted(counts.items(), key=lambda t: -t[1])[:5]
    if rest := out["total"] - sum(n for _, n in out["topics"]):  # so that the counts add up to the total
        out["topics"].append((OTHER_TOPIC[0], rest))
    return out


def pick_regulatory(date: str, limit: int = 6, days: int = REG_DAYS) -> dict[str, Any]:
    """Recent BSEC and DSE updates: rules and summarised releases before releases with only a title."""
    updates, _, status = regulatory.load()
    since = f"{datetime.strptime(date, '%Y-%m-%d') - timedelta(days=days):%Y-%m-%d}"
    recent = updates[(updates["DATE"] <= date) & (updates["DATE"] >= since)]
    rows = []
    for r in recent.to_dict("records"):
        text = r["NOTE"] or r["DETAILS"]
        bangla = re.search(r"[\u0980-\u09ff]", r["TITLE"])
        rows.append({"date": r["DATE"], "source": f"{r['SOURCE']} · {r['KIND']}", "url": r["URL"],
                     "title": short(text if bangla and text else r["TITLE"], 190),
                     "text": "" if bangla else short(text, 180),
                     "useful": bool(text) or r["KIND"] != "Press release"})
    best = sorted(rows, key=lambda r: (r["useful"], r["date"]), reverse=True)[:limit]
    return {"items": sorted(best, key=lambda r: r["date"], reverse=True), "total": len(rows), "days": days,
            "failed": [name for name, s in status.items() if not s.get("ok")]}


def build(trades: pd.DataFrame, news: pd.DataFrame, date: str, markdown: str | None, period: str = "daily") -> dict[str, Any]:
    f = mv.build_view(trades, news, date, period)
    brief = mv.brief_for(f, markdown)
    # As on the dashboard: updates also come out between sessions, so the latest report runs up to today.
    reg_date = max(date, regulatory.dhaka_now().strftime("%Y-%m-%d")) if date == trades["DATE"].max() else date
    model = re.search(r"· model: ([^·]+) ·", markdown or "")
    # A brief without sections A and B is not used by complete_brief(), whichever model its footer names.
    if period != "daily" or mv.NO_AI_MARK in (markdown or mv.NO_AI_MARK) or not {"A", "B"} & set(mv.parse_brief(markdown or "")):
        credit = "Text written from the figures by fixed rules, without AI."
    else:
        credit = f"Headline, watch list and bottom line written by an AI model{', ' + model.group(1).strip() if model else ''}, and not reviewed."
    # DSE's own totals are missing if its market page could not be read; turnover is then the main board's.
    scope = ("Turnover and indices cover the whole exchange; sector and stock figures cover the main board."
             if f["off_board_mn"] > 0 else "Figures cover the main board.")
    gap = mv.coverage_note(f).replace(" The rest fills in as daily runs add sessions.", "")
    gap = f"{gap} " if gap else ""
    days = max(REG_DAYS, (datetime.strptime(date, "%Y-%m-%d") - datetime.strptime(f["v"]["from"], "%Y-%m-%d")).days + 1)
    notes = f"Source: Dhaka Stock Exchange and BSEC. {scope} {gap}For information only, not a recommendation to buy or sell any security. {credit}"
    return {"f": f, "brief": brief, "notes": notes, "reg_date": reg_date,
            "news": pick_news(trades, news, date, since=f["v"]["from"]), "reg": pick_regulatory(reg_date, days=days)}


MAIN_KPIS = ("dsex", "turnover", "mcap", "ds30", "dses", "trades")
MORE_KPIS = ("median", "money", "top10", "volatility", "velocity", "drawdown", "beat", "ticket")
SHORT_LABELS = {"turnover": "Turnover, Tk cr", "mcap": "Value, lakh cr", "ds30": "DS30", "dses": "DSES (Shariah)", "money": "In rising shares", "top10": "Ten busiest", "volatility": "DSEX volatility",
                "drawdown": "Fall from peak", "beat": "Ahead of DSEX"}
SHORT_NOTES = {"median": "median change", "money": "share of trade", "top10": "share of trade", "volatility": "a year", "velocity": "of value, a year",
               "drawdown": "largest, DSEX", "beat": "of shares", "ticket": "value of one"}


def kpi_rows(f: dict[str, Any]) -> tuple[list[tuple], list[tuple]]:
    """Two rows of six tiles: label, value, signed change (or None), small text, and the sign that colours the value (or None)."""
    numbers = mv.kpis(f)
    labels = SHORT_LABELS if f["period"] == "daily" else {**SHORT_LABELS, "turnover": "Avg turnover, cr"}
    main = [(labels.get(k, numbers[k]["label"]), numbers[k]["value"], numbers[k]["chg"],
             f"{abs(numbers[k]['chg']):.2f}%" if numbers[k]["chg"] is not None else "", None) for k in MAIN_KPIS if k in numbers]
    more = [(SHORT_LABELS.get(k, numbers[k]["label"]), numbers[k]["value"], None, SHORT_NOTES[k], numbers[k]["tone"]) for k in MORE_KPIS if k in numbers]
    return main, more[:6]


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
.ig{{width:{PAGE_W}px;height:{PAGE_H}px;overflow:hidden;background:#fff;color:#0e1a2b;position:relative;margin:0 auto;
 font-family:Inter,'Segoe UI','Noto Sans','Noto Sans Bengali','Nirmala UI',system-ui,sans-serif;font-size:12.5px;line-height:1.4;
 display:flex;flex-direction:column}}
.ig *{{box-sizing:border-box}}
.ig .hd{{background:{NAVY};color:#fff;padding:20px 36px 18px}}
.ig .hd .r{{display:flex;justify-content:space-between;font-size:12.5px;font-weight:600}}
.ig .hd .h{{font-size:28px;font-weight:800;line-height:1.16;letter-spacing:-.3px;margin:8px 0 5px}}
.ig .hd .s{{font-size:14px;font-weight:500}}
.ig .bd{{flex:1;min-height:0;padding:16px 36px 0;display:flex;flex-direction:column;gap:12px}}
.ig .kp{{display:flex;gap:10px}}
.ig .kp>div{{flex:1 1 0;min-width:0;background:#f1f5fb;border-radius:8px;padding:7px 9px}}
.ig .kp.q>div{{background:#fff;border:1px solid #d5deec;padding:5px 8px}}.ig .kp.q .v{{font-size:16px}}
.ig .k{{white-space:nowrap;font-size:11px;font-weight:600;color:#55647a}}
.ig .v{{font-size:17px;letter-spacing:-.2px;font-weight:800;white-space:nowrap;line-height:1.3}}
.ig .n{{font-size:11.5px;color:#55647a}}
.ig .up{{color:{GREEN}}}.ig .down{{color:{RED}}}
.ig .t{{font-size:15px;font-weight:800;margin-bottom:6px;display:flex;justify-content:space-between;align-items:baseline;gap:10px}}
.ig .t .n{{font-weight:500}}
.ig .br{{display:flex;gap:2px;height:16px}}
.ig .br i{{display:block;min-width:3px}}.ig .br i:first-child{{border-radius:4px 0 0 4px}}.ig .br i:last-child{{border-radius:0 4px 4px 0}}
.ig .bl{{display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;margin-top:3px}}
.ig .co{{display:flex;gap:18px}}.ig .co>div{{flex:1 1 0;min-width:0}}
.ig .pn{{border:1px solid #d5deec;border-radius:8px;padding:9px 11px}}
.ig .pt{{display:flex;justify-content:space-between;font-size:12px;font-weight:700}}
.ig svg{{display:block;width:100%;height:auto}}
.ig svg text{{font-family:inherit;font-size:11.5px;fill:#55647a}}.ig svg text.s{{fill:#0e1a2b;font-weight:700}}
.ig .m{{display:grid;align-items:center;gap:7px;padding:4px 0;white-space:nowrap}}
.ig .m b{{overflow:hidden;text-overflow:ellipsis}}
.ig .m u{{display:block;height:12px;background:#eef1f6;border-radius:0 3px 3px 0;text-decoration:none}}
.ig .m u i{{display:block;height:100%;border-radius:0 3px 3px 0}}
.ig .m span{{text-align:right;font-variant-numeric:tabular-nums}}
.ig .m.h{{font-size:11px;font-weight:600;color:#55647a;padding:0 0 2px;border-bottom:1px solid #d5deec}}
.ig .it{{padding:6px 0;border-bottom:1px solid #d5deec}}.ig .it:last-child{{border-bottom:0}}
.ig .it a{{color:#0e1a2b;text-decoration:none;font-weight:700}}
.ig .rg{{display:grid;grid-template-columns:48px 1fr 128px;gap:8px}}.ig .rg>b{{color:#55647a;font-size:12px}}
.ig .c1,.ig .c2,.ig .c3{{display:-webkit-box;-webkit-box-orient:vertical;overflow:hidden;-webkit-line-clamp:1}}
.ig .c2{{-webkit-line-clamp:2}}.ig .c3{{-webkit-line-clamp:3}}
.ig .g2{{display:grid;grid-template-columns:1fr 1fr;column-gap:22px}}
.ig ul{{margin:3px 0 0;padding-left:16px;font-size:inherit}}.ig li{{margin:2px 0}}
.ig .bt{{background:#f1f5fb;border-left:4px solid {BLUE};border-radius:0 8px 8px 0;padding:10px 14px;font-size:14px;font-weight:600}}
.ig .ft{{padding:10px 36px 16px;font-size:10.5px;color:#55647a;display:flex;justify-content:space-between;gap:24px}}
.ig .ft span:last-child{{white-space:nowrap}}
.ig.one{{font-size:12px;line-height:1.36}}
.ig.one .hd{{padding:14px 28px 13px}}.ig.one .hd .h{{font-size:25px;margin:5px 0 3px}}.ig.one .hd .s{{font-size:13px}}
.ig.one .bd{{padding:12px 28px 0;gap:11px}}.ig.one .co{{gap:14px}}.ig.one .kp{{gap:8px}}
.ig.one .kp>div{{padding:6px 9px}}.ig.one .kp.q{{margin-top:-4px}}.ig.one .kp.q>div{{padding:4px 9px}}.ig.one .kp.q .v{{font-size:14.5px}}
.ig.one .k{{font-size:10.5px;white-space:nowrap}}.ig.one .v{{font-size:16px}}
.ig.one .t{{border-bottom:1.5px solid {NAVY};padding:0 0 3px;font-size:13px;margin-bottom:4px}}
.ig.one .t .n{{font-size:10.5px}}
.ig.one .bd>*{{flex-shrink:0}}
.ig.one .bd>.ch{{flex-shrink:1;min-height:0}}.ig.one .ch>div{{display:flex;flex-direction:column;min-height:0}}
.ig.one .ch svg,.ig.one .ch img{{min-height:0;object-fit:contain}}
.ig.one .bh{{display:grid;grid-template-columns:178px 1fr;gap:14px}}.ig.one .br{{height:14px;margin-top:4px}}.ig.one .bh .t{{margin:0;height:24px;align-items:center;border:0;padding:0}}
.ig.one .m{{padding:3px 0}}.ig.one .it{{padding:4px 0}}
.ig.one .lh{{font-weight:700;color:{BLUE}}}.ig.one .lh.c{{color:{RED};margin-top:4px}}.ig.one ul{{margin:0}}.ig.one li{{margin:1px 0}}
.ig.one .bt{{padding:8px 12px;font-size:13px}}.ig.one .ft{{padding:8px 28px 12px;font-size:9.5px}}
</style>
"""


def _cls(v: float) -> str:
    return "up" if v > 0 else "down" if v < 0 else ""


def tiles_html(f: dict[str, Any]) -> str:
    out = ""
    for row, kind in zip(kpi_rows(f), ("kp", "kp q")):
        cells = ""
        for label, value, chg, note, tone in row:
            mark = f'<span class="{_cls(chg)}"><b>{"▲" if chg > 0 else "▼" if chg < 0 else "■"} {note}</b></span>' if chg is not None else note
            cells += f'<div><div class="k">{label}</div><div class="v {_cls(tone or 0)}">{value}</div><div class="n">{mark or "&nbsp;"}</div></div>'
        out += f'<div class="{kind}">{cells}</div>'
    return out


def performance_html(f: dict[str, Any]) -> str:
    """The change of each index over every period, as a small table."""
    keys = list(f["periods"])
    cols = f"110px repeat({len(keys)},1fr)"
    out = f'<div class="m h" style="grid-template-columns:{cols}"><span></span>' + "".join(
        f'<span{" style=color:#0e1a2b;font-weight:800" if k == f["period"] else ""}>{market_period.PERIODS[k][0]}</span>' for k in keys) + "</div>"
    for name, values in mv.performance_rows(f)[:3]:
        out += f'<div class="m" style="grid-template-columns:{cols}"><b>{name}</b>' + "".join(
            f'<span class="{_cls(x or 0)}">{f"<b>{mv.signed(x)}</b>" if x is not None and k == f["period"] else mv.signed(x) if x is not None else "–"}</span>'
            for k, x in zip(keys, values)) + "</div>"
    return out


def per_session(f: dict[str, Any]) -> str:
    return "Tk crore" if f["period"] == "daily" else "Tk crore a session"


def breadth_html(f: dict[str, Any]) -> str:
    parts = ((f["adv"], GREEN), (f["unch"], "#b6c0cf"), (f["dec"], RED))
    bars = "".join(f'<i style="flex:{n} 1 0;background:{c}"></i>' for n, c in parts if n)
    return (f'<div class="br">{bars}</div><div class="bl"><span class="up">▲ {f["adv"]} rose</span>'
            f'<span class="n">{f["unch"]} unchanged</span><span class="down">▼ {f["dec"]} fell</span></div>')


def _row(cols: str, name: str, width: float, colour: str, *cells: str) -> str:
    return (f'<div class="m" style="grid-template-columns:{cols}"><b>{html.escape(name)}</b>'
            f'<u><i style="width:{max(width, 1):.1f}%;background:{colour}"></i></u>{"".join(cells)}</div>')


def movers_html(rows: list[dict], limit: float, down: bool) -> str:
    return "".join(_row("88px 1fr 50px", r["TRADING_CODE"], abs(r["PCT_CHANGE"]) / limit * 100, RED if down else GREEN,
                        f'<span class="{_cls(r["PCT_CHANGE"])}"><b>{mv.signed(r["PCT_CHANGE"])}</b></span>') for r in rows)


def active_html(rows: list[dict]) -> str:
    top = max((r["VALUE_MN"] for r in rows), default=0) or 1
    return "".join(_row("88px 1fr 34px", r["TRADING_CODE"], r["VALUE_MN"] / top * 100, "#9db7ec",
                        f'<span><b>{mv.crore(r["VALUE_MN"])}</b></span>') for r in rows)


def sectors_brief_html(f: dict[str, Any]) -> str:
    """The sector list for half the page width."""
    rows = [s for s in f["sectors"] if s["value"] > 0][:TOP]
    cols = "122px 1fr 38px 50px 56px"
    out = (f'<div class="m h" style="grid-template-columns:{cols}"><span style="text-align:left">Sector</span><span></span>'
           "<span>Share</span><span>Tk crore</span><span>Avg move</span></div>")
    for s in rows:
        out += _row(cols, s["name"], s["share"] / rows[0]["share"] * 100, BLUE, f'<span><b>{s["share"]:.1f}%</b></span>',
                    f'<span>{mv.crore(s["value"])}</span>', f'<span class="{_cls(s["move"])}">{mv.signed(s["move"], 2)}</span>')
    return out


def sectors_html(f: dict[str, Any], count: int = SECTORS) -> str:
    rows = [s for s in f["sectors"] if s["value"] > 0][:count]
    prev = bool(rows) and rows[0]["chg_mn"] is not None
    cols = "150px 1fr 48px 62px 70px" + (" 76px" if prev else "")
    out = (f'<div class="m h" style="grid-template-columns:{cols}"><span style="text-align:left">Sector</span>'
           '<span style="text-align:left">Share of trade</span><span></span><span>Tk crore</span><span>Avg move</span>'
           + (f"<span>{'vs ' + mv.day_label(f['prev_date']) if f['period'] == 'daily' else 'vs before'}</span>" if prev else "") + "</div>")
    for s in rows:
        cells = [f'<span><b>{s["share"]:.1f}%</b></span>', f'<span>{mv.crore(s["value"])}</span>',
                 f'<span class="{_cls(s["move"])}">{mv.signed(s["move"], 2)}</span>']
        if prev:
            cells.append(f'<span class="{_cls(s["chg_mn"])}">{mv.signed(s["chg_mn"] / 10, 1, "")} cr</span>')
        out += _row(cols, s["name"], s["share"] / rows[0]["share"] * 100, BLUE, *cells)
    return out


def _title(text: str, note: str = "") -> str:
    return f'<div class="t"><span>{text}</span><span class="n">{note}</span></div>'


def report_html(c: dict[str, Any], pages: int = 2) -> str:
    return one_page_html(c) if pages == 1 else two_page_html(c)


def _session(f: dict[str, Any]) -> str:
    return mv.span_label(f)


def _mover_limit(f: dict[str, Any]) -> float:
    return max((abs(r["PCT_CHANGE"]) for r in f["gainers"] + f["losers"]), default=0) or 1


def one_page_html(c: dict[str, Any]) -> str:
    """Laid out like a one-page stock report: KPI strip, charts, ranked lists, then news and what to watch."""
    f, p, news, reg = c["f"], c["brief"], c["news"], c["reg"]
    word = f["v"]["title"].lower()
    # Every text here is cut to a set number of lines, and the charts give up height when the texts are long.
    panels = "".join(f'<div>{_title(t, n)}{svg}</div>' for t, n, svg in mv.chart_panels(f, FLAT))
    limit = _mover_limit(f)
    since = f"since {mv.day_label(f['v']['stock_from'])}" if not f["v"]["complete"] else ""
    items = "".join(f'<div class="it"><b class="c1">{html.escape(i["code"])}: {html.escape(i["title"])}</b>'
                    f'<div class="c2">{html.escape(i["text"])}</div></div>'
                    for i in news["items"][:BRIEF_ITEMS]) or '<div class="n">No company disclosures stored for this time.</div>'
    updates = "".join(f'<div class="it"><a class="c2" href="{html.escape(r["url"])}">{html.escape(r["title"])}</a>'
                      f'<div class="n c1">{mv.day_label(r["date"])} · {html.escape(r["source"])}</div></div>'
                      for r in reg["items"][:BRIEF_ITEMS]) or f'<div class="n">No updates stored for the last {reg["days"]} days.</div>'
    watch = "".join(
        f'<div class="lh {cls}">{title}</div><ul>'
        + "".join(f'<li><div class="{clamp}">{mv._rich(short(i, 110))}</div></li>' for i in p[key][:BRIEF_ITEMS]) + "</ul>"
        for title, key, cls, clamp in (("Watch", "watch", "", "c1"), ("Be cautious", "caution", "c", "c2")) if p.get(key))
    news_note = f"{min(len(news['items']), BRIEF_ITEMS)} of {news['total']} disclosures" if news["items"] else ""
    reg_note = f"{min(len(reg['items']), BRIEF_ITEMS)} of {reg['total']} in {reg['days']} days" if reg["items"] else ""
    return (
        f'<div class="ig one"><div class="hd"><div class="r"><span>DSE {word} market overview</span><span>{_session(f)}</span></div>'
        f'<div class="h c2">{html.escape(short(p["headline"], 95))}</div><div class="s c2">{html.escape(short(p["subhead"], 170))}</div></div>'
        f'<div class="bd">{tiles_html(f)}'
        + (f'<div class="co ch">{panels}</div>' if panels else "")
        + f'<div class="bh">{_title("Market breadth", since)}<div>{breadth_html(f)}</div></div>'
        f'<div class="co"><div>{_title("Top 5 gainers", since)}{movers_html(f["gainers"], limit, False)}</div>'
        f'<div>{_title("5 weakest", since)}{movers_html(f["losers"], limit, True)}</div>'
        f'<div>{_title("5 most traded", per_session(f))}{active_html(f["active"])}</div></div>'
        f'<div class="co"><div>{_title(f"Top {TOP} sectors", "share of main-board trade")}{sectors_brief_html(f)}</div>'
        f'<div>{_title("What to watch")}{watch}</div></div>'
        f'<div class="co"><div>{_title("Company news", news_note)}{items}</div>'
        f'<div>{_title("Regulatory updates", reg_note)}{updates}</div></div>'
        f'<div class="bt"><div class="c2"><span style="color:{BLUE}">Bottom line</span>&ensp;{mv._rich(short(p["bottom"], 200))}</div></div></div>'
        f'<div class="ft"><span>{html.escape(c["notes"])}</span><span></span></div></div>')


def two_page_html(c: dict[str, Any]) -> str:
    f, p, news, reg = c["f"], c["brief"], c["news"], c["reg"]
    word = f["v"]["title"].lower()
    session = _session(f)
    footer = lambda text, n: f'<div class="ft"><span>{text}</span><span>Page {n} of 2</span></div>'  # noqa: E731

    panels = "".join(f'<div class="pn"><div class="pt"><span>{t}</span><span class="n">{n}</span></div>{svg}</div>'
                     for t, n, svg in mv.chart_panels(f, TALL))
    limit = _mover_limit(f)
    since = f"since {mv.day_label(f['v']['stock_from'])}" if not f["v"]["complete"] else ""
    one = (
        f'<div class="ig"><div class="hd"><div class="r"><span>DSE {word} infographic</span><span>{session}</span></div>'
        f'<div class="h">{html.escape(short(p["headline"], 95))}</div><div class="s">{html.escape(short(p["subhead"], 170))}</div></div>'
        f'<div class="bd">{tiles_html(f)}'
        f'<div>{_title("Market breadth", f"securities traded, by price change {since}")}{breadth_html(f)}</div>'
        + (f'<div>{_title("The longer view")}<div class="co">{panels}</div></div>' if panels else "")
        + f'<div class="co"><div>{_title("Top gainers", since)}{movers_html(f["gainers"], limit, False)}</div>'
        f'<div>{_title("Weakest", since)}{movers_html(f["losers"], limit, True)}</div>'
        f'<div>{_title("Most traded", per_session(f))}{active_html(f["active"])}</div></div>'
        f'<div>{_title("Where trade went", f"top {SECTORS} sectors on the main board; average move is weighted by trade value")}{sectors_html(f)}</div>'
        f'<div class="bt"><span style="color:{BLUE}">Bottom line</span>&ensp;{mv._rich(short(p["bottom"], 260))}</div></div>'
        + footer(html.escape(c["notes"]), 1) + "</div>")

    # Every text here is cut to a set number of lines, so the page always fits.
    items = "".join(f'<div class="it"><b class="c1">{html.escape(i["code"])}: {html.escape(i["title"])}</b>'
                    f'<div class="c3">{html.escape(i["text"])}</div></div>'
                    for i in news["items"]) or '<div class="n">No company disclosures stored for this time.</div>'
    top = max((n for _, n in news["topics"]), default=1)
    topics = "".join(_row("164px 1fr 24px", t, n / top * 100, "#9db7ec", f"<span><b>{n}</b></span>") for t, n in news["topics"])
    news_note = f"{news['total']} disclosures"
    reg_note = f"{len(reg['items'])} of {reg['total']} in the {reg['days']} days to {mv.day_label(c['reg_date'])}" if reg["items"] else ""
    updates = "".join(
        f'<div class="it rg"><b>{mv.day_label(r["date"])}</b><div><a class="c2" href="{html.escape(r["url"])}">{html.escape(r["title"])}</a>'
        + (f'<div class="c1">{html.escape(r["text"])}</div>' if r["text"] else "") + f'</div><div class="n">{html.escape(r["source"])}</div></div>'
        for r in reg["items"]) or f'<div class="n">No updates stored for the last {reg["days"]} days.</div>'
    lists = lambda key: "".join(f'<li><div class="c2">{mv._rich(short(i, 110))}</div></li>' for i in p.get(key, [])[:4])  # noqa: E731
    watch = "".join(f'<div class="pn">{_title(title)}<ul>{lists(key)}</ul></div>'
                    for title, key in (("Watch", "watch"), ("Be cautious", "caution")) if p.get(key))
    stale = f' Could not be read in the last run: {", ".join(reg["failed"][:4])}.' if reg["failed"] else ""
    two = (
        f'<div class="ig"><div class="hd" style="padding:12px 36px"><div class="r"><span>DSE {word} infographic: news, regulation and what to watch</span><span>{session}</span></div></div>'
        f'<div class="bd"><div>{_title("Company news", news_note)}<div class="g2">{topics}</div><div class="g2" style="margin-top:4px">{items}</div></div>'
        f'<div>{_title("Regulatory updates", reg_note)}{updates}</div>'
        f'<div class="co">{watch}</div>'
        f'<div>{_title("Performance by period", "a dash means too few sessions are stored")}{performance_html(f)}</div></div>'
        + footer(html.escape(f"English summaries of regulatory documents are not official; the linked document is.{stale}"), 2) + "</div>")
    return one + two


def document(body: str) -> str:
    # The page needs no scripts or outside files, so the browser is told to refuse both.
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">"
            f"<title>DSE daily infographic</title>{CSS}<style>@page{{size:A4;margin:0}}html,body{{margin:0;background:#fff}}"
            "*{-webkit-print-color-adjust:exact;print-color-adjust:exact}.ig{break-after:page}.ig:last-child{break-after:auto}"
            f"</style></head><body>{body}</body></html>")


# --------------------------------------------------------------------------- #
# Browser
# --------------------------------------------------------------------------- #
def find_browser() -> str | None:
    if path := os.environ.get("BROWSER_PATH"):
        return path if Path(path).exists() else None
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "msedge", "chrome"):
        if found := shutil.which(name):
            return found
    places = [Path(os.environ[v]) / p for v in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA") if os.environ.get(v)
              for p in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    places += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
               Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")]
    return next((str(p) for p in places if p.exists()), None)


def _browse(page: str, name: str, *flags: str) -> bytes:
    """Open a page in a hidden browser and return the file it writes."""
    browser = find_browser()
    if browser is None:
        raise RuntimeError("No Edge, Chrome or Chromium browser was found. Install one, or set BROWSER_PATH.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source, target = Path(tmp) / "page.html", Path(tmp) / name
        source.write_text(page, encoding="utf-8")
        option = "--print-to-pdf" if name.endswith(".pdf") else "--screenshot"
        # A separate profile keeps an open Edge or Chrome window from taking over the job.
        command = [browser, "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions", "--hide-scrollbars",
                   "--disable-background-networking", "--disable-component-update",
                   f"--user-data-dir={Path(tmp) / 'profile'}", f"{option}={target}", *flags]
        if sys.platform.startswith("linux"):
            command += ["--no-sandbox", "--disable-dev-shm-usage"]  # containers and CI runners
        done = subprocess.run([*command, source.as_uri()], capture_output=True, timeout=120,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        size, deadline = -1, time.monotonic() + 20  # on Windows the browser can hand over to another process and return early
        while time.monotonic() < deadline:
            now = target.stat().st_size if target.exists() else 0
            if now and (now == size or done.returncode == 0 and sys.platform != "win32"):
                return target.read_bytes()
            size = now
            time.sleep(0.4)
        raise RuntimeError(f"The browser wrote no file (code {done.returncode}): {done.stderr.decode(errors='replace')[-300:]}")


def _picture(body: str, height: int, scale: int = 2, make=document):
    from PIL import Image

    # Part of the window is lost to the browser's own bars, so ask for more and cut it off.
    data = _browse(make(body), "page.png", f"--window-size={PAGE_W},{height + 200}", f"--force-device-scale-factor={scale}")
    return Image.open(io.BytesIO(data)).convert("RGB").crop((0, 0, PAGE_W * scale, height * scale))


def _png_bytes(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()


def to_pdf(c: dict[str, Any], pages: int = 2) -> bytes:
    return _browse(document(report_html(c, pages)), "page.pdf", "--no-pdf-header-footer")


def to_png(c: dict[str, Any], pages: int = 2) -> bytes:
    return _png_bytes(_picture(report_html(c, pages), PAGE_H * pages))


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #
def _chart_pictures(c: dict[str, Any], pages: int) -> dict[str, bytes]:
    """The charts for Word, drawn on one sheet and cut apart."""
    f = c["f"]
    parts = [("breadth", 700, 52, breadth_html(f))]
    tall = FLAT if pages == 1 else TALL
    parts += [(title, 470, tall + 4, svg) for title, _, svg in mv.chart_panels(f, tall)]
    parts.append(("sectors", 700, 26 + 27 * SECTORS, sectors_html(f)) if pages == 2
                 else ("sectors", 362, 22 + 25 * TOP, sectors_brief_html(f)))
    top, boxes, body = 0, [], ""
    for name, w, h, inner in parts:
        body += f'<div style="position:absolute;left:0;top:{top}px;width:{w}px;height:{h}px;overflow:hidden">{inner}</div>'
        boxes.append((name, w, top, h))
        top += h + 10
    sheet = _picture(f'<div class="ig{" one" if pages == 1 else ""}" style="height:{top}px;margin:0">{body}</div>', top, scale=3)
    return {n: _png_bytes(sheet.crop((0, y * 3, w * 3, (y + h) * 3))) for n, w, y, h in boxes}


def to_docx(c: dict[str, Any], pages: int = 2) -> bytes:
    """The same content as an editable Word document: real text and tables, with the charts as pictures."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    f, p, news, reg = c["f"], c["brief"], c["news"], c["reg"]
    word = f["v"]["title"].lower()
    pictures = _chart_pictures(c, pages)
    one = pages == 1
    ink, muted = "0e1a2b", "55647a"
    rgb = lambda colour: RGBColor.from_string(colour.lstrip("#").upper())  # noqa: E731
    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin = page.right_margin = Cm(1.3 if one else 1.8)
    page.top_margin = page.bottom_margin = Cm(0.9 if one else 1.5)
    width = 18.4 if one else 17.4
    sizes = (9.5, 20, 12, 10) if one else (10, 23, 14, 11)
    for (name, colour), size in zip((("Normal", ink), ("Title", "#ffffff"), ("Heading 1", BLUE), ("Heading 2", ink)), sizes):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), rgb(colour)
        style.font.bold = name != "Normal"
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for theme in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{theme}"), None)
        for script, font in (("ascii", "Calibri"), ("hAnsi", "Calibri"), ("cs", "Nirmala UI")):
            fonts.set(qn(f"w:{script}"), font)
        style.paragraph_format.space_before = Pt({"Heading 1": 5 if one else 12, "Heading 2": 2 if one else 4}.get(name, 0))
        style.paragraph_format.space_after = Pt((2 if one else 4) if name != "Normal" else (1 if one else 3))
        if one:
            style.paragraph_format.line_spacing = 1.0
        if name == "Title" and (border := style.element.pPr.find(qn("w:pBdr"))) is not None:
            style.element.pPr.remove(border)

    def shade(cell, colour: str) -> None:
        fill = OxmlElement("w:shd")
        for key, value in (("val", "clear"), ("color", "auto"), ("fill", colour.lstrip("#"))):
            fill.set(qn(f"w:{key}"), value)
        cell._tc.get_or_add_tcPr().append(fill)

    def write(par, text: str, colour: str = ink, bold: bool = False, size: float | None = None):
        for i, piece in enumerate(re.split(r"\*\*(.+?)\*\*", text)):  # keep the brief's **bold**
            if piece:
                run = par.add_run(piece)
                run.bold, run.font.color.rgb = bold or i % 2 == 1, rgb(colour)
                if size:
                    run.font.size = Pt(size)
        return par

    def link(par, text: str, url: str) -> None:
        if not re.match(r"https?://", url):
            write(par, text, bold=True)
            return
        node = OxmlElement("w:hyperlink")
        node.set(qn("r:id"), par.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
        run = write(par, text, BLUE, bold=True).runs[-1]
        node.append(run._r)
        par._p.append(node)

    def align(table) -> None:
        """Line the table's text up with the paragraphs around it."""
        indent = OxmlElement("w:tblInd")
        indent.set(qn("w:w"), "108")
        indent.set(qn("w:type"), "dxa")
        table._tbl.tblPr.append(indent)

    def lines(table) -> None:
        borders = OxmlElement("w:tblBorders")
        for side in ("bottom", "insideH"):
            node = OxmlElement(f"w:{side}")
            for key, value in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "D5DEEC")):
                node.set(qn(f"w:{key}"), value)
            borders.append(node)
        table._tbl.tblPr.append(borders)

    def picture(par, name: str, cm: float, alt: str) -> None:
        shape = par.add_run().add_picture(io.BytesIO(pictures[name]), width=Cm(cm))
        for side in ("distT", "distB", "distL", "distR"):  # LibreOffice adds a margin when these are missing
            shape._inline.set(side, "0")
        shape._inline.docPr.set("descr", alt)

    def grid(rows: list[list[tuple[str, str]]], widths: list[float], names: tuple[int, ...]) -> None:
        """A table whose cells are (text, colour); the first row is the header."""
        table = doc.add_table(rows=len(rows), cols=len(widths))
        table.autofit = False
        align(table)
        lines(table)
        for r, row in enumerate(rows):
            for i, (text, colour) in enumerate(row):
                cell = table.cell(r, i)
                cell.width = Cm(widths[i])
                par = write(cell.paragraphs[0], text, colour, bold=r == 0 or i in names)
                par.paragraph_format.space_after = Pt(0)
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if i in names else WD_ALIGN_PARAGRAPH.RIGHT
                if r == 0:
                    shade(cell, "#eef3fb")

    def pair() -> tuple:
        """Two columns side by side, for the one-page version."""
        table = doc.add_table(rows=1, cols=2)
        table.autofit = False
        align(table)
        for cell in table.rows[0].cells:
            cell.width = Cm(width / 2)
        return table.rows[0].cells

    def head(cell, text: str, note: str = "") -> None:
        par = cell.paragraphs[0]
        par.style = doc.styles["Heading 1"]
        write(par, text, BLUE, bold=True)
        if note:
            write(par, f"  {note}", muted, size=8)

    def movers() -> None:
        rows = [[(h, muted) for h in ("Top gainers", "Change", "Weakest", "Change", "Most traded", per_session(f))]]
        for i in range(max(len(f["gainers"]), len(f["losers"]), len(f["active"]))):
            row = []
            for group, key in ((f["gainers"], "PCT_CHANGE"), (f["losers"], "PCT_CHANGE"), (f["active"], "VALUE_MN")):
                if i < len(group):
                    v = group[i][key]
                    row += [(group[i]["TRADING_CODE"], ink), (mv.crore(v), ink) if key == "VALUE_MN" else (mv.signed(v), tone(v))]
                else:
                    row += [("", ink), ("", ink)]
            rows.append(row)
        grid(rows, [width / 3 - 2.4, 2.4] * 3, names=(0, 2, 4))

    def finish(notes: str) -> bytes:
        write(doc.add_paragraph(), notes, muted, size=6.5 if one else 8)
        doc.core_properties.title = f"DSE {word} infographic {f['date']}"
        doc.core_properties.author = "DSE AI Agent"
        out = io.BytesIO()
        doc.save(out)
        return out.getvalue()

    tone = lambda v: GREEN if v > 0 else RED if v < 0 else ink  # noqa: E731
    session = _session(f)

    band = doc.add_table(rows=1, cols=1)
    band.autofit = False
    align(band)
    cell = band.cell(0, 0)
    cell.width = Cm(width)
    shade(cell, NAVY)
    write(cell.paragraphs[0], f"DSE {word} {'market overview' if one else 'infographic'}  ·  {session}", "#ffffff", bold=True)
    headline = p["headline"].replace("**", "")
    cell.add_paragraph(short(headline, 95) if one else headline, style="Title")
    write(cell.add_paragraph(), short(p["subhead"], 170) if one else p["subhead"], "#ffffff", size=9.5 if one else 11.5)
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(0)
    if one:  # the paragraph only keeps the two tables apart
        gap.paragraph_format.line_spacing = Pt(5)

    rows = kpi_rows(f)
    table = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
    align(table)
    for r, row in enumerate(rows):
        for cell, (label, value, chg, note, sign) in zip(table.rows[r].cells, row):
            if r == 0:
                shade(cell, "#f1f5fb")
            write(cell.paragraphs[0], label, muted, bold=True, size=7.5)
            write(cell.add_paragraph(), value, tone(sign or 0), bold=True, size=12 if r == 0 else 11)
            mark = "" if chg is None else "▲ " if chg > 0 else "▼ " if chg < 0 else "■ "
            write(cell.add_paragraph(), mark + note, muted if chg is None else tone(chg), bold=chg is not None, size=8)

    doc.add_heading("Market breadth", 1)
    picture(doc.add_paragraph(), "breadth", width, f"{f['adv']} securities rose, {f['unch']} were unchanged and {f['dec']} fell")
    panels = mv.chart_panels(f)
    if panels:
        table = doc.add_table(rows=1, cols=len(panels))
        align(table)
        for cell, (title, note, _) in zip(table.rows[0].cells, panels):
            write(cell.paragraphs[0], title, BLUE, bold=True)
            if note:
                write(cell.paragraphs[0], f"  {note}", muted, size=8)
            picture(cell.add_paragraph(), title, width / 2 - 0.5, f"Chart: {title}")

    doc.add_heading("Movers and most traded", 1)
    movers()

    if one:
        left, right = pair()
        head(left, f"Top {TOP} sectors", "share of main-board trade")
        picture(left.add_paragraph(), "sectors", width / 2 - 0.5, "Share of main-board trade by sector: " + ", ".join(
            f"{s['name']} {s['share']:.1f}%" for s in f["sectors"][:TOP]))
        head(right, "What to watch")
        for title, key, colour in (("Watch", "watch", BLUE), ("Be cautious", "caution", RED)):
            if p.get(key):
                write(right.add_paragraph(), title, colour, bold=True)
                for item in p[key][:BRIEF_ITEMS]:
                    write(right.add_paragraph(style="List Bullet"), short(item, 110))
        left, right = pair()
        head(left, "Company news", f"{news['total']} disclosures")
        for item in news["items"][:BRIEF_ITEMS]:
            write(write(left.add_paragraph(), f"{item['code']}: {short(item['title'], 50)}  ", bold=True), short(item["text"], 110))
        if not news["items"]:
            write(left.add_paragraph(), "No company disclosures stored for this time.", muted)
        head(right, "Regulatory updates", f"{reg['total']} in {reg['days']} days")
        for r in reg["items"][:BRIEF_ITEMS]:
            par = write(right.add_paragraph(), f"{mv.day_label(r['date'])}  ", muted, bold=True)
            link(par, short(r["title"], 120), r["url"])
            write(par, f" ({r['source']})", muted)
        if not reg["items"]:
            write(right.add_paragraph(), f"No updates stored for the last {reg['days']} days.", muted)
        par = doc.add_paragraph()
        par.paragraph_format.space_before = Pt(5)
        write(write(par, "Bottom line  ", BLUE, bold=True, size=10), short(p["bottom"], 200), bold=True, size=10)
        return finish(c["notes"])

    doc.add_heading("Where trade went", 1)
    picture(doc.add_paragraph(), "sectors", width, "Share of main-board trade by sector: " + ", ".join(
        f"{s['name']} {s['share']:.1f}%" for s in f["sectors"][:SECTORS]))
    write(doc.add_paragraph(), f"Top {SECTORS} sectors on the main board. Average move is weighted by trade value.", muted, size=8.5)
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(6)
    write(write(par, "Bottom line  ", BLUE, bold=True, size=11.5), p["bottom"], bold=True, size=11.5)

    heading = doc.add_heading(f"Company news ({news['total']} disclosures)", 1)
    heading.paragraph_format.page_break_before = True
    for item in news["items"]:
        write(write(doc.add_paragraph(style="List Bullet"), f"{item['code']}: {item['title']}. ", bold=True), item["text"])
    if news["topics"]:
        write(doc.add_paragraph(), "By topic: " + ", ".join(f"{t if t[1].isupper() else t[0].lower() + t[1:]} {n}" for t, n in news["topics"]) + ".", muted, size=9)

    doc.add_heading("Regulatory updates", 1)
    for r in reg["items"]:
        par = write(doc.add_paragraph(style="List Bullet"), f"{mv.day_label(r['date'])}  ", muted, bold=True)
        link(par, r["title"], r["url"])
        write(par, (f" {r['text']}" if r["text"] else "") + f" ({r['source']})", muted)
    if not reg["items"]:
        write(doc.add_paragraph(), f"No updates stored for the last {reg['days']} days.", muted)

    doc.add_heading("What to watch", 1)
    for title, key in (("Watch", "watch"), ("Be cautious", "caution")):
        if p.get(key):
            doc.add_heading(title, 2)
            for item in p[key][:5]:
                write(doc.add_paragraph(style="List Bullet"), item)
    return finish(f"{c['notes']} English summaries of regulatory documents are not official; the linked document is.")


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
MAKERS = {"pdf": to_pdf, "docx": to_docx, "png": to_png}


def file_name(date: str, kind: str, pages: int = 2, period: str = "daily") -> str:
    return f"dse_infographic_{date}{'' if period == 'daily' else f'_{period}'}{'_1page' if pages == 1 else ''}.{kind}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the daily infographic.")
    parser.add_argument("--date", help="Stored trading date (YYYY-MM-DD). Default: the latest.")
    parser.add_argument("--formats", nargs="+", choices=list(FORMATS), default=list(FORMATS))
    parser.add_argument("--pages", nargs="+", type=int, choices=list(PAGES), default=list(PAGES),
                        help="1 for the one-page summary, 2 for the two-page report. Default: both.")
    parser.add_argument("--period", nargs="+", choices=[*market_period.PERIODS, "all"], default=["daily"], help="Default: daily.")
    args = parser.parse_args(argv)
    import agent  # the same loaders the brief uses; it sets up logging, so ours comes after

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | infographic | %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", force=True)
    try:
        trades = agent.load_trades()
    except FileNotFoundError as exc:
        log.warning("%s No infographic was made.", exc)
        return 0
    date = args.date or str(trades["DATE"].max())
    if date not in set(trades["DATE"]):
        log.error("Date %s is not in the stored data.", date)
        return 1
    brief = mv.DATA_DIR / f"brief_{date}.md"
    news, markdown = agent.load_news(), brief.read_text(encoding="utf-8") if brief.exists() else None
    wanted = list(market_period.PERIODS) if "all" in args.period else args.period
    contents = {period: build(trades, news, date, markdown, period) for period in wanted}
    mv.PAGE_DIR.mkdir(exist_ok=True)
    failed = 0
    for period, pages, kind in ((p, n, k) for p in wanted for n in args.pages for k in args.formats):
        try:
            path = mv.PAGE_DIR / file_name(date, kind, pages, period)
            path.write_bytes(MAKERS[kind](contents[period], pages))
            log.info("Saved %s", path)
        except Exception as exc:  # noqa: BLE001 - one format failing must not stop the others
            log.error("%s (%s-page) failed: %s", kind, pages, exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
