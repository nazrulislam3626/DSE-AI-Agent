"""
infographic.py - Two-page daily infographic as PDF, Word and PNG.

    python infographic.py                     # latest session, all formats
    python infographic.py --date 2026-12-29 --formats pdf png

It uses the same stored data and the same calculations as the dashboard (market_view.build_facts)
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

import market_view as mv
import regulatory

log = logging.getLogger("infographic")
FORMATS = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "png": "image/png",
}
PAGE_W, PAGE_H = 794, 1123  # A4 at 96 dpi
REG_DAYS = 30
SECTORS = 6
BLUE, GREEN, RED, ORANGE = "#1746c8", "#0b7a43", "#b3202c", "#a4521a"

# (topic, words in the title, rank). The first match wins; rank 1 is shown first and rank None is only counted.
NEWS_TOPICS = (
    ("Fund net asset values", r"\bNAV\b", None),
    ("Credit ratings", r"credit rating", 9),
    ("Queries on unusual moves", r"query|unusual", 2),
    ("Trading dates", r"record date|spot news|price limit", None),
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


def pick_news(trades: pd.DataFrame, news: pd.DataFrame, date: str, limit: int = 6) -> dict[str, Any]:
    """The day's main company disclosures, and how many there were on each topic."""
    out: dict[str, Any] = {"items": [], "topics": [], "total": 0}
    if news.empty:
        return out
    # Exchange-wide messages and broker notices repeat every day and are not about a listed company.
    day = news[(news["DATE"] == date) & ~news["TRADING_CODE"].isin(["EXCH", "REGL", ""])
               & ~news["TITLE"].str.contains(r"^(?:DSE|BSEC) NEWS|Authorized Representative", case=False)]
    before = news[news["DATE"] < date]
    if len(before):  # some notices are sent again every session
        last = before[before["DATE"] == before["DATE"].max()]
        day = day[~day["TITLE"].isin(set(last["TITLE"]) - set(last.loc[last["TITLE"].str.contains(r"\bNAV\b"), "TITLE"]))]
    today = trades[trades["DATE"] == date]
    value = dict(zip(today["TRADING_CODE"], today["VALUE_MN"]))
    counts: dict[str, int] = {}
    ranked = []
    for row in day.to_dict("records"):
        title = re.sub(r"^[^:]{1,14}:\s*", "", row["TITLE"]).strip()
        topic, _, rank = next((t for t in NEWS_TOPICS if re.search(t[1], title, re.I)), OTHER_TOPIC)
        if "(Continuation" in row["NEWS"][:20]:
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


def pick_regulatory(date: str, limit: int = 6) -> dict[str, Any]:
    """Recent BSEC and DSE updates: rules and summarised releases before releases with only a title."""
    updates, _, status = regulatory.load()
    since = f"{datetime.strptime(date, '%Y-%m-%d') - timedelta(days=REG_DAYS):%Y-%m-%d}"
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
    return {"items": sorted(best, key=lambda r: r["date"], reverse=True), "total": len(rows),
            "failed": [name for name, s in status.items() if not s.get("ok")]}


def build(trades: pd.DataFrame, news: pd.DataFrame, date: str, markdown: str | None) -> dict[str, Any]:
    f = mv.build_facts(trades, news, date)
    brief = mv.complete_brief(markdown, f)
    # As on the dashboard: updates also come out between sessions, so the latest report runs up to today.
    reg_date = max(date, regulatory.dhaka_now().strftime("%Y-%m-%d")) if date == trades["DATE"].max() else date
    model = re.search(r"· model: ([^·]+) ·", markdown or "")
    # A brief without sections A and B is not used by complete_brief(), whichever model its footer names.
    if mv.NO_AI_MARK in (markdown or mv.NO_AI_MARK) or not {"A", "B"} & set(mv.parse_brief(markdown or "")):
        credit = "Text written from the figures by fixed rules, without AI."
    else:
        credit = f"Headline, watch list and bottom line written by an AI model{', ' + model.group(1).strip() if model else ''}, and not reviewed."
    # DSE's own totals are missing if its market page could not be read; turnover is then the main board's.
    scope = ("Turnover and indices cover the whole exchange; sector and stock figures cover the main board."
             if f["off_board_mn"] > 0 else "Figures cover the main board.")
    notes = f"Source: Dhaka Stock Exchange and BSEC. {scope} For information only, not a recommendation to buy or sell any security. {credit}"
    return {"f": f, "brief": brief, "notes": notes, "reg_date": reg_date,
            "news": pick_news(trades, news, date), "reg": pick_regulatory(reg_date)}


def kpis(f: dict[str, Any]) -> list[tuple[str, str, float | None, str]]:
    """Label, value, signed change (or None) and the small text beside it."""
    out = []
    if f.get("dsex") is not None:
        chg = f.get("dsex_chg")
        out.append(("DSEX index", f"{f['dsex']:,.2f}", chg, f"{abs(chg):,.2f} ({abs(f['dsex_pct']):.2f}%)" if chg is not None else ""))
    tc = f["turnover_chg"]
    out.append(("Turnover", f"Tk {mv.crore(f['turnover_mn'])} cr", tc, f"{abs(tc):.1f}%" if tc is not None else ""))
    out.append(("Trades", f"{f['trades']:,}", None, ""))
    if f.get("ytd_pct") is not None:
        out.append(("DSEX this year", mv.signed(f["ytd_pct"]), None, f"from {f['ytd'][0][1]:,.0f}"))
    return out


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
.ig{{width:{PAGE_W}px;height:{PAGE_H}px;overflow:hidden;background:#fff;color:#0e1a2b;position:relative;margin:0 auto;
 font-family:Inter,'Segoe UI','Noto Sans','Noto Sans Bengali','Nirmala UI',system-ui,sans-serif;font-size:12.5px;line-height:1.4;
 display:flex;flex-direction:column}}
.ig *{{box-sizing:border-box}}
.ig .hd{{background:{BLUE};color:#fff;padding:20px 36px 18px}}
.ig .hd .r{{display:flex;justify-content:space-between;font-size:12.5px;font-weight:600}}
.ig .hd .h{{font-size:28px;font-weight:800;line-height:1.16;letter-spacing:-.3px;margin:8px 0 5px}}
.ig .hd .s{{font-size:14px;font-weight:500}}
.ig .bd{{flex:1;min-height:0;padding:16px 36px 0;display:flex;flex-direction:column;gap:14px}}
.ig .kp{{display:flex;gap:10px}}
.ig .kp>div{{flex:1 1 0;background:#eef3fb;border-radius:8px;padding:9px 12px}}
.ig .k{{font-size:11.5px;font-weight:600;color:#55647a}}
.ig .v{{font-size:20px;font-weight:800;white-space:nowrap;line-height:1.3}}
.ig .n{{font-size:11.5px;color:#55647a}}
.ig .up{{color:{GREEN}}}.ig .down{{color:{RED}}}
.ig .t{{font-size:15px;font-weight:800;margin-bottom:6px;display:flex;justify-content:space-between;align-items:baseline;gap:10px}}
.ig .t .n{{font-weight:500}}
.ig .br{{display:flex;gap:2px;height:24px}}
.ig .br i{{display:block;min-width:3px}}.ig .br i:first-child{{border-radius:4px 0 0 4px}}.ig .br i:last-child{{border-radius:0 4px 4px 0}}
.ig .bl{{display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;margin-top:3px}}
.ig .co{{display:flex;gap:18px}}.ig .co>div{{flex:1 1 0;min-width:0}}
.ig .pn{{background:#f6f9fe;border-radius:8px;padding:9px 11px}}
.ig .pt{{display:flex;justify-content:space-between;font-size:12px;font-weight:700;color:{BLUE}}}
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
.ig ul{{margin:3px 0 0;padding-left:16px}}.ig li{{margin:2px 0}}
.ig .bt{{background:#eef3fb;border-left:4px solid {BLUE};border-radius:0 8px 8px 0;padding:10px 14px;font-size:14px;font-weight:600}}
.ig .ft{{padding:10px 36px 16px;font-size:10.5px;color:#55647a;display:flex;justify-content:space-between;gap:24px}}
.ig .ft span:last-child{{white-space:nowrap}}
</style>
"""


def _cls(v: float) -> str:
    return "up" if v > 0 else "down" if v < 0 else ""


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


def sectors_html(f: dict[str, Any], count: int = SECTORS) -> str:
    rows = [s for s in f["sectors"] if s["value"] > 0][:count]
    prev = bool(rows) and rows[0]["chg_mn"] is not None
    cols = "150px 1fr 48px 62px 70px" + (" 76px" if prev else "")
    out = (f'<div class="m h" style="grid-template-columns:{cols}"><span style="text-align:left">Sector</span>'
           '<span style="text-align:left">Share of trade</span><span></span><span>Tk crore</span><span>Avg move</span>'
           + (f"<span>vs {mv.day_label(f['prev_date'])}</span>" if prev else "") + "</div>")
    for s in rows:
        cells = [f'<span><b>{s["share"]:.1f}%</b></span>', f'<span>{mv.crore(s["value"])}</span>',
                 f'<span class="{_cls(s["move"])}">{mv.signed(s["move"], 2)}</span>']
        if prev:
            cells.append(f'<span class="{_cls(s["chg_mn"])}">{mv.signed(s["chg_mn"] / 10, 1, "")} cr</span>')
        out += _row(cols, s["name"], s["share"] / rows[0]["share"] * 100, BLUE, *cells)
    return out


def chart_panels(f: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Title, side note and SVG of each history chart that has enough data."""
    out = []
    if len(f.get("ytd") or []) > 5:
        out.append((f"DSEX, {f['date'][:4]} to date", "", mv.line_svg(f["ytd"])))
    turnover = [(d, v / 10) for d, v in f["turnover_series"]][-40:]
    if len(turnover) > 2:
        avg = sum(v for _, v in turnover) / len(turnover)
        out.append(("Turnover, Tk crore", f"dashed: {len(turnover)}-session average, {avg:,.0f}", mv.bars_svg(turnover)))
    return out


def _title(text: str, note: str = "") -> str:
    return f'<div class="t"><span>{text}</span><span class="n">{note}</span></div>'


def report_html(c: dict[str, Any]) -> str:
    f, p, news, reg = c["f"], c["brief"], c["news"], c["reg"]
    session = f"{datetime.strptime(f['date'], '%Y-%m-%d'):%A}, {mv.day_label(f['date'], True)}"
    footer = lambda text, n: f'<div class="ft"><span>{text}</span><span>Page {n} of 2</span></div>'  # noqa: E731

    tiles = ""
    for label, value, chg, note in kpis(f):
        mark = f'<span class="{_cls(chg)}"><b>{"▲" if chg > 0 else "▼" if chg < 0 else "■"} {note}</b></span>' if chg is not None else note
        colour = ("up" if value.startswith("+") else "down") if label == "DSEX this year" else ""
        tiles += f'<div><div class="k">{label}</div><div class="v {colour}">{value}</div><div class="n">{mark or "&nbsp;"}</div></div>'
    panels = "".join(f'<div class="pn"><div class="pt"><span>{t}</span><span class="n">{n}</span></div>{svg}</div>'
                     for t, n, svg in chart_panels(f))
    limit = max((abs(r["PCT_CHANGE"]) for r in f["gainers"] + f["losers"]), default=0) or 1
    one = (
        f'<div class="ig"><div class="hd"><div class="r"><span>DSE daily infographic</span><span>{session}</span></div>'
        f'<div class="h">{html.escape(short(p["headline"], 95))}</div><div class="s">{html.escape(short(p["subhead"], 170))}</div></div>'
        f'<div class="bd"><div class="kp">{tiles}</div>'
        f'<div>{_title("Market breadth", "securities traded, by price change")}{breadth_html(f)}</div>'
        + (f'<div>{_title("The longer view")}<div class="co">{panels}</div></div>' if panels else "")
        + f'<div class="co"><div>{_title("Top gainers")}{movers_html(f["gainers"], limit, False)}</div>'
        f'<div>{_title("Weakest")}{movers_html(f["losers"], limit, True)}</div>'
        f'<div>{_title("Most traded", "Tk crore")}{active_html(f["active"])}</div></div>'
        f'<div>{_title("Where trade went", f"top {SECTORS} sectors on the main board; average move is weighted by trade value")}{sectors_html(f)}</div>'
        f'<div class="bt"><span style="color:{BLUE}">Bottom line</span>&ensp;{mv._rich(short(p["bottom"], 260))}</div></div>'
        + footer(html.escape(c["notes"]), 1) + "</div>")

    # Every text here is cut to a set number of lines, so the page always fits.
    items = "".join(f'<div class="it"><b class="c1">{html.escape(i["code"])}: {html.escape(i["title"])}</b>'
                    f'<div class="c3">{html.escape(i["text"])}</div></div>'
                    for i in news["items"]) or '<div class="n">No company disclosures stored for this session.</div>'
    top = max((n for _, n in news["topics"]), default=1)
    topics = "".join(_row("164px 1fr 24px", t, n / top * 100, "#9db7ec", f"<span><b>{n}</b></span>") for t, n in news["topics"])
    news_note = f"{news['total']} disclosures"
    reg_note = f"{len(reg['items'])} of {reg['total']} in the {REG_DAYS} days to {mv.day_label(c['reg_date'])}" if reg["items"] else ""
    updates = "".join(
        f'<div class="it rg"><b>{mv.day_label(r["date"])}</b><div><a class="c2" href="{html.escape(r["url"])}">{html.escape(r["title"])}</a>'
        + (f'<div class="c1">{html.escape(r["text"])}</div>' if r["text"] else "") + f'</div><div class="n">{html.escape(r["source"])}</div></div>'
        for r in reg["items"]) or f'<div class="n">No updates stored for the last {REG_DAYS} days.</div>'
    lists = lambda key: "".join(f'<li><div class="c2">{mv._rich(short(i, 110))}</div></li>' for i in p.get(key, [])[:4])  # noqa: E731
    watch = "".join(f'<div class="pn">{_title(title)}<ul>{lists(key)}</ul></div>'
                    for title, key in (("Watch", "watch"), ("Be cautious", "caution")) if p.get(key))
    stale = f' Could not be read in the last run: {", ".join(reg["failed"][:4])}.' if reg["failed"] else ""
    two = (
        f'<div class="ig"><div class="hd" style="padding:12px 36px"><div class="r"><span>DSE daily infographic: news, regulation and what to watch</span><span>{session}</span></div></div>'
        f'<div class="bd"><div>{_title("Company news", news_note)}<div class="g2">{topics}</div><div class="g2" style="margin-top:4px">{items}</div></div>'
        f'<div>{_title("Regulatory updates", reg_note)}{updates}</div>'
        f'<div class="co">{watch}</div></div>'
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


def _picture(body: str, height: int, scale: int = 2):
    from PIL import Image

    # Part of the window is lost to the browser's own bars, so ask for more and cut it off.
    data = _browse(document(body), "page.png", f"--window-size={PAGE_W},{height + 200}", f"--force-device-scale-factor={scale}")
    return Image.open(io.BytesIO(data)).convert("RGB").crop((0, 0, PAGE_W * scale, height * scale))


def _png_bytes(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()


def to_pdf(c: dict[str, Any]) -> bytes:
    return _browse(document(report_html(c)), "page.pdf", "--no-pdf-header-footer")


def to_png(c: dict[str, Any]) -> bytes:
    return _png_bytes(_picture(report_html(c), PAGE_H * 2))


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #
def _chart_pictures(c: dict[str, Any]) -> dict[str, bytes]:
    """The charts for Word, drawn on one sheet and cut apart."""
    f = c["f"]
    parts = [("breadth", 700, 52, breadth_html(f))]
    parts += [(title, 470, 214, svg) for title, _, svg in chart_panels(f)]
    parts.append(("sectors", 700, 26 + 27 * SECTORS, sectors_html(f)))
    top, boxes, body = 0, [], ""
    for name, w, h, inner in parts:
        body += f'<div style="position:absolute;left:0;top:{top}px;width:{w}px;height:{h}px;overflow:hidden">{inner}</div>'
        boxes.append((name, w, top, h))
        top += h + 10
    sheet = _picture(f'<div class="ig" style="height:{top}px;margin:0">{body}</div>', top, scale=3)
    return {n: _png_bytes(sheet.crop((0, y * 3, w * 3, (y + h) * 3))) for n, w, y, h in boxes}


def to_docx(c: dict[str, Any]) -> bytes:
    """The same content as an editable Word document: real text and tables, with the charts as pictures."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    f, p, news, reg = c["f"], c["brief"], c["news"], c["reg"]
    pictures = _chart_pictures(c)
    ink, muted = "0e1a2b", "55647a"
    rgb = lambda colour: RGBColor.from_string(colour.lstrip("#").upper())  # noqa: E731
    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin = page.right_margin = Cm(1.8)
    page.top_margin = page.bottom_margin = Cm(1.5)
    width = 17.4
    for name, size, colour in (("Normal", 10, ink), ("Title", 23, "#ffffff"), ("Heading 1", 14, BLUE), ("Heading 2", 11, ink)):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), rgb(colour)
        style.font.bold = name != "Normal"
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for theme in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{theme}"), None)
        for script, font in (("ascii", "Calibri"), ("hAnsi", "Calibri"), ("cs", "Nirmala UI")):
            fonts.set(qn(f"w:{script}"), font)
        style.paragraph_format.space_before = Pt({"Heading 1": 12, "Heading 2": 4}.get(name, 0))
        style.paragraph_format.space_after = Pt(4 if name != "Normal" else 3)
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

    tone = lambda v: GREEN if v > 0 else RED if v < 0 else ink  # noqa: E731
    session = f"{datetime.strptime(f['date'], '%Y-%m-%d'):%A}, {mv.day_label(f['date'], True)}"

    band = doc.add_table(rows=1, cols=1)
    band.autofit = False
    align(band)
    cell = band.cell(0, 0)
    cell.width = Cm(width)
    shade(cell, BLUE)
    write(cell.paragraphs[0], f"DSE daily infographic  ·  {session}", "#ffffff", bold=True)
    cell.add_paragraph(p["headline"].replace("**", ""), style="Title")
    write(cell.add_paragraph(), p["subhead"], "#ffffff", size=11.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)

    tiles = kpis(f)
    table = doc.add_table(rows=1, cols=len(tiles))
    align(table)
    for cell, (label, value, chg, note) in zip(table.rows[0].cells, tiles):
        shade(cell, "#eef3fb")
        write(cell.paragraphs[0], label, muted, bold=True, size=9)
        colour = tone(f["ytd_pct"]) if label == "DSEX this year" else ink
        write(cell.add_paragraph(), value, colour, bold=True, size=16)
        mark = "" if chg is None else "▲ " if chg > 0 else "▼ " if chg < 0 else "■ "
        write(cell.add_paragraph(), mark + note, muted if chg is None else tone(chg), bold=chg is not None, size=9)

    doc.add_heading("Market breadth", 1)
    picture(doc.add_paragraph(), "breadth", width, f"{f['adv']} securities rose, {f['unch']} were unchanged and {f['dec']} fell")
    panels = chart_panels(f)
    if panels:
        table = doc.add_table(rows=1, cols=len(panels))
        align(table)
        for cell, (title, note, _) in zip(table.rows[0].cells, panels):
            write(cell.paragraphs[0], title, BLUE, bold=True)
            if note:
                write(cell.paragraphs[0], f"  {note}", muted, size=8)
            picture(cell.add_paragraph(), title, width / 2 - 0.5, f"Chart: {title}")

    doc.add_heading("Movers and most traded", 1)
    rows = [[(h, muted) for h in ("Top gainers", "Change", "Weakest", "Change", "Most traded", "Tk crore")]]
    for i in range(max(len(f["gainers"]), len(f["losers"]), len(f["active"]))):
        row = []
        for group, key in ((f["gainers"], "PCT_CHANGE"), (f["losers"], "PCT_CHANGE"), (f["active"], "VALUE_MN")):
            if i < len(group):
                v = group[i][key]
                row += [(group[i]["TRADING_CODE"], ink), (mv.crore(v), ink) if key == "VALUE_MN" else (mv.signed(v), tone(v))]
            else:
                row += [("", ink), ("", ink)]
        rows.append(row)
    grid(rows, [3.4, 2.4] * 3, names=(0, 2, 4))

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
        write(doc.add_paragraph(), f"No updates stored for the last {REG_DAYS} days.", muted)

    doc.add_heading("What to watch", 1)
    for title, key in (("Watch", "watch"), ("Be cautious", "caution")):
        if p.get(key):
            doc.add_heading(title, 2)
            for item in p[key][:5]:
                write(doc.add_paragraph(style="List Bullet"), item)
    write(doc.add_paragraph(), f"{c['notes']} English summaries of regulatory documents are not official; the linked document is.",
          muted, size=8)
    doc.core_properties.title = f"DSE daily infographic {f['date']}"
    doc.core_properties.author = "DSE AI Agent"
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
MAKERS = {"pdf": to_pdf, "docx": to_docx, "png": to_png}


def file_name(date: str, kind: str) -> str:
    return f"dse_infographic_{date}.{kind}"


def make(kind: str, trades: pd.DataFrame, news: pd.DataFrame, date: str, markdown: str | None) -> bytes:
    return MAKERS[kind](build(trades, news, date, markdown))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the daily infographic.")
    parser.add_argument("--date", help="Stored trading date (YYYY-MM-DD). Default: the latest.")
    parser.add_argument("--formats", nargs="+", choices=list(FORMATS), default=list(FORMATS))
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
    content = build(trades, agent.load_news(), date, brief.read_text(encoding="utf-8") if brief.exists() else None)
    mv.PAGE_DIR.mkdir(exist_ok=True)
    failed = 0
    for kind in args.formats:
        try:
            path = mv.PAGE_DIR / file_name(date, kind)
            path.write_bytes(MAKERS[kind](content))
            log.info("Saved %s", path)
        except Exception as exc:  # noqa: BLE001 - one format failing must not stop the others
            log.error("%s failed: %s", kind, exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
