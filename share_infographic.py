"""
share_infographic.py - A one-page infographic for one share: score, price chart, company figures, owners and risk plan.

    python share_infographic.py                 # the Top 10 of the latest session: one PDF, and PNG files in a ZIP
    python share_infographic.py --code SIMTEX    # one share, as PDF and PNG

It shows what the selection engine already worked out and adds no judgement of its own. Files go to
dashboard_output/, which is not tracked in git. Nothing is made where named signals are switched off.
"""

from __future__ import annotations

import argparse
import html
import io
import logging
import math
import sys
import zipfile
from typing import Any

import infographic as ig
import investment_rules as rules
import market_view as mv

log = logging.getLogger("share")
W, H = ig.PAGE_W, ig.PAGE_H
INK, MUTED, LINE, BLUE, NAVY, GREEN, RED = "#0e1a2b", "#55647a", "#d5deec", ig.BLUE, ig.NAVY, ig.GREEN, ig.RED
MARKS = {"BUY": ("▲", "#0b7a43"), "HOLD": ("■", "#1746c8"), "WATCH": ("●", "#8a5a00"), "AVOID": ("▼", "#55647a"), "EXIT": ("✕", "#b3202c")}
RISK = {"Low": GREEN, "Medium": "#8a5a00", "High": RED}
# Neighbouring slices were checked for colour-blind readers. Grey is for everyone who is in no other group.
OWNERS = (("sponsor", "Sponsor/director", "#1746c8"), ("govt", "Government", "#e0a000"), ("institution", "Institution", "#00a184"),
          ("foreign", "Foreign", "#e8652a"), ("public", "Public (retail)", "#8a97a8"))
CHUNK = 5  # pages drawn at once: a browser cannot draw a picture taller than about 16,000 pixels

CSS = f"""
<style>
.sc{{width:{W}px;height:{H}px;overflow:hidden;background:#fff;color:{INK};margin:0 auto;display:flex;flex-direction:column;
 font-family:Inter,'Segoe UI','Noto Sans',system-ui,sans-serif;font-size:12px;line-height:1.4}}
.sc *{{box-sizing:border-box}}
.sc .hd{{background:{NAVY};color:#fff;padding:16px 32px 15px;display:flex;justify-content:space-between;align-items:flex-end;gap:20px}}
.sc .hd .c{{display:flex;align-items:center;gap:14px;font-size:34px;font-weight:800;line-height:1.1;letter-spacing:-.4px}}
.sc .hd .g{{font-size:14px;font-weight:800;letter-spacing:.4px;background:#fff;border-radius:6px;padding:5px 11px;white-space:nowrap}}
.sc .hd .s{{font-size:13px;margin-top:6px;color:#d3def5;max-width:545px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.sc .hd .w{{text-align:right;white-space:nowrap;font-size:12px;color:#d3def5}}.sc .hd .w b{{display:block;font-size:15px;color:#fff}}
.sc .bd>*{{flex-shrink:0}}.sc .bd{{flex:1;min-height:0;padding:13px 32px 0;display:flex;flex-direction:column;justify-content:space-between;gap:11px}}
.sc .bx{{border:1px solid {LINE};border-radius:8px;padding:9px 14px;min-width:0}}
.sc .t{{font-size:13px;font-weight:800;display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:5px}}
.sc .n{{font-size:11px;font-weight:500;color:{MUTED}}}
.sc .up{{color:{GREEN}}}.sc .down{{color:{RED}}}
.sc .a{{display:grid;grid-template-columns:190px 1fr;gap:28px;align-items:center}}
.sc .big{{font-size:30px;font-weight:800;line-height:1.15;letter-spacing:-.4px;white-space:nowrap}}
.sc .kp{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
.sc .kp>div{{background:#f1f5fb;border-radius:8px;padding:6px 12px}}
.sc .k{{font-size:11px;font-weight:600;color:{MUTED}}}.sc .v{{font-size:18px;font-weight:800;line-height:1.35;white-space:nowrap}}
.sc .r1{{display:grid;grid-template-columns:1fr 250px;gap:12px}}.sc .r2{{display:grid;grid-template-columns:1fr 292px;gap:12px}}
.sc .r3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.sc svg{{display:block;width:100%;height:auto}}
.sc .f{{display:grid;grid-template-columns:172px 1fr 26px 76px;gap:9px;align-items:center;padding:3.5px 0}}
.sc .f u{{display:block;height:11px;background:#e9eef6;border-radius:0 3px 3px 0;text-decoration:none}}.sc .f u i{{display:block;height:100%;background:{BLUE};border-radius:0 3px 3px 0}}
.sc .f b,.sc .f span{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.sc .f.x{{border-top:1px solid {LINE};margin-top:3px;padding-top:5px;font-weight:800}}
.sc .q{{display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-bottom:1px solid {LINE}}}.sc .q:last-of-type{{border-bottom:0}}
.sc .q span{{color:{MUTED}}}.sc .q b{{text-align:right;font-variant-numeric:tabular-nums}}
.sc .o{{display:grid;grid-template-columns:10px 1fr 52px 74px;gap:7px;align-items:center;padding:1.5px 0}}
.sc .o i{{width:10px;height:10px;border-radius:2px}}.sc .o b,.sc .o span{{text-align:right;font-variant-numeric:tabular-nums}}
.sc .li{{position:relative;padding:2px 0 2px 13px;font-size:11.5px;line-height:1.33}}.sc .li:before{{content:"";position:absolute;left:0;top:7px;width:5px;height:5px;border-radius:50%;background:var(--d)}}
.sc .ft{{padding:8px 32px 11px;font-size:10px;line-height:1.45;color:{MUTED}}}
</style>
"""


def esc(x: Any) -> str:
    return html.escape(str(x))


def ok(x: Any) -> bool:
    return x is not None and x == x


def num(x: float | None, nd: int = 2, suffix: str = "") -> str:
    return f"{x:,.{nd}f}{suffix}" if ok(x) else "–"


def move(x: float | None, nd: int = 1, suffix: str = "%") -> str:
    return mv.signed(x, nd, suffix) if ok(x) else "–"


def tone(x: float | None) -> str:
    return "" if not ok(x) or not x else "up" if x > 0 else "down"


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:].rstrip(".")


def _text(x: float, y: float, text: str, colour: str = MUTED, size: float = 11, anchor: str = "start", bold: bool = False) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" style="fill:{colour};font-size:{size}px;font-weight:{700 if bold else 500}">{esc(text)}</text>'


# --------------------------------------------------------------------------- #
# Drawings
# --------------------------------------------------------------------------- #
def score_svg(score: float) -> str:
    """The score on a line from 0 to 100, with the two limits that decide the signal."""
    w, x = 500, lambda v: 6 + 488 * v / 100
    s = min(100, max(0, score))
    out = [f'<svg viewBox="0 0 {w} 48" role="img" aria-label="Risk-adjusted score {score:.0f} of 100">',
           f'<rect x="6" y="20" width="488" height="10" rx="5" fill="#e3eaf5"/><rect x="6" y="20" width="{max(10, x(s) - 6):.1f}" height="10" rx="5" fill="{BLUE}"/>']
    for limit, label in ((rules.WATCH_SCORE, f"below {rules.WATCH_SCORE}: AVOID"), (rules.BUY_SCORE, f"{rules.BUY_SCORE} or more for BUY")):
        out.append(f'<line x1="{x(limit):.1f}" x2="{x(limit):.1f}" y1="9" y2="36" stroke="{INK}" stroke-width="1.5"/>')
        out.append(_text(x(limit), 46, label, MUTED, 10.5, "end" if limit == rules.WATCH_SCORE else "start"))
    out.append(f'<circle cx="{x(s):.1f}" cy="25" r="7" fill="{BLUE}" stroke="#fff" stroke-width="2"/>')
    return "".join(out) + "</svg>"


def ticks(lo: float, hi: float) -> list[float]:
    """Two to five round numbers between the two values."""
    rough = (hi - lo) / 4
    size = 10 ** math.floor(math.log10(rough))
    step = next(size * k for k in (1, 2, 2.5, 5, 10) if size * k >= rough)
    return [round(step * i, 6) for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def price_svg(prices: list[tuple[str, float, float]], plan: dict) -> str:
    """Closing price with the stop and target, and volume below it on its own scale."""
    w, left, right, top, base, vtop, vbase = 470, 40, 86, 8, 116, 126, 154
    if len(prices) < 2:
        return '<div class="n">Not enough price history for a chart.</div>'
    marks = [plan[k] for k in ("stop", "target") if ok(plan.get(k))]
    values = [p for _, p, _ in prices] + marks
    lo, hi = min(values), max(values)
    pad = (hi - lo or hi * 0.02 or 1) * 0.06
    lo, hi = lo - pad, hi + pad
    step = (w - left - right) / len(prices)
    x = lambda i: left + step * (i + 0.5)  # noqa: E731
    y = lambda v: base - (v - lo) / (hi - lo) * (base - top)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} 170" role="img" aria-label="Closing price and volume over {len(prices)} sessions">']
    for v in ticks(lo, hi):
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e9eef6"/>' + _text(left - 6, y(v) + 3.5, f"{v:,.10g}", MUTED, 10, "end"))
    labels = [(y(prices[-1][1]), f"Close {prices[-1][1]:,.2f}", INK)]
    for key, colour in (("target", GREEN), ("stop", RED)):
        if ok(plan.get(key)):
            v = plan[key]
            out.append(f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{colour}" stroke-width="1.5" stroke-dasharray="5 4"/>')
            labels.append((y(v), f"{key.title()} {v:,.2f}", colour))
    labels.sort()
    for i in range(1, len(labels)):  # keep the names at the right at least one line apart
        labels[i] = (max(labels[i][0], labels[i - 1][0] + 13), *labels[i][1:])
    over = max(0, labels[-1][0] - (base + 2))
    out += [_text(w - right + 9, at - over + 3.5, text, colour, 10.5, bold=True) for at, text, colour in labels]
    out.append(f'<polyline points="{" ".join(f"{x(i):.1f},{y(p):.1f}" for i, (_, p, _) in enumerate(prices))}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    out.append(f'<circle cx="{x(len(prices) - 1):.1f}" cy="{y(prices[-1][1]):.1f}" r="4" fill="{BLUE}" stroke="#fff" stroke-width="2"/>')
    most = max(v for *_, v in prices) or 1
    for i, (_, _, v) in enumerate(prices):
        tall = v / most * (vbase - vtop)
        out.append(f'<rect x="{x(i) - step / 2 + 1:.1f}" y="{vbase - tall:.1f}" width="{step - 2:.1f}" height="{tall:.1f}" fill="{BLUE if i == len(prices) - 1 else "#a9bde8"}"/>')
    out.append(_text(w - right + 9, vbase - 4, "Volume", MUTED, 10.5))
    out.append(_text(left, 167, mv.day_label(prices[0][0]), MUTED, 10) + _text(w - right, 167, mv.day_label(prices[-1][0]), MUTED, 10, "end"))
    return "".join(out) + "</svg>"


def donut_svg(parts: list[tuple[float, str]], middle: str, label: str) -> str:
    total, at, r, c = sum(v for v, _ in parts) or 1, 0.0, 44, 60
    around = 2 * math.pi * r
    out = ['<svg viewBox="0 0 120 120" role="img" aria-label="Shareholding by group">']
    several = sum(v > 0 for v, _ in parts) > 1
    for v, colour in parts:
        size = v / total * around
        if size > 0:
            drawn = max(0.8, size - (2 if several else 0))  # a thin gap between slices
            out.append(f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="{colour}" stroke-width="20" stroke-dasharray="{drawn:.2f} {around - drawn:.2f}" stroke-dashoffset="{-at:.2f}" transform="rotate(-90 {c} {c})"/>')
        at += size
    return "".join(out) + _text(c, 61, middle, INK, 16, "middle", True) + _text(c, 74, label, MUTED, 9, "middle") + "</svg>"


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #
def prices_of(panel, code: str, date: str, count: int = 60) -> list[tuple[str, float, float]]:
    close, volume = panel.close.loc[:date, code].tail(count), panel.volume.loc[:date, code]
    return [(str(d), float(p), float(volume.get(d) or 0) if volume.get(d) == volume.get(d) else 0.0) for d, p in close.items() if p == p and p > 0]


def tiles(r: dict) -> list[tuple[str, str, str, str, str]]:
    """Name, value, value colour, note, note colour."""
    f = r["fundamentals"] or {}
    pe, eps, growth, cap = f.get("pe"), f.get("eps"), f.get("eps_growth"), f.get("market_cap_mn")
    pe_note = (f"sector median {f['sector_pe']:.1f}" if ok(f.get("sector_pe")) else "no sector figure") if ok(pe) else "loss-making" if ok(eps) and eps <= 0 else "not available"
    doubt = any("NAV" in x for x in f.get("issues") or [])
    return [
        ("30-session return", move(r["r30"]), tone(r["r30"]), f"7 sessions {move(r['r7'])}", ""),
        ("Volume", f"{num(r['vol_ratio'], 1)}x average" if ok(r["vol_ratio"]) else "–", "", f"{num(r['volume'] / 1e6)}m shares traded", ""),
        ("P/E", num(pe, 1), "", pe_note, ""),
        ("EPS", f"Tk {num(eps)}" if ok(eps) else "–", "", f"{move(growth)} growth" if ok(growth) else "growth not available", tone(growth)),
        ("NAV per share", f"Tk {num(f.get('nav'))}" if ok(f.get("nav")) else "–", "", "source figures disagree" if doubt else f"price is {f['pb']:.1f}x NAV" if ok(f.get("pb")) else "not available", "down" if doubt else ""),
        ("Market value", f"Tk {num(cap / 10, 0)} crore" if ok(cap) else "–", "", f"free float {f['free_float']:.2f}%" if ok(f.get("free_float")) else "free float not available", ""),
        ("Dividend yield", num(f.get("dividend_yield"), 1, "%"), "", f"credit rating {esc(f['credit_rating'])}" if f.get("credit_rating") else "cash dividend, last year", ""),
        ("Risk score", f"{r['risk']:.0f} of 100", "", f"{r['risk_level']} risk" + (f", {r['volatility']:.0f}% volatility" if ok(r["volatility"]) else ""), "risk")]


def _box(title: str, body: str, note: str = "") -> str:
    return f'<div class="bx"><div class="t"><span>{title}</span><span class="n">{note}</span></div>{body}</div>'


def _list(items: list[str], colour: str, empty: str) -> str:
    return "".join(f'<div class="li" style="--d:{colour}">{esc(sentence(x))}</div>' for x in items) or f'<div class="n">{esc(empty)}</div>'


def owners_box(r: dict) -> str:
    o = r["ownership"] or {}
    if "sponsor" not in o:
        return _box("Who owns it", '<div class="n">No shareholding figures are stored for this share.</div>')
    changes = "previous" in o
    rows = "".join(f'<div class="o"><i style="background:{colour}"></i><div>{name}</div><b>{o[key]:.2f}%</b><span>'
                   + (move(o.get(f"{key}_change"), 2, "") if o.get(f"{key}_change") else "0.00" if ok(o.get(f"{key}_change")) else "–") + "</span></div>"
                   for key, name, colour in OWNERS if key != "govt" or o["govt"])
    key, name, _ = max(OWNERS, key=lambda x: o[x[0]])
    donut = donut_svg([(o[k], c) for k, _, c in OWNERS], f"{o[key]:.0f}%", name.split(" (")[0].split("/")[0].lower())
    head = f'<div class="o n"><i></i><div></div><span>held</span><span>since {mv.day_label(o["previous"])}</span></div>' if changes else ""
    note = f"{mv.day_label(o['as_of'], True)}"
    return _box("Who owns it", f'<div style="width:88px;margin:0 auto 2px">{donut}</div>{head}{rows}', note)


def page_html(r: dict, result: dict, panel) -> str:
    f, p, date = r["fundamentals"] or {}, r["plan"], result["date"]
    mark, colour = MARKS[r["signal"]]
    prices = prices_of(panel, r["code"], date)
    sector = mv.SECTOR_NAMES.get(r["sector"], r["sector"])
    about = " · ".join(esc(x) for x in (r.get("company"), sector, f"Category {r['category']}") if x)
    place = f"No. {r['rank']} of the top {len(result['top'])}" if r.get("rank") else "Not in the Top 10"
    head = (f'<div class="hd"><div><div class="c"><span>{esc(r["code"])}</span><span class="g" style="color:{colour}">{mark} {r["signal"]}</span></div><div class="s">{about}</div></div>'
            f'<div class="w"><b>{place}</b>After the close of {mv.day_label(date, True)}</div></div>')

    cut = r["total"] - r["risk_adjusted"]
    coverage = "" if r["coverage"] > 0.995 else f" Data stands behind {r['coverage']:.0%} of the score."
    day = r["r1"] if ok(r["r1"]) else r["pct_change"]  # close to close; the exchange's own figure uses the last trade
    verdict = (f'<div class="a"><div><div class="k">Closing price</div><div class="big">Tk {num(r["close"])}</div><div class="{tone(day)}" style="font-weight:700">{move(day)} on the day</div></div>'
               f'<div><div class="t" style="margin-bottom:0"><span>Risk-adjusted score <span style="font-size:20px">{r["risk_adjusted"]:.0f}</span> of 100</span>'
               f'<span class="n">{r["total"]:.1f} from eight factors, less {cut:.1f} for risk.{coverage}</span></div>{score_svg(r["risk_adjusted"])}</div></div>')
    kpis = '<div class="kp">' + "".join(
        f'<div><div class="k">{k}</div><div class="v {c}">{v}</div><div class="n {"" if nc == "risk" else nc}"' + (f' style="color:{RISK.get(r["risk_level"], MUTED)};font-weight:600"' if nc == "risk" else "") + f">{n}</div></div>"
        for k, v, c, n, nc in tiles(r)) + "</div>"

    if p:
        plan = "".join(f"<div class=\"q\"><span>{k}</span><b{style}>{v}</b></div>" for k, v, style in (
            ("Stop", f"Tk {p['stop']:,.2f} (−{p['stop_pct']:.1f}%)", f' style="color:{RED}"'),
            ("First target", f"Tk {p['target']:,.2f} ({move((p['target'] / r['close'] - 1) * 100)})", f' style="color:{GREEN}"'),
            ("Reward to risk", f"{max(p['reward_risk'], 0):.2f}x, needs {rules.BUY_MIN_REWARD_RISK}x", ""),
            ("Size limit, shares", f"{p['shares']:,} (Tk {p['position_tk']:,.0f})", "")))
        plan += f'<div class="n" style="margin-top:4px">Size: Tk {rules.EXAMPLE_PORTFOLIO_TK / 1e5:,.0f} lakh portfolio, losing at most {rules.RISK_PER_TRADE:.0%} at the stop. Reward is after costs.{"" if r["signal"] == "BUY" else " For reference only, as this is not a BUY."}</div>'
    else:
        plan = '<div class="n">Not enough price history for a stop.</div>'
    r1 = f'<div class="r1">{_box("Price and volume", price_svg(prices, p), f"last {len(prices)} sessions")}{_box("Risk and trade plan", plan)}</div>'

    factors = "".join(
        f'<div class="f"><div>{rules.LABELS[k]}</div><u><i style="width:{s or 0:.0f}%"></i></u><b>{"–" if s is None else f"{s:.0f}"}</b><span class="n">' + ("no data" if s is None else f"{s * rules.WEIGHTS[k] / 100:.1f} of {rules.WEIGHTS[k]}") + "</span></div>"
        for k, s in sorted(r["scores"].items(), key=lambda x: -rules.WEIGHTS[x[0]]))
    known = sum(s * rules.WEIGHTS[k] / 100 for k, s in r["scores"].items() if s is not None)
    weight = sum(rules.WEIGHTS[k] for k, s in r["scores"].items() if s is not None)
    factors += f'<div class="f x"><div>All factors</div><div></div><b></b><span>{known:.1f} of {weight}</span></div>'
    r2 = f'<div class="r2">{_box("What makes up the score", factors, "score out of 100, then points")}{owners_box(r)}</div>'

    def explain(items: list[str], high: bool) -> list[str]:
        more = " and that is high" if high else f", against a sector median of {f['sector_pe']:.1f}" if ok(f.get("sector_pe")) else ""
        return [x + more if x.startswith("P/E is ") and x[7:].replace(".", "").isdigit() else x for x in items]

    against = explain(r["bad"][:4], True)
    if r["driver"].startswith("No verified"):
        against = [*against[:4], r["driver"]]
    if r["signal"] == "BUY":
        third = _box("What would break the case", _list([r["invalidation"]], MUTED, ""))
    else:
        third = _box("Still needed for a BUY" if r["signal"] in ("WATCH", "HOLD") else f"Reason for {r['signal']}", _list(r["unmet"][:5], BLUE, "Nothing") + (
            '<div class="t" style="margin:6px 0 4px">What would break the case</div>' + _list([r["invalidation"]], MUTED, "") if len(r["unmet"]) <= 3 else ""))
    r3 = (f'<div class="r3">{_box("In its favour", _list(explain(r["good"][:5], False), GREEN, "Nothing stands out."))}{_box("Red flags", _list(against, RED, "No warning in the stored data."))}{third}</div>')

    sources = f"Prices and news: DSE, {mv.day_label(date, True)}."
    if f:
        sources += f" Company figures: {'CSE' if 'cse.com.bd' in str(f.get('source')) else 'stored accounts'}, as of {mv.day_label(f['as_of'], True)}" + ("." if f.get("verified") else ", not verified (" + ", ".join(f.get("issues", [])) + ").")
    else:
        sources += " No company figures are stored."
    foot = f'<div class="ft"><b>Sources.</b> {esc(sources)} <b>Please note.</b> {esc(rules.DISCLAIMER)}</div>'
    return f'<div class="sc">{head}<div class="bd">{verdict}{kpis}{r1}{r2}{r3}</div>{foot}</div>'


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def document(body: str) -> str:
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">"
            f"<title>DSE share infographic</title>{CSS}<style>@page{{size:A4;margin:0}}html,body{{margin:0;background:#fff}}"
            "*{-webkit-print-color-adjust:exact;print-color-adjust:exact}.sc{break-after:page}.sc:last-child{break-after:auto}"
            f"</style></head><body>{body}</body></html>")


def to_pdf(rows: list[dict], result: dict, panel) -> bytes:
    """One page for each share."""
    return ig._browse(document("".join(page_html(r, result, panel) for r in rows)), "page.pdf", "--no-pdf-header-footer")


def to_pngs(rows: list[dict], result: dict, panel) -> list[bytes]:
    """One picture for each share, in the same order."""
    out = []
    for i in range(0, len(rows), CHUNK):
        part = rows[i:i + CHUNK]
        image = ig._picture("".join(page_html(r, result, panel) for r in part), H * len(part), make=document)
        out += [ig._png_bytes(image.crop((0, H * 2 * k, W * 2, H * 2 * (k + 1)))) for k in range(len(part))]
    return out


def to_zip(rows: list[dict], result: dict, panel) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # PNG is compressed already
        for r, data in zip(rows, to_pngs(rows, result, panel)):
            z.writestr((f"{r['rank']:02d}_" if r.get("rank") else "") + file_name(result["date"], "png", r["code"]), data)
    return out.getvalue()


def file_name(date: str, kind: str, code: str | None = None) -> str:
    return f"dse_share_{code}_{date}.{kind}" if code else f"dse_top10_shares_{date}.{kind}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create one-page share infographics.")
    parser.add_argument("--code", help="One trading code. Default: the whole Top 10.")
    args = parser.parse_args(argv)
    import agent
    import investment_dashboard
    import stock_scoring_engine

    logging.basicConfig(force=True, level=logging.INFO, format="%(asctime)s | %(levelname)-7s | share | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if not rules.signals_enabled():
        log.info("Stock signals are off for this public copy, so no share infographic was made.")
        return 0
    trades = agent.load_trades()
    engine = stock_scoring_engine.Engine(trades, agent.load_news())
    result = engine.rank(str(trades["DATE"].max()))
    investment_dashboard.names(result, engine.news)
    code = args.code.upper() if args.code else None
    if code and code not in result["rows"]:
        log.error("%s is not in the stored data.", code)
        return 1
    rows = [result["rows"][code]] if code else result["top"]
    if not rows:
        log.info("No share qualified, so there is nothing to draw.")
        return 0
    return save(rows, result, engine.panel, code)


def save(rows: list[dict], result: dict, panel, code: str | None = None) -> int:
    mv.PAGE_DIR.mkdir(exist_ok=True)
    failed = 0
    for kind, make in (("pdf", to_pdf), ("png", lambda *a: to_pngs(*a)[0]) if code else ("zip", to_zip)):
        path = mv.PAGE_DIR / file_name(result["date"], kind, code)
        try:
            path.write_bytes(make(rows, result, panel))
            log.info("Saved %s", path)
        except Exception as exc:  # noqa: BLE001 - one format failing must not stop the other
            log.error("%s failed: %s", kind, exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
