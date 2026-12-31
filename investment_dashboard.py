"""
investment_dashboard.py - The stock selection pages of the dashboard, and the daily investment report.

    python investment_dashboard.py      # saves the report as PDF, Excel and CSV in dashboard_output/

Everything shown comes from the rules engine. Facts, model output and interpretation are labelled apart.
"""

from __future__ import annotations

import html
import importlib.util
import io
import json
import logging
import sys
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

import backtesting_engine
import company_data
import disclosure_analyzer as da
import infographic
import investment_rules as rules
import market_view as mv
import prediction_engine
import share_infographic
import stock_scoring_engine as engine_mod

BLUE, ORANGE, GREY = "#1746c8", "#c2570c", "#8a97a8"
SIGNALS = {"BUY": ("▲", "#0b7a43"), "HOLD": ("■", "#1746c8"), "WATCH": ("●", "#8a5a00"), "AVOID": ("▼", "#55647a"), "EXIT": ("✕", "#b3202c")}
OFF_TEXT = ("Named stock signals are switched off on this public copy. The private desktop version shows them. "
            "To show them here, set STOCK_SIGNALS to on. Check first that you may publish stock recommendations.")
CSS = """<style>
.dse .sig{display:inline-block;color:#fff;font-size:12px;font-weight:700;border-radius:4px;padding:2px 8px;white-space:nowrap}
.dse .card{border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin-top:14px;break-inside:avoid}
.dse .ch{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap;font-size:19px;font-weight:800}
.dse .ch .n{font-weight:500}.dse .ch .r{color:var(--blue)}
.dse table.tight th,.dse table.tight td{padding-left:5px;padding-right:5px;font-size:13px}
.dse .bars{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:10px 0}
.dse .bars .t{height:6px;border-radius:3px;background:#dfe6f1;margin-top:3px}.dse .bars .t i{display:block;height:6px;border-radius:3px;background:var(--blue)}
.dse .facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:4px 18px;font-size:13.5px;margin:8px 0}
.dse .facts span{color:var(--mut)}
.dse td.l,.dse th.l{text-align:left;white-space:normal}
</style>"""


HOLDERS = (("sponsor", "Sponsor/director"), ("govt", "Government"), ("institution", "Institution"), ("foreign", "Foreign"), ("public", "Public"))


def esc(x: Any) -> str:
    return html.escape(str(x))


def num(x: float | None, nd: int = 2, suffix: str = "", sign: bool = False) -> str:
    if x is None or x != x:
        return "not available"
    return mv.signed(x, nd, suffix) if sign else f"{x:,.{nd}f}{suffix}"


def badge(signal: str) -> str:
    mark, colour = SIGNALS[signal]
    return f'<span class="sig" style="background:{colour}">{mark} {signal}</span>'


def _sentence(items: list[str]) -> str:
    text = "; ".join(items)
    return text[0].upper() + text[1:] + "." if text else ""


# --------------------------------------------------------------------------- #
# HTML shared by the dashboard and the PDF
# --------------------------------------------------------------------------- #
def prediction_text(code: str, validation: dict) -> str:
    p = validation.get("predictions", {}).get(code, {})
    parts = [f"{n} sessions: {p[f'p{n}_{k}']:.0%} chance to {label} (models differ by {p[f'p{n}_{k}_spread']:.0%})"
             for n in rules.HORIZONS for k, label in (("rise", "rise"), ("beat", "beat DSEX")) if f"p{n}_{k}" in p]
    return "; ".join(parts) or "No forecast is shown, because the models have not passed their tests yet."


def summary_html(result: dict) -> str:
    top, regime = result["top"], result["regime"]
    d = result["date"]
    counts = {s: sum(r["signal"] == s for r in top) for s in SIGNALS}
    tiles = (("Market trend", regime["name"], regime["why"]), ("Shares that qualify", f"{result['eligible']} of {result['listed']}", "after the eligibility checks"),
             ("In the list", str(len(top)), ", ".join(f"{n} {s}" for s, n in counts.items() if n) or "none qualified"),
             ("With company accounts", str(sum(1 for r in top if r["scores"]["fundamental"] is not None)), "of the shares in the list"))
    kpis = "".join(f'<div><div class="k">{k}</div><div class="v">{esc(v)}</div><div class="n">{esc(n)}</div></div>' for k, v, n in tiles)
    body = "".join(
        f"<tr><td>{r['rank']}</td><td class=\"l\"><b>{esc(r['code'])}</b></td><td>{badge(r['signal'])}</td><td>{r['risk_adjusted']:.0f}</td><td>{r['total']:.0f}</td>"
        f"<td>{r['coverage']:.0%}</td><td>{r['close']:,.2f}</td>" + "".join(f"<td>{mv.signed(r[k], 1) if r[k] == r[k] else '–'}</td>" for k in ("r1", "r7", "r30"))
        + f"<td>{num(r['vol_ratio'], 1, 'x') if r['vol_ratio'] == r['vol_ratio'] else '–'}</td><td>{r['risk_level']}</td></tr>" for r in top)
    head = ("<tr><th>#</th><th class=\"l\">Share</th><th>Signal</th><th>Risk-adjusted</th><th>Score</th><th>Data</th><th>Close, Tk</th><th>1 session</th><th>7 sessions</th>"
            "<th>30 sessions</th><th>Volume</th><th>Risk</th></tr>")
    why = ""
    if len(top) < rules.TOP_N:
        why = f"Only {len(top)} shares qualified, and the list is not filled up with weaker ones. "
    why += "Left out: " + ", ".join(f"{k.lower() if not k.startswith('Z') else k} {n}" for k, n in result["excluded"].items()) + "."
    if result["passed_over"]:
        why += f" At most {rules.MAX_PER_SECTOR} per sector are listed, so {', '.join(result['passed_over'])} scored well but were passed over."
    if not any(r["signal"] == "BUY" for r in top):
        why += " There is no BUY: a BUY needs every check to pass, and each share below says which one is missing."
    gaps = f" {len(result['missing_sessions'])} trading days are missing from the stored prices, so multi-session figures cover more time than their names say." if result["missing_sessions"] else ""
    return mv._frame(
        f'<div class="top"><div><div class="eye">Investment candidates · DSE</div><div class="hl">Top {len(top) or "10"} <b>by risk-adjusted score</b></div></div>'
        f'<div class="meta">After the close of <b>{mv.day_label(d, True)}</b></div></div><div class="kpis">{kpis}</div>'
        + (f'<div class="scroll"><table class="tight"><thead>{head}</thead><tbody>{body}</tbody></table></div>' if top else "")
        + f'<div class="bl" style="margin-top:14px"><b class="t">Reading the list</b>{esc(why + gaps)}</div><div class="ft">{esc(rules.DISCLAIMER)}</div>')


def ownership_text(r: dict) -> str:
    o = r["ownership"] or {}
    if "sponsor" not in o:
        text = "No shareholding figures are stored."
    elif "previous" not in o:
        text = f"As of {mv.day_label(o['as_of'], True)}. No earlier month is stored to compare."
    else:
        moves = [f"{name} {o[f'{k}_change']:+.2f}" for k, name in (("sponsor", "sponsors and directors"), ("institution", "institutions"), ("foreign", "foreign"), ("public", "public")) if o[f"{k}_change"]]
        text = f"Change from {mv.day_label(o['previous'], True)} to {mv.day_label(o['as_of'], True)}, in points: " + (", ".join(moves) or "none") + "."
        if o.get("foreign_net_mn"):
            text += f" That is about Tk {abs(o['foreign_net_mn']) / 10:,.1f} crore of net foreign {'buying' if o['foreign_net_mn'] > 0 else 'selling'} at today's price (an estimate)."
    if len(r["foreign"]):
        last = r["foreign"].iloc[-1]
        text += f" Foreign trades on {mv.day_label(last['DATE'])}: bought Tk {last['BUY_MN']:,.1f} mn, sold Tk {last['SELL_MN']:,.1f} mn."
    return text


def card_html(r: dict, result: dict, validation: dict, panel=None) -> str:
    """The questions an investor asks about one share, each answered from stored data."""
    f, p, o = r["fundamentals"] or {}, r["plan"], r["ownership"] or {}
    bars = "".join(f'<div><div class="k">{rules.LABELS[k]}</div><b>{"no data" if s is None else f"{s:.0f}"}</b> <span class="n">× {rules.WEIGHTS[k]}%'
                   + (f" = {s * rules.WEIGHTS[k] / 100:.1f}" if s is not None else "") + f'</span><div class="t"><i style="width:{s or 0:.0f}%"></i></div></div>' for k, s in r["scores"].items())
    facts = [("Close", f"Tk {num(r['close'])} ({num(r['r1'] if r['r1'] == r['r1'] else r['pct_change'], 1, '%', True)})"),
             ("Returns 1 / 3 / 7 / 30", " / ".join(num(r[f"r{n}"], 1, "%", True) if r[f"r{n}"] == r[f"r{n}"] else "–" for n in (1, 3, 7, 30))),
             ("Average volume 1 / 3 / 7 / 30", " / ".join(f"{r[f'vol{n}'] / 1e6:.2f}m" if r[f"vol{n}"] == r[f"vol{n}"] else "–" for n in (1, 3, 7, 30))),
             ("Volume against average", num(r["vol_ratio"], 1, "x")),
             ("30-session high / low", f"{num(r['high30'])} / {num(r['low30'])}" if r["high30"] == r["high30"] else "not available"),
             ("RSI / MACD", f"{num(r['rsi'], 0)} / {num(r['macd'])}"), ("P/E / NAV", f"{num(f.get('pe'), 1)} / {num(f.get('nav'))}" if f else "not available"),
             ("EPS / EPS growth", f"{num(f.get('eps'))} / {num(f.get('eps_growth'), 1, '%', True)}" if f else "not available"),
             ("Market value", f"Tk {num(f['market_cap_mn'] / 10, 0)} crore" if f.get("market_cap_mn") else "not available"), ("Free float", num(f.get("free_float"), 1, "%")),
             ("Sponsor/director", f"{num(o['sponsor'], 2, '%')}" + (f" + govt {num(o['govt'], 1, '%')}" if o["govt"] else "") if "sponsor" in o else "not available"),
             *((name, num(o.get(k), 2, "%")) for k, name in (("institution", "Institution"), ("foreign", "Foreign"), ("public", "Retail (public)"))),
             ("Sector / category", f"{mv.SECTOR_NAMES.get(r['sector'], r['sector'])} / {r['category']}"), ("Risk score", f"{r['risk']:.0f} of 100 ({r['risk_level'].lower()})")]
    news = r["events"].sort_values("DATE", ascending=False).head(3).to_dict("records")
    news_text = "; ".join(f"{e['CATEGORY']} ({mv.day_label(e['DATE'])}, {e['STAGE'].lower()})" for e in news) or "None in the stored news."
    value = ("Unknown: no company accounts are stored." if r["scores"]["fundamental"] is None else
             f"Fundamental score {r['scores']['fundamental']:.0f} of 100, figures as of {mv.day_label(f['as_of'], True)}." + (f" P/E {f['pe']:.1f} against {f['sector_pe']:.1f} for its sector." if f.get("pe") and f.get("sector_pe") else "") + ("" if f.get("verified") else " Not verified: " + ", ".join(f.get("issues", [])) + "."))
    ranges = []
    for n in rules.HORIZONS:
        if panel is not None and (span := prediction_engine.usual_range(panel, r["code"], result["date"], n)):
            ranges.append(f"{mv.signed(span[0], 0)} to {mv.signed(span[1], 0)} over {n} sessions")
    plan = (f"Stop Tk {p['stop']:.2f} ({p['stop_pct']:.1f}% below), first target Tk {p['target']:.2f}, reward {max(p['reward_risk'], 0):.1f} times the risk after costs. "
            f"For a portfolio of Tk {rules.EXAMPLE_PORTFOLIO_TK:,}, the size limit is {p['shares']:,} shares (Tk {p['position_tk']:,.0f})." if p else "Not enough history for a stop.")
    rows = [("Why it is here", _sentence(r["good"][:4]) or "Nothing stands out in its favour."), ("What argues against it", _sentence(r["bad"][:5]) or "No warning in the stored data."),
            ("What is behind the move", r["driver"]), ("Disclosures", news_text), ("Valuation", value),
            ("Shareholding", ownership_text(r)),
            ("Governance", f"Risk {r['governance_risk']:.0f} of 100. " + ("Based on stored disclosures only." if result["news_days"] else "No news is stored.")),
            ("Outlook, 5 and 20 sessions", prediction_text(r["code"], validation) + (f" In the stored history, the middle 80% of moves ran from {' and '.join(ranges)}." if ranges else "")),
            ("Trade plan", plan), ("What would break the case", r["invalidation"])]
    if r["unmet"]:
        rows.insert(2, ("Still needed for a BUY" if r["signal"] in ("WATCH", "HOLD") else f"Reason for {r['signal']}", _sentence(r["unmet"])))
    if r["signal"] == "AVOID":
        rows.append(("If you already hold it", "AVOID means no new money. It is not an instruction to sell."))
    body = "".join(f'<tr><td style="width:190px">{k}</td><td class="l">{esc(v)}</td></tr>' for k, v in rows)
    cuts = "; ".join(f"{k.lower()} −{v:.1f}" for k, v in r["cuts"].items() if v >= 0.05)
    return (f'<div class="card"><div class="ch">' + (f'<span class="r">{r["rank"]}</span>' if r.get("rank") else "") + f'{esc(r["code"])} {badge(r["signal"])}'
            f'<span class="n">{esc(r.get("company") or "")}</span><span class="n">risk-adjusted {r["risk_adjusted"]:.0f} = score {r["total"]:.1f}{" less " + cuts if cuts else ""}; data behind {r["coverage"]:.0%} of the score</span></div>'
            f'<div class="bars">{bars}</div><div class="facts">' + "".join(f"<div><span>{k}</span><br><b>{esc(v)}</b></div>" for k, v in facts)
            + f'</div><table>{body}</table></div>')


def names(result: dict, news: pd.DataFrame) -> None:
    known = company_data.names() | {c: n for c, n in news[["TRADING_CODE", "COMPANY_NAME"]].itertuples(index=False) if n and n != c} if len(news) else {}
    for code, r in result["rows"].items():
        r["company"] = known.get(code, "")


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #
def table(result: dict, rows: list[dict] | None = None) -> pd.DataFrame:
    """One flat row per share, for CSV and Excel. Blank means not available."""
    out = []
    for r in rows if rows is not None else result["top"]:
        f, p = r["fundamentals"] or {}, r["plan"]
        out.append({"Date": result["date"], "Rank": r.get("rank"), "Code": r["code"], "Company": r.get("company", ""), "Sector": r["sector"], "Category": r["category"],
                    "Signal": r["signal"], "Risk-adjusted score": r["risk_adjusted"], "Score": r["total"], "Data coverage %": r["coverage"] * 100, "Risk level": r["risk_level"], "Risk score": r["risk"],
                    **{f"{rules.LABELS[k]} (raw)": s for k, s in r["scores"].items()},
                    **{f"{rules.LABELS[k]} (weighted)": None if s is None else s * rules.WEIGHTS[k] / 100 for k, s in r["scores"].items()},
                    "Close": r["close"], **{f"Return {n} sessions %": r[f"r{n}"] for n in (1, 3, 7, 30)}, **{f"Average volume {n}": r[f"vol{n}"] for n in (1, 3, 7, 30)},
                    "Volume against average": r["vol_ratio"], "High 30": r["high30"], "Low 30": r["low30"], "RSI-14": r["rsi"], "MACD": r["macd"], "MACD signal": r["macd_signal"],
                    "P/E": f.get("pe"), "NAV": f.get("nav"), "EPS": f.get("eps"), "EPS growth %": f.get("eps_growth"), "Market value Tk mn": f.get("market_cap_mn"), "Free float %": f.get("free_float"),
                    **{f"{name} %": (r["ownership"] or {}).get(k) for k, name in HOLDERS}, **{f"{name} change, points": (r["ownership"] or {}).get(f"{k}_change") for k, name in HOLDERS if k != "govt"},
                    "Shareholding as of": (r["ownership"] or {}).get("as_of"), "Estimated monthly foreign net Tk mn": (r["ownership"] or {}).get("foreign_net_mn"),
                    "Accounts as of": f.get("as_of"), "Accounts source": f.get("source"), "Stop": p.get("stop"), "Target": p.get("target"), "Reward to risk": p.get("reward_risk"),
                    "For": "; ".join(r["good"]), "Against": "; ".join(r["bad"]), "Not met": "; ".join(r["unmet"]), "Breaks the case": r["invalidation"], "Engine version": rules.ENGINE_VERSION})
    df = pd.DataFrame(out)
    return df.round({c: 2 for c in df.select_dtypes("number").columns}) if len(df) else df


def to_csv(result: dict) -> bytes:
    return table(result).to_csv(index=False).encode("utf-8-sig")


def to_excel(result: dict, engine) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    ranked = sorted((r for r in result["rows"].values() if not r["blocks"]), key=lambda r: -r["risk_adjusted"])
    news = engine.events[(engine.events["DATE"] <= result["date"]) & ~engine.events["CATEGORY"].isin(da.ROUTINE)].sort_values("DATE", ascending=False)
    rule_rows = [("Weight: " + rules.LABELS[k], v) for k, v in rules.WEIGHTS.items()] + [(n, t) for n, t, *_ in rules.MARKET_RULES] + [("Disclaimer", rules.DISCLAIMER)]
    sheets = {"Top 10": table(result), "All eligible": table(result, ranked), "Disclosures": news.drop(columns=["COMPANY_NAME"]).head(300),
              "Track record": engine_mod.track_record(engine.history, engine.panel), "Rules": pd.DataFrame(rule_rows, columns=["Item", "Value"])}
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "D2" if name in ("Top 10", "All eligible") else "A2"
            for i, col in enumerate(df.columns, 1):
                cell = ws.cell(1, i)
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="10275F")
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                longest = max([len(str(col)) // 2 + 4, *(len(str(v)) for v in df[col].head(50))])
                ws.column_dimensions[get_column_letter(i)].width = min(60, longest + 2)
                for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                    if isinstance(row[0].value, str) and row[0].value[:1] in "=+-@":
                        row[0].data_type = "s"  # text from a disclosure is never run as a formula
    return buffer.getvalue()


def to_pdf(result: dict, validation: dict, panel) -> bytes:
    cards = "".join(card_html(r, result, validation, panel) for r in result["top"])
    page = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:">'
            f"<title>DSE investment report {result['date']}</title>{mv.CSS}{CSS}<style>@page{{size:A4;margin:10mm}}body{{margin:0;-webkit-print-color-adjust:exact;print-color-adjust:exact;zoom:.72}}.card{{zoom:.77}}.bars{{grid-template-columns:repeat(8,1fr)!important}}.facts{{grid-template-columns:repeat(7,1fr)!important}}"
            f".dse{{border:0;overflow:visible}}</style></head><body>{summary_html(result)}<div class=\"dse\"><div class=\"in\" style=\"padding-top:0\">{cards}</div></div></body></html>")
    return infographic._browse(page, "report.pdf", "--no-pdf-header-footer")


# --------------------------------------------------------------------------- #
# Streamlit pages
# --------------------------------------------------------------------------- #
def infographic_section(st, rows: list[dict], result: dict, panel, key: str) -> None:
    """Preview and downloads of the one-page share infographics."""
    st.subheader("Share infographic")
    date, browser = result["date"], infographic.find_browser() is not None
    r = rows[0]
    if len(rows) > 1:
        r = rows[st.selectbox("Share", range(len(rows)), format_func=lambda i: f"{rows[i]['rank']}. {rows[i]['code']} · {rows[i]['signal']}", key=f"{key}_share")]
    if not browser:
        st.info("The downloads need Edge, Chrome or Chromium on this computer. The preview works without it.")
    files = [(f"{r['code']} as PDF", "pdf", "application/pdf", r["code"], lambda: share_infographic.to_pdf([r], result, panel)),
             (f"{r['code']} as PNG", "png", "image/png", r["code"], lambda: share_infographic.to_pngs([r], result, panel)[0])]
    if len(rows) > 1:
        files += [(f"All {len(rows)} in one PDF", "pdf", "application/pdf", None, lambda: share_infographic.to_pdf(rows, result, panel)),
                  (f"All {len(rows)} as PNG (ZIP)", "zip", "application/zip", None, lambda: share_infographic.to_zip(rows, result, panel))]
    for column, (label, kind, mime, code, make) in zip(st.columns(4), files):
        column.download_button(label, data=make, file_name=share_infographic.file_name(date, kind, code), mime=mime, key=f"{key}_{kind}_{code or 'all'}",
                               on_click="ignore", width="stretch", disabled=not browser)
    st.html(share_infographic.CSS + mv.svg_to_images(share_infographic.page_html(r, result, panel)))


def page_top(st, result: dict, validation: dict, panel) -> None:
    st.html(mv.CSS + CSS + summary_html(result))
    if result["top"]:
        infographic_section(st, result["top"], result, panel, "top")
        st.subheader("Evidence for each share")
        for r in result["top"]:
            with st.expander(f"{r['rank']}. {r['code']} · {r['signal']} · risk-adjusted {r['risk_adjusted']:.0f}", expanded=r["rank"] == 1):
                st.html(CSS + f'<div class="dse" style="border:0">{card_html(r, result, validation, panel)}</div>')
    st.subheader("All shares that qualify")
    ranked = sorted((r for r in result["rows"].values() if not r["blocks"]), key=lambda r: -r["risk_adjusted"])
    if not ranked:
        st.info(f"No share qualifies yet. {result['sessions']} sessions of prices are stored and {rules.MIN_SESSIONS} are needed.")
        return
    c = st.columns(5)
    sectors = c[0].multiselect("Sector", sorted({r["sector"] for r in ranked}), format_func=lambda s: mv.SECTOR_NAMES.get(s, s))
    category = c[1].multiselect("Category", sorted({r["category"] for r in ranked}))
    risk = c[2].multiselect("Risk level", ["Low", "Medium", "High"])
    size = c[3].selectbox("Market value", ["Any", "Under Tk 500 crore", "Tk 500 to 5,000 crore", "Over Tk 5,000 crore"], help="Only shares with stored company figures have a market value.")
    horizon = c[4].selectbox("Horizon", ["5 sessions", "20 sessions"], help="Sorts by the past move of that length nearest to it, 7 or 30 sessions, inside equal scores.")
    lo, hi = {"Any": (-1, np.inf), "Under Tk 500 crore": (0, 5000), "Tk 500 to 5,000 crore": (5000, 50000), "Over Tk 5,000 crore": (50000, np.inf)}[size]
    cap = lambda r: (r["fundamentals"] or {}).get("market_cap_mn")  # noqa: E731
    shown = [r for r in ranked if (not sectors or r["sector"] in sectors) and (not category or r["category"] in category) and (not risk or r["risk_level"] in risk)
             and (size == "Any" or (cap(r) is not None and lo <= cap(r) < hi))]
    key = "r7" if horizon.startswith("5") else "r30"
    shown.sort(key=lambda r: (-round(r["risk_adjusted"]), -(r[key] if r[key] == r[key] else -999)))
    st.caption(f"{len(shown)} of {len(ranked)} shares")
    df = table(result, shown)
    if len(df):
        st.dataframe(df[["Code", "Sector", "Category", "Signal", "Risk-adjusted score", "Score", "Data coverage %", "Risk level", "Close", "Return 1 sessions %", "Return 7 sessions %",
                         "Return 30 sessions %", "Volume against average", "RSI-14", "Not met"]], width="stretch", hide_index=True,
                     column_config={"Risk-adjusted score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})


def technical_charts(st, panel, code: str, date: str, lookback: int) -> None:
    f = {k: panel.f[k][code].loc[:date].tail(lookback) for k in ("sma20", "bb_upper", "bb_lower", "rsi", "macd", "macd_signal")}
    d = pd.DataFrame({**f, "Close": panel.close[code].loc[:date].tail(lookback)}).reset_index(names="Date")
    d["Date"] = pd.to_datetime(d["Date"])
    x = alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b", grid=False, labelOverlap=True))
    long = d.rename(columns={"sma20": "20-session average"}).melt("Date", ["Close", "20-session average"], "Line", "Tk").dropna()
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(x=x, y=alt.Y("Tk:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("Line:N", scale=alt.Scale(domain=["Close", "20-session average"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Line:N", alt.Tooltip("Tk:Q", format=",.2f")])
    band = alt.Chart(d.dropna(subset=["bb_upper"])).mark_area(opacity=0.15, color=GREY).encode(x=x, y="bb_lower:Q", y2="bb_upper:Q")
    st.subheader("Price, 20-session average and Bollinger band")
    st.altair_chart((band + lines).properties(height=300), width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("RSI, 14 sessions")
        marks = alt.Chart(pd.DataFrame({"y": [30, 70]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="y:Q")
        rsi = alt.Chart(d.dropna(subset=["rsi"])).mark_line(color=BLUE, strokeWidth=2, point=True).encode(x=x, y=alt.Y("rsi:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("rsi:Q", title="RSI", format=".0f")])
        st.altair_chart((marks + rsi).properties(height=190), width="stretch")
    with b:
        st.subheader("MACD (12, 26, 9)")
        m = d.rename(columns={"macd": "MACD", "macd_signal": "Signal line"}).melt("Date", ["MACD", "Signal line"], "Line", "Value").dropna()
        if m.empty:
            st.caption("MACD needs 26 sessions of prices, and its signal line needs 34.")
        else:
            st.altair_chart(alt.Chart(m).mark_line(strokeWidth=2, point=True).encode(x=x, y=alt.Y("Value:Q", title=None),
                color=alt.Color("Line:N", scale=alt.Scale(domain=["MACD", "Signal line"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Line:N", alt.Tooltip("Value:Q", format=".3f")]).properties(height=190), width="stretch")


def ownership_section(st, r: dict, known: str) -> None:
    st.subheader("Shareholding")
    held = company_data.holdings(known).get(r["code"])
    if held is None:
        st.info("No shareholding figures are stored for this share.")
    else:
        view = held.rename(columns={"AS_OF": "Month end", "SPONSOR_PCT": "Sponsor/director %", "GOVT_PCT": "Government %", "INSTITUTION_PCT": "Institution %", "FOREIGN_PCT": "Foreign %", "PUBLIC_PCT": "Public (retail) %"})
        st.dataframe(view.drop(columns=["TRADING_CODE", "SEEN", "SOURCE_URL"]), hide_index=True, width="stretch")
        st.caption(ownership_text(r) + f" Source: {held.iloc[0]['SOURCE_URL']}")
    st.subheader("Foreign buying and selling by session")
    if r["foreign"].empty:
        st.info("Not published for each share and session. The monthly change in foreign holding above is the closest public figure. "
                "Official session figures can be added to data/foreign_trades.csv.")
    else:
        view = r["foreign"].sort_values("DATE", ascending=False).head(30)
        st.dataframe(view.rename(columns={"DATE": "Session", "BUY_MN": "Bought, Tk mn", "SELL_MN": "Sold, Tk mn", "NET_MN": "Net, Tk mn", "SOURCE_URL": "Source"}).drop(columns="TRADING_CODE"), hide_index=True, width="stretch")


def page_deep(st, result: dict, validation: dict, panel, code: str) -> None:
    r = result["rows"].get(code)
    if r is None:
        return
    if rules.signals_enabled():
        st.html(mv.CSS + CSS + f'<div class="dse" style="border:0">{card_html(r, result, validation, panel)}</div>')
        infographic_section(st, [r], result, panel, "one")
    f = r["fundamentals"]
    st.subheader("Company figures")
    if not f:
        st.info("No company accounts are stored for this share. It may not be listed on CSE, or its page has not been read yet. You can add figures to data/fundamentals.csv with a source link.")
    else:
        labels = {"eps": "EPS used, Tk (the lower of the next two)", "eps_audited": "EPS, last audited year, Tk", "eps_annualised": "EPS, this year's pace, Tk", "eps_growth": "EPS growth, %", "nav": "NAV, Tk", "pe": "P/E", "sector_pe": "Sector P/E, median", "pb": "Price to book", "roe": "Return on equity, %", "roa": "Return on assets, %",
                  "dividend_yield": "Dividend yield, %", "nocfps": "Operating cash flow per share, Tk", "debt_equity": "Debt to equity", "interest_cover": "Interest cover", "npl": "Bad loans, %",
                  "capital_ratio": "Capital ratio, %", "combined_ratio": "Combined ratio, %", "nav_discount": "Price against NAV, %", "earnings_yield_gap": "Earnings yield less Treasury bill, points",
                  "market_cap_mn": "Market value, Tk mn", "free_float": "Free float, % (not held by sponsors, directors or government)"}
        st.dataframe(pd.DataFrame([(v, round(f[k], 2)) for k, v in labels.items() if f.get(k) is not None], columns=["Measure", "Value"]), hide_index=True)
        notes = [t for t in (f"NAV is {f['nav_basis']}." if f.get("nav_basis") else "", f"EPS growth is {f['growth_basis']}." if f.get("growth_basis") else "",
                             f"Credit rating {f['credit_rating']}." if f.get("credit_rating") else "") if t]
        st.caption(" ".join(notes))
        st.caption(f"As of {f['as_of']}. " + ("Source: " + f["source"] if f["source"] else "No source given.") + ("" if f["verified"] else " Not verified: " + ", ".join(f["issues"]) + "."))
    ownership_section(st, r, result["known"])
    st.subheader("Disclosures and regulatory history")
    event_table(st, r["events"], panel, result["date"])


def event_table(st, events: pd.DataFrame, panel, date: str) -> None:
    if events.empty:
        st.caption("None in the stored news.")
        return
    e = da.add_reaction(events.sort_values("DATE", ascending=False).head(200), panel, date)
    e["DIRECTION"] = e["DIRECTION"].map({1: "▲ Positive", 0: "■ Neutral", -1: "▼ Negative"})
    st.dataframe(e[["DATE", "TIME", "TRADING_CODE", "CATEGORY", "DIRECTION", "MATERIALITY", "STAGE", "EXCESS_MOVE_PCT", "REACTED", "IMPLICATION", "TITLE", "SOURCE", "LINK"]], width="stretch", hide_index=True, column_config={
        "DATE": "Date", "TIME": "Time", "TRADING_CODE": "Code", "CATEGORY": "Category", "DIRECTION": "Direction", "STAGE": "Stage", "MATERIALITY": st.column_config.NumberColumn("Materiality, 1 to 5"),
        "EXCESS_MOVE_PCT": st.column_config.NumberColumn("Move against DSEX, %", format="%+.1f", help="From the close before the announcement to the selected date."), "REACTED": "Market has reacted",
        "IMPLICATION": st.column_config.TextColumn("What it can mean", width="large"), "TITLE": st.column_config.TextColumn("Announcement", width="medium"), "SOURCE": "Source",
        "LINK": st.column_config.LinkColumn("Document", display_text="Open")})


def page_monitor(st, engine, date: str) -> None:
    e = engine.events[(engine.events["DATE"] <= date) & ~engine.events["CATEGORY"].isin(da.ROUTINE)]
    e = e.sort_values("DATE", ascending=False).drop_duplicates(["TRADING_CODE", "CATEGORY"])
    st.caption("Repeated notices are shown once. Rules sort each notice, so open the document before relying on it. A mention, an allegation, an investigation and a final finding are kept apart.")
    alerts = e[(e["GOVERNANCE_POINTS"] >= 12)]
    st.subheader(f"Audit, governance and regulatory alerts ({len(alerts)})")
    event_table(st, alerts, engine.panel, date)
    for title, sign in (("Material positive disclosures", 1), ("Other material negative disclosures", -1)):
        part = e[(e["DIRECTION"] == sign) & (e["MATERIALITY"] >= 3) & (e["GOVERNANCE_POINTS"] < 12)]
        st.subheader(f"{title} ({len(part)})")
        event_table(st, part, engine.panel, date)


def page_predictive(st, validation: dict, backtest: dict) -> None:
    st.subheader("Does the ranking work? Results on past sessions")
    if not backtest:
        st.info("No backtest is stored yet. Run python backtesting_engine.py.")
    for n, b in backtest.get("horizons", {}).items():
        if not b.get("ranking_days"):
            st.caption(f"{n}-session holding period: {b['note']}")
            continue
        (st.success if b["enough_evidence"] else st.warning)(f"{n}-session holding period, {mv.day_label(b['from'])} to {mv.day_label(b['to'], True)}. {b['note']}")
        c = st.columns(5)
        c[0].metric("Top 10, after costs", f"{b['average_net_pct']:+.2f}%", help="Average return per holding period")
        c[1].metric("DSEX", f"{b['dsex_pct']:+.2f}%")
        c[2].metric("All eligible shares", f"{b['eligible_average_pct']:+.2f}%")
        c[3].metric("Picks that rose", f"{b['hit_ratio_pct']:.0f}%")
        c[4].metric("Worst fall", f"{b['max_drawdown_pct']:.1f}%")
        d = pd.DataFrame(b["days"]).rename(columns={"net": "Top 10, after costs", "dsex": "DSEX"}).melt("date", ["Top 10, after costs", "DSEX"], "Line", "Return")
        d["date"] = pd.to_datetime(d["date"])
        st.altair_chart(alt.Chart(d).mark_line(strokeWidth=2, point=True).encode(x=alt.X("date:T", title="Ranking date", axis=alt.Axis(format="%d %b", grid=False)), y=alt.Y("Return:Q", title=f"Return over {n} sessions, %"),
            color=alt.Color("Line:N", scale=alt.Scale(domain=["Top 10, after costs", "DSEX"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("date:T", format="%d %b %Y"), "Line:N", alt.Tooltip("Return:Q", format="+.2f")]).properties(height=240), width="stretch")
        st.dataframe(pd.DataFrame([("Beat DSEX, % of picks", b["beat_dsex_pct"]), ("BUY signals tested", b["buy_signals"]), ("BUY signals that rose, %", b["buy_precision_pct"]), ("Sharpe ratio (needs 12 periods)", b["sharpe"]),
                                   ("List replaced each day, %", b["turnover_pct"]), ("Largest sector, % of list", b["largest_sector_pct"])], columns=["Measure", "Value"]).round(1), hide_index=True)
        st.dataframe(pd.DataFrame([{"Market": k, **v} for k, v in b["by_market"].items()]).rename(columns={"ranking_days": "Ranking days", "net_pct": "Top 10 after costs, %", "dsex_pct": "DSEX, %"}).round(2), hide_index=True)
    for text in backtest.get("limits", []):
        st.caption("• " + text)

    st.subheader("Prediction models")
    if not validation:
        st.info("The models have not been tested on this computer. Run python prediction_engine.py (it needs scikit-learn).")
    for n, v in validation.get("horizons", {}).items():
        st.markdown(f"**{n} sessions ahead: {v['status']}.** {v['note']}")
        for target, t in v.get("targets", {}).items():
            st.markdown(f"Will the share {target}? Best model: {t['best']}")
            st.dataframe(pd.DataFrame([{"Model": m, "AUC": s["auc"], "Accuracy, %": s["accuracy"] * 100, "Brier score": s["brier"], "Skill against base rate": s["brier_skill"], "Calibration error, %": s["calibration_error"] * 100}
                                       for m, s in t["models"].items()]).round(3), hide_index=True)
            for check, ok in t["checks"].items():
                st.caption(("✓ " if ok else "✕ ") + check)
            cal = pd.DataFrame(t["models"][t["best"]]["calibration"])
            line = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=GREY, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
            dots = alt.Chart(cal).mark_circle(size=90, color=BLUE).encode(x=alt.X("predicted:Q", title="Predicted chance", scale=alt.Scale(domain=[0, 1])), y=alt.Y("actual:Q", title="What happened", scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("predicted:Q", format=".0%"), alt.Tooltip("actual:Q", format=".0%"), "count:Q"])
            st.altair_chart((line + dots).properties(height=230, width=330))
        if v.get("explanation"):
            e = pd.DataFrame(v["explanation"]).sort_values("shap_logistic", ascending=False)
            st.markdown("What the logistic model relies on (average SHAP value)")
            st.altair_chart(alt.Chart(e).mark_bar(color=BLUE, cornerRadiusEnd=4, height=12).encode(x=alt.X("shap_logistic:Q", title=None), y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature:N", alt.Tooltip("shap_logistic:Q", format=".3f"), alt.Tooltip("permutation_trees:Q", title="Permutation importance, trees", format=".3f")]).properties(height=300), width="stretch")
    st.caption("A probability is shown only after the models beat the base rate on sessions they never saw, over enough history, with small calibration error. Until then, use the ranking as a checklist, not a forecast.")


def page_report(st, result: dict, validation: dict, engine) -> None:
    date = result["date"]
    st.html(mv.CSS + CSS + summary_html(result))
    c = st.columns(3)
    browser, excel = infographic.find_browser() is not None, importlib.util.find_spec("openpyxl") is not None
    c[0].download_button("Download PDF", data=lambda: to_pdf(result, validation, engine.panel), file_name=f"dse_investment_report_{date}.pdf", mime="application/pdf", on_click="ignore", width="stretch",
                         disabled=not browser, help=None if browser else "Needs Edge, Chrome or Chromium on this computer.")
    c[1].download_button("Download Excel", data=lambda: to_excel(result, engine), file_name=f"dse_investment_report_{date}.xlsx", on_click="ignore", width="stretch",
                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", disabled=not excel, help=None if excel else "Install openpyxl to use this.")
    c[2].download_button("Download CSV", data=to_csv(result), file_name=f"dse_investment_report_{date}.csv", mime="text/csv", on_click="ignore", width="stretch")

    st.subheader("Changes in the list")
    h = engine.history[engine.history["DATE"] < date]
    if h.empty:
        st.caption("Changes appear once an earlier day's list is on record.")
    else:
        old = h[h["DATE"] == h["DATE"].max()]
        before = {r["TRADING_CODE"]: r for r in old[old["RANK"].notna()].to_dict("records")}
        now = {r["code"]: r for r in result["top"]}
        rows = [(c_, int(before[c_]["RANK"]) if c_ in before else None, now[c_]["rank"] if c_ in now else None, before[c_]["SIGNAL"] if c_ in before else "", result["rows"][c_]["signal"] if c_ in result["rows"] else "")
                for c_ in dict.fromkeys([*now, *before])]
        st.dataframe(pd.DataFrame(rows, columns=["Code", f"Rank on {mv.day_label(old['DATE'].iloc[0])}", "Rank now", "Signal then", "Signal now"]), hide_index=True)
    st.subheader("What happened after each recommendation")
    record = engine_mod.track_record(engine.history, engine.panel)
    if record.empty:
        st.caption("The record starts with the first daily run. A day's first list is kept and never rewritten.")
    else:
        st.dataframe(record.sort_values(["DATE", "RANK"], ascending=[False, True]), width="stretch", hide_index=True)
    with st.expander("Rules and market information used"):
        st.markdown("**Score:** " + ", ".join(f"{rules.LABELS[k]} {v}%" for k, v in rules.WEIGHTS.items()) + ".")
        for name, text, link, checked in rules.MARKET_RULES:
            st.markdown(f"**{name}.** {text} [Source]({link}), checked {checked}.")
        st.markdown(f"**Costs.** {rules.COST_PER_SIDE:.1%} on each side is an assumption for commission, tax and slippage. **Size.** Each position risks {rules.RISK_PER_TRADE:.0%} of the portfolio, "
                    f"and is at most {rules.MAX_POSITION:.0%} of it and {rules.MAX_ADV_SHARE:.0%} of the share's daily trade.")


def main() -> int:
    import agent
    logging.basicConfig(force=True, level=logging.INFO, format="%(asctime)s | %(levelname)-7s | report | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    log = logging.getLogger("report")
    if not rules.signals_enabled():
        log.info("Stock signals are off for this public copy, so no investment report was made.")
        return 0
    trades, news = agent.load_trades(), agent.load_news()
    engine = engine_mod.Engine(trades, news)
    result = engine.rank(str(trades["DATE"].max()))
    names(result, engine.news)
    mv.PAGE_DIR.mkdir(exist_ok=True)
    failed, validation = 0, prediction_engine.load_validation()
    for kind, make in (("csv", lambda: to_csv(result)), ("xlsx", lambda: to_excel(result, engine)), ("pdf", lambda: to_pdf(result, validation, engine.panel))):
        path = mv.PAGE_DIR / f"dse_investment_report_{result['date']}.{kind}"
        try:
            path.write_bytes(make())
            log.info("Saved %s", path)
        except Exception as exc:  # noqa: BLE001 - one format failing must not stop the others
            log.error("%s failed: %s", kind, exc)
            failed += 1
    if result["top"]:
        failed += share_infographic.save(result["top"], result, engine.panel)
    return 1 if failed else 0


def load_backtest() -> dict:
    path = backtesting_engine.SUMMARY_JSON
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


if __name__ == "__main__":
    sys.exit(main())
