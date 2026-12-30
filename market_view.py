"""
market_view.py - The daily commentary and sector-flow pages.

  build_facts()     every number used on the pages, computed from the stored CSVs
  figures_brief()   the brief in Markdown, written from those numbers without AI
  commentary_html() page 1: headline, KPI strip, sections A/B/C and bottom line
  sectors_html()    page 2: turnover by sector
  regulatory_html() page 3: BSEC and DSE updates, and public offers
  save_page()       all pages as one HTML file in dashboard_output/

The AI writes its brief in the same Markdown layout as figures_brief(). The pages read
that Markdown; any section the AI leaves out is taken from figures_brief().
"""

from __future__ import annotations

import base64
import html
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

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
    window = [date]
    for d in reversed(official[:official.index(date)]):
        if d not in dates or len(window) == 7:
            break
        window.insert(0, d)
    prev_date = window[-2] if len(window) > 1 else None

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
    recent_t = trades[trades["DATE"].isin(window)]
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
            "history": [(d, float(weighted.at[name, d]) / float(value.at[name, d]) if value.at[name, d] else 0.0)
                        for d in window],
        })
    f["sectors"] = sorted(sectors, key=lambda x: -x["value"])
    f["sessions"] = len(window)

    # Companies that DSE asked about unusual price or volume moves
    if not news.empty:
        n = news[(news["DATE"] == date) & news["NEWS"].str.contains("unusual price|unusual volume", case=False)]
        f["queried"] = sorted(set(n["TRADING_CODE"]) & set(day["TRADING_CODE"]))
    else:
        f["queried"] = []
    return f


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
.dse{--ink:#0e1a2b;--mut:#55647a;--blue:#1746c8;--soft:#eef3fb;--line:#d5deec;--up:#0b7a43;--down:#b3202c;
 font-family:Inter,'Segoe UI',system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1040px;margin:0 auto;
 border:1px solid var(--line);border-radius:6px;overflow:hidden;line-height:1.5}
.dse *{box-sizing:border-box}
.dse .band{height:14px;background:var(--blue);position:relative}
.dse .band span{position:absolute;left:0;top:0;background:var(--blue);color:#fff;font-size:15px;font-weight:600;
 padding:9px 44px 11px 32px;border-radius:0 0 26px 0}
.dse .in{padding:52px 32px 26px}
.dse .top{display:flex;justify-content:space-between;gap:24px;align-items:flex-end;flex-wrap:wrap}
.dse .top>div:first-child{flex:1 1 0;min-width:min(100%,430px)}
.dse .eye{font-size:13px;font-weight:700;color:var(--blue)}
.dse .hl{font-size:34px;font-weight:800;line-height:1.15;margin:2px 0 6px;letter-spacing:-.4px;text-wrap:balance}
.dse .hl b{color:var(--blue);font-weight:800}
.dse .sub{font-size:16px;font-weight:600}
.dse .meta{font-size:12.5px;color:var(--mut);text-align:right}
.dse .meta b{color:var(--ink)}
.dse .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));background:var(--soft);
 border-radius:10px;margin:18px 0 20px}
.dse .kpis>div{padding:13px 20px}
.dse .kpis.sep{background:none;gap:14px}.dse .kpis.sep>div{background:var(--soft);border-radius:10px}
.dse .k{font-size:12.5px;font-weight:600;color:var(--mut)}
.dse .v{font-size:25px;font-weight:800;white-space:nowrap;font-variant-numeric:tabular-nums}
.dse .v small{font-size:13px;font-weight:700;margin-left:6px}
.dse .n{font-size:12.5px;color:var(--mut)}
.dse .up{color:var(--up)}.dse .down{color:var(--down)}
.dse .sec{border-top:2.5px solid var(--c);border-radius:10px 10px 0 0;padding:14px 4px 18px}
.dse .st{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:700;margin-bottom:6px;line-height:1.25}
.dse .st i{font-style:normal;background:var(--c);color:#fff;font-size:15px;min-width:30px;height:30px;border-radius:7px;
 display:grid;place-items:center}
.dse .tx{font-size:15.5px;max-width:92ch}
.dse .two{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:18px;margin-top:14px}
.dse .panel{background:#f6f9fe;border-radius:8px;padding:12px 14px}
.dse .pt{display:flex;justify-content:space-between;font-size:13px;font-weight:700;color:var(--blue)}
.dse svg{display:block;width:100%;height:auto}
.dse svg text{font-family:inherit;font-size:11.5px;fill:#55647a}
.dse svg text.s{fill:#0e1a2b;font-weight:700}
.dse .most{background:var(--soft);border-radius:8px;padding:9px 14px;font-size:14.5px;margin-top:12px}
.dse .lh{font-size:13.5px;font-weight:700;color:var(--blue)}.dse .lh.c{color:var(--down)}
.dse ul{margin:4px 0 0;padding-left:18px;font-size:15px}.dse li{margin:3px 0}
.dse .bl{background:var(--soft);border-radius:8px;padding:12px 16px;font-size:15.5px;margin-top:4px}
.dse .bl b.t{color:var(--blue);margin-right:12px}
.dse .ft{font-size:12px;color:var(--mut);margin-top:16px}
.dse .scroll{overflow-x:auto}
.dse table{width:100%;border-collapse:collapse;font-size:14.5px;font-variant-numeric:tabular-nums}
.dse th{font-size:12.5px;color:var(--mut);text-align:right;padding:6px 10px;border-bottom:2px solid var(--ink);font-weight:700}
.dse td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
.dse th:first-child,.dse td:first-child{text-align:left;font-weight:700}
.dse td.b{width:210px;min-width:150px}
.dse .three{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px;margin:22px 0 14px}
.dse .up-i{display:grid;grid-template-columns:64px 1fr;gap:12px;padding:9px 0;border-bottom:1px solid var(--line);font-size:15px}
.dse .up-i:last-child{border-bottom:0}
.dse .up-i .d{font-size:13px;font-weight:700;color:var(--mut);padding-top:1px;white-space:nowrap}
.dse .up-i a{color:var(--ink);font-weight:600;text-decoration:underline;text-decoration-color:#9db7ec;text-underline-offset:3px}
.dse .up-i p{margin:2px 0 0}
.dse .new{background:var(--blue);color:#fff;font-size:11.5px;font-weight:700;border-radius:4px;padding:1px 6px;margin-left:6px}
.dse .sum{display:flex;justify-content:space-between;border-top:2px solid var(--ink);font-size:13.5px;font-weight:700;padding-top:5px}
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


def line_svg(points: list[tuple[str, float]]) -> str:
    w, h, l, r, t, b = 470, 210, 42, 14, 24, 24
    vals = [v for _, v in points]
    lo, hi = min(vals), max(vals)
    step = next(s for s in (20, 50, 100, 200, 500, 1000, 2000) if (hi - lo) / s <= 4 or s == 2000)
    y0, y1 = (lo - (hi - lo) * 0.17), (hi + (hi - lo) * 0.08)
    x = lambda i: l + i * (w - l - r) / max(len(points) - 1, 1)  # noqa: E731
    y = lambda v: h - b - (v - y0) / ((y1 - y0) or 1) * (h - t - b)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="DSEX line chart">']
    tick = (int(y0 // step) + 1) * step
    while tick < y1:
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#dbe3ef"/>'
                   f'<text x="{l - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:,}</text>')
        tick += step
    path = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(points))
    out.append(f'<polygon points="{l},{h - b} {path} {x(len(points) - 1):.1f},{h - b}" fill="#1746c8" opacity=".1"/>'
               f'<polyline points="{path}" fill="none" stroke="#1746c8" stroke-width="2" stroke-linejoin="round"/>')
    seen, last_x = set(), -99.0
    for i, (d, _) in enumerate(points):
        if d[:7] not in seen and int(d[5:7]) % 2 == 1 and d[:4] == points[-1][0][:4]:
            seen.add(d[:7])
            if x(i) - last_x > 40:
                last_x = x(i)
                out.append(f'<text x="{x(i):.1f}" y="{h - 7}" text-anchor="{_anchor(x(i), w)}">{datetime.strptime(d, "%Y-%m-%d"):%b}</text>')
    last = len(points) - 1
    marks = {last: f"{vals[-1]:,.0f}"}
    for i in (vals.index(hi), vals.index(lo)):
        if all(abs(x(i) - x(j)) > 70 for j in marks):
            marks[i] = f"{vals[i]:,.0f} ({day_label(points[i][0])})"
    for i, label in marks.items():
        dy = 18 if vals[i] == lo and i != last else -9
        out.append(f'<circle cx="{x(i):.1f}" cy="{y(vals[i]):.1f}" r="4.5" fill="#1746c8" stroke="#f6f9fe" stroke-width="2"/>'
                   f'<text class="s" x="{x(i):.1f}" y="{y(vals[i]) + dy:.1f}" text-anchor="{_anchor(x(i), w)}">{label}</text>')
    for i, (d, v) in enumerate(points):  # hover targets
        out.append(f'<rect x="{x(i) - 1:.1f}" y="{t}" width="3" height="{h - t - b}" fill="transparent"><title>{day_label(d, True)}: {v:,.2f}</title></rect>')
    return "".join(out) + "</svg>"


def bars_svg(points: list[tuple[str, float]]) -> str:
    w, h, l, r, t, b = 470, 210, 42, 10, 24, 24
    vals = [v for _, v in points]
    top = max(vals) * 1.08
    slot = (w - l - r) / len(points)
    bw = min(24.0, slot - 2)
    y = lambda v: h - b - v / top * (h - t - b)  # noqa: E731
    step = next(s for s in (50, 100, 200, 500, 1000, 2000, 5000) if top / s <= 4 or s == 5000)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Turnover bar chart">']
    for k in range(0, int(top // step) + 1):
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(k * step):.1f}" y2="{y(k * step):.1f}" stroke="#dbe3ef"/>'
                   f'<text x="{l - 6}" y="{y(k * step) + 4:.1f}" text-anchor="end">{k * step:,}</text>')
    for i, (d, v) in enumerate(points):
        x0, y0 = l + i * slot + (slot - bw) / 2, y(v)
        last = i == len(points) - 1
        rad = min(4.0, bw / 2)
        out.append(f'<path d="M{x0:.1f},{h - b} V{y0 + rad:.1f} Q{x0:.1f},{y0:.1f} {x0 + rad:.1f},{y0:.1f} H{x0 + bw - rad:.1f} '
                   f'Q{x0 + bw:.1f},{y0:.1f} {x0 + bw:.1f},{y0 + rad:.1f} V{h - b} Z" fill="{"#1746c8" if last else "#9db7ec"}">'
                   f'<title>{day_label(d, True)}: Tk {v:,.1f} crore</title></path>')
        xc = x0 + bw / 2
        if last or (v == max(vals) and len(points) - i > 6):
            out.append(f'<text class="s" x="{xc + (bw / 2 if last else 0):.1f}" y="{y0 - 6:.1f}" text-anchor="{"end" if last else _anchor(xc, w)}">{v:,.0f}</text>')
        if last or (i % 8 == 0 and len(points) - i > 5):
            out.append(f'<text x="{xc + (bw / 2 if last else 0):.1f}" y="{h - 7}" text-anchor="{"end" if last else _anchor(xc, w)}">{day_label(d)}</text>')
    avg = sum(vals) / len(vals)
    out.append(f'<line x1="{l}" x2="{w - r}" y1="{y(avg):.1f}" y2="{y(avg):.1f}" stroke="#55647a" stroke-width="1.5" stroke-dasharray="6 4"/>')
    return "".join(out) + "</svg>"


def diverging_svg(v: float, biggest: float) -> str:
    half = 100.0
    size = abs(v) / biggest * half if biggest else 0
    x0 = half if v >= 0 else half - size
    return (f'<svg viewBox="0 0 200 18" aria-hidden="true"><rect x="0" y="4" width="200" height="10" fill="#eef1f6"/>'
            f'<rect x="{x0:.1f}" y="2" width="{size:.1f}" height="14" rx="2" fill="{"#0b7a43" if v >= 0 else "#b3202c"}"/>'
            f'<line x1="100" x2="100" y1="0" y2="18" stroke="#0e1a2b" stroke-width="1.5"/></svg>')


def mini_svg(points: list[tuple[str, float]], limit: float) -> str:
    w, h, mid, room = 300, 150, 66, 44
    slot = w / len(points)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Average price move by session">']
    for i, (d, v) in enumerate(points):
        xc, size = (i + 0.5) * slot, abs(v) / limit * room if limit else 0
        y0 = mid - size if v >= 0 else mid
        out.append(f'<rect x="{xc - 11:.1f}" y="{y0:.1f}" width="22" height="{max(size, .5):.1f}" rx="2" fill="{"#0b7a43" if v >= 0 else "#b3202c"}">'
                   f'<title>{day_label(d, True)}: {signed(v, 2)}</title></rect>'
                   f'<text class="s" x="{xc:.1f}" y="{(y0 - 5) if v >= 0 else (y0 + size + 13):.1f}" text-anchor="middle">{signed(v, 1, "")}</text>'
                   f'<text x="{xc:.1f}" y="{h - 5}" text-anchor="middle">{day_label(d) if i == 0 else int(d[8:])}</text>')
    out.append(f'<line x1="0" x2="{w}" y1="{mid}" y2="{mid}" stroke="#0e1a2b"/>')
    return "".join(out) + "</svg>"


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


def _frame(body: str) -> str:
    return f'<div class="dse"><div class="band"><span>DSE AI Agent</span></div><div class="in">{body}</div></div>'


def commentary_html(f: dict[str, Any], markdown: str | None, notes: bool = True) -> str:
    p = complete_brief(markdown, f)
    words = p["headline"].split()
    cut = next((i for i, x in enumerate(words) if i > 0 and x.lower() in {"as", "on", "with", "after", "while", "in", "a", "despite"}),
               (len(words) + 1) // 2)
    headline = f"{html.escape(' '.join(words[:cut]))} <b>{html.escape(' '.join(words[cut:]))}</b>"
    d = datetime.strptime(f["date"], "%Y-%m-%d")

    tiles = []
    if f.get("dsex") is not None:
        chg = f.get("dsex_chg")
        tiles.append(f'<div><div class="k">DSEX</div><div class="v">{f["dsex"]:,.2f}{_delta(chg, f"{abs(chg):,.2f}") if chg is not None else ""}</div></div>')
    tc = f["turnover_chg"]
    tiles.append(f'<div><div class="k">Turnover</div><div class="v">Tk {crore(f["turnover_mn"])} cr{_delta(tc, f"{abs(tc):.1f}%") if tc is not None else ""}</div></div>')
    tiles.append(f'<div><div class="k">Breadth</div><div class="v"><span class="up">{f["adv"]}</span> / <span class="down">{f["dec"]}</span><small class="n">adv / dec</small></div></div>')
    if f.get("ytd_pct") is not None:
        tiles.append(f'<div><div class="k">DSEX this year</div><div class="v {"up" if f["ytd_pct"] >= 0 else "down"}">{signed(f["ytd_pct"])}</div></div>')

    charts = ""
    if len(f.get("ytd") or []) > 5:
        charts += (f'<div class="panel"><div class="pt"><span>DSEX, {d:%Y} to date</span></div>{line_svg(f["ytd"])}</div>')
    ts = [(a, v / 10) for a, v in f["turnover_series"]][-40:]
    if len(ts) > 2:
        avg = sum(v for _, v in ts) / len(ts)
        charts += (f'<div class="panel"><div class="pt"><span>Turnover, Tk crore</span><span class="n">dashed: {len(ts)}-session average, {avg:,.0f}</span></div>{bars_svg(ts)}</div>')

    most = " · ".join(f"{r['TRADING_CODE']} Tk {crore(r['VALUE_MN'])} cr" for r in f["active"])
    lists = lambda items: "".join(f"<li>{_rich(i)}</li>" for i in items[:5])  # noqa: E731
    extra = ""
    if notes:
        for title, text in p["notes"]:
            extra += f'<div class="sec" style="--c:#55647a"><div class="st">{_rich(title)}</div><div class="tx">{_paras(text)}</div></div>'
    note = f'<div class="ft">{html.escape(p["no_ai"])}</div>' if p.get("no_ai") else ""
    if (model := re.search(r"· model: ([^·]+) ·", markdown or "")) and not note:
        note = f'<div class="ft">Text written by an AI model, {html.escape(model.group(1))}, and not reviewed. The figures in the tiles and charts are calculated from DSE data.</div>'
    return _frame(
        f'<div class="top"><div><div class="eye">Daily market commentary · DSE</div><div class="hl">{headline}</div>'
        f'<div class="sub">{_rich(p["subhead"])}</div></div>'
        f'<div class="meta">Session: <b>{d:%A}, {day_label(f["date"], True)}</b>'
        + (f'<br>vs. previous close, {day_label(f["prev_date"])}' if f["prev_date"] else "") + "</div></div>"
        f'<div class="kpis">{"".join(tiles)}</div>'
        f'<div class="sec" style="--c:#1746c8"><div class="st"><i>A</i>{_rich(p["A"][0])}</div><div class="tx">{_paras(p["A"][1])}</div>'
        f'<div class="two">{charts}</div></div>'
        f'<div class="sec" style="--c:#0b7a43"><div class="st"><i>B</i>{_rich(p["B"][0])}</div><div class="tx">{_paras(p["B"][1])}</div>'
        f'<div class="most"><b>Most traded:</b> {html.escape(most)}</div></div>'
        f'<div class="sec" style="--c:#a4521a"><div class="st"><i>C</i>What to watch</div><div class="two">'
        f'<div><div class="lh">Watch</div><ul>{lists(p.get("watch", []))}</ul></div>'
        f'<div><div class="lh c">Be cautious</div><ul>{lists(p.get("caution", []))}</ul></div></div></div>'
        f'<div class="bl"><b class="t">Bottom line</b>{_rich(p["bottom"])}</div>{extra}{note}'
        '<div class="ft">Source: Dhaka Stock Exchange. Turnover, breadth and indices cover the whole exchange; sector and stock '
        "figures cover the main board. For information only, not a recommendation to buy or sell any security.</div>")


def sectors_html(f: dict[str, Any]) -> str:
    rows = [s for s in f["sectors"] if s["value"] > 0]
    shown, rest = rows[:10], rows[10:]
    d = datetime.strptime(f["date"], "%Y-%m-%d")
    has_prev = shown and shown[0]["chg_mn"] is not None
    biggest = max((abs(s["chg_mn"]) for s in shown if s["chg_mn"] is not None), default=0)
    body = ""
    for s in shown:
        body += (f'<tr><td>{html.escape(s["name"])}</td><td>{s["share"]:.1f}%</td><td>{s["value"]:,.1f}</td>'
                 f'<td><span class="up">{s["adv"]}</span> / <span class="down">{s["dec"]}</span></td>'
                 f'<td class="{"up" if s["move"] >= 0 else "down"}">{signed(s["move"], 2)}</td>')
        if has_prev:
            body += f'<td class="b">{diverging_svg(s["chg_mn"], biggest)}</td><td class="{"up" if s["chg_mn"] >= 0 else "down"}">{signed(s["chg_mn"], 1, "")}</td>'
        body += "</tr>"
    if rest:
        body += (f'<tr><td>{len(rest)} other sectors</td><td>{sum(s["share"] for s in rest):.1f}%</td><td>{sum(s["value"] for s in rest):,.1f}</td>'
                 f'<td>{sum(s["adv"] for s in rest)} / {sum(s["dec"] for s in rest)}</td><td></td>'
                 + (f'<td></td><td>{signed(sum(s["chg_mn"] for s in rest), 1, "")}</td>' if has_prev else "") + "</tr>")

    top = shown[0]
    tiles = (f'<div><div class="k">Main-board turnover</div><div class="v">Tk {f["main_board_mn"]:,.1f} mn</div><div class="n">'
             f'Plus {f["off_board_mn"]:,.1f} mn in block, SME and debt trades</div></div>'
             f'<div><div class="k">Largest sector</div><div class="v">{html.escape(top["name"])}</div><div class="n">{top["share"]:.1f}% of main-board trade</div></div>')
    take = f"{top['name']} led with {top['share']:.0f}% of trade."
    if has_prev:
        riser = max(shown, key=lambda s: s["chg_mn"])
        faller = min(shown, key=lambda s: s["chg_mn"])
        tiles += (f'<div><div class="k">Biggest rise in trade</div><div class="v {"up" if riser["chg_mn"] >= 0 else "down"}">{signed(riser["chg_mn"], 1, "")} mn</div>'
                  f'<div class="n">{html.escape(riser["name"])}</div></div>')
        take = f"Trade in {_lower(riser['name'])} {'rose most' if riser['chg_mn'] >= 0 else 'fell least'}, by Tk {abs(riser['chg_mn']):,.0f} mn"
        take += (f". {faller['name']} fell most, by Tk {abs(faller['chg_mn']):,.0f} mn." if faller["chg_mn"] < 0
                 else ", and every large sector traded more than the day before.")
    minis = ""
    if f["sessions"] > 1:
        limit = max(abs(v) for s in shown[:3] for _, v in s["history"]) or 1
        for s in shown[:3]:
            avg = sum(v for _, v in s["history"]) / len(s["history"])
            minis += (f'<div><div class="pt"><span>{html.escape(s["name"])}</span><span class="n">average move, %</span></div>{mini_svg(s["history"], limit)}'
                      f'<div class="sum"><span>Average of last {len(s["history"])} sessions</span><span class="{"up" if avg >= 0 else "down"}">{signed(avg, 2)}</span></div></div>')
    head = ("<tr><th>Sector</th><th>Share of trade</th><th>Trade value, Tk mn</th><th>Up / down</th><th>Average move*</th>"
            + ('<th style="text-align:center">Change in trade</th><th>Change, Tk mn</th>' if has_prev else "") + "</tr>")
    return _frame(
        '<div class="top"><div><div class="eye">Market statistics · DSE</div><div class="hl">Sector activity: <b>where trade went</b></div></div>'
        f'<div class="meta">Trading date: <b>{d:%A}, {day_label(f["date"], True)}</b>'
        + (f'<br>Change is against {day_label(f["prev_date"])}' if has_prev else "") + "</div></div>"
        f'<div class="kpis sep">{tiles}</div><div class="scroll"><table><thead>{head}</thead><tbody>{body}</tbody></table></div>'
        f'<div class="three">{minis}</div><div class="bl"><b class="t">Takeaway</b>{_rich(take)}</div>'
        '<div class="ft">*Price change weighted by each stock\'s trade value. Main board only. Every trade has a buyer and a seller, so this shows '
        "where trading was busiest, not net buying. For information only, not a recommendation to buy or sell any security.</div>")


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

    def section(letter: str, colour: str, title: str, rows: pd.DataFrame, empty: str, after: str = "") -> str:
        items = "".join(_update_item(r, new_from) for r in rows.head(12).to_dict("records"))
        return (f'<div class="sec" style="--c:{colour}"><div class="st"><i>{letter}</i>{title}</div>'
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
        '<div class="top"><div><div class="eye">Regulatory updates · BSEC and DSE</div><div class="hl">Rules, approvals <b>and public offers</b></div>'
        f'<div class="sub">{len(rules)} rules, orders and approvals and {int(press.sum())} press releases in the last {days} days</div></div>'
        f'<div class="meta">Up to <b>{day_label(date, True)}</b>' + (f"<br>Sources read {read}" if read else "") + f"</div></div>{warn}<br>"
        + section("A", "#1746c8", "IPOs, QIOs and rights issues", recent[press & offer_news], f"No press release mentioned one in the last {days} days.", table)
        + section("B", "#0b7a43", "New rules, orders and approvals", rules, f"None in the last {days} days.")
        + section("C", "#a4521a", "Draft rules", drafts, "No draft is open for comment.")
        + section("D", "#55647a", "Other press releases", recent[press & ~offer_news], f"None in the last {days} days.")
        + '<div class="ft">Source: Bangladesh Securities and Exchange Commission and Dhaka Stock Exchange. English summaries are not official; the linked document is. '
        "Most press releases are scanned in Bangla, and names in them are picked out by text recognition, which can miss or misread some.</div>")


def save_page(trades: pd.DataFrame, news: pd.DataFrame, date: str, markdown: str) -> Path:
    f = build_facts(trades, news, date)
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
