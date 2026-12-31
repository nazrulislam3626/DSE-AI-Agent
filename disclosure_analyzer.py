"""
disclosure_analyzer.py - Reads DSE announcements and BSEC/DSE releases with fixed, visible rules.

Each announcement gets a category, a direction, a materiality from 1 to 5, and a stage that keeps an
allegation, an open investigation and a final finding apart. Nothing is positive just because it is PSI:
an announcement no rule recognises stays neutral. Only official DSE and BSEC items are read, no media.
"""

from __future__ import annotations

import html
import re
from datetime import datetime

import numpy as np
import pandas as pd

import regulatory

# (pattern, category, direction, materiality, governance risk points, stage). First match wins, so the
# specific and the harmless wordings come before the general ones.
FACT, ALLEGED, INVESTIGATION, FINAL = "Fact", "Allegation", "Investigation", "Final finding"
RULES = [(re.compile(p, re.I | re.S), *rest) for p, *rest in (
    (r"daily nav|awareness message|greetings message|lodging investor|daily turnover|authorized representative",
     "Routine notice", 0, 0, 0, FACT),
    (r"^[^|]*(?:venue|mode of the|change of head office|update of information|name change)",
     "Meeting or company notice", 0, 1, 0, FACT),
    (r"suspension for record date|resumption after record date|spot news|price limit open|entitlement of coupon|coupon rate|declaration of record date",
     "Record date and trading notice", 0, 1, 0, FACT),
    (r"material uncertainty.{0,40}going concern|going concern.{0,60}(?:doubt|uncertain|threat)", "Going-concern warning", -1, 5, 70, FACT),
    (r"adverse opinion|disclaimer of opinion", "Adverse audit opinion", -1, 5, 60, FACT),
    (r"qualified opinion", "Qualified audit opinion", -1, 4, 40, FACT),
    (r"emphasis of matter", "Audit emphasis of matter", -1, 2, 12, FACT),
    (r"found the operation/?\s*production closed|(?:factory|production|operation)s? (?:has been |have been |is |are |was |were )?(?:closed|shut ?down|suspended)",
     "Operations closed", -1, 5, 70, FACT),
    (r"lifting of suspension|suspension (?:has been |is )?lifted|resumption of (?:production|business|operation)|resumed? (?:production|operation)",
     "Business resumed", 1, 3, 0, FACT),
    (r"bsec order.{0,80}suspension|trad(?:e|ing) suspension of|suspension of trading|suspend(?:ed)? (?:the )?trading|trading.{0,30}suspended (?:until|till|for an indefinite)",
     "Trading suspension", -1, 5, 60, FINAL),
    (r"(?:(?:imposed|levied) (?:an? )?(?:monetary |financial )?(?:fine|penalt)|\bfined\b|\bfine of|penalt(?:y|ies) (?:of|on|over|against|imposed)|sanction(?:ed|s) (?:on|against)|insider trading.{0,40}(?:found|proved)|manipulat.{0,40}(?:found|proved))",
     "Enforcement action", -1, 5, 60, FINAL),
    (r"show[- ]cause|investigation (?:committee|into|against)|enquiry committee|inquiry committee|under investigation",
     "Investigation", -1, 4, 35, INVESTIGATION),
    (r"default(?:ed)? (?:on|in|of).{0,40}(?:loan|bond|coupon|repay)|loan default|winding[- ]up|bankruptcy|auction of.{0,40}(?:mortgaged|property)",
     "Default or financial distress", -1, 5, 60, FACT),
    (r"\ballegation|\balleged", "Allegation", -1, 2, 10, ALLEGED),
    (r"in response to the dse query|query response|unusual (?:increase|price)", "Unexplained price move (DSE query)", -1, 3, 18, FACT),
    (r"placed in '?z'? category", "Moved to Z category", -1, 5, 70, FACT),
    (r"placed in '?b'? category from existing '?a'?", "Category cut to B", -1, 3, 12, FACT),
    (r"placed in '?[ab]'? category from existing '?[bz]'?|placed in '?a'? category", "Category raised", 1, 3, 0, FACT),
    (r"recommended no dividend|\bno dividend", "No dividend", -1, 4, 12, FACT),
    (r"dividend disbursement|disbursed the", "Dividend paid", 1, 1, 0, FACT),
    (r"consent for issuance of \d.{0,10}stock dividend|bonus share|stock dividend", "Bonus shares", 0, 3, 0, FACT),
    (r"dividend declaration|recommended.{0,40}cash dividend|interim (?:cash )?dividend", "Dividend declaration", 1, 3, 0, FACT),
    (r"rights? (?:issue|share|offer)", "Rights issue", -1, 3, 0, FACT),
    (r"post-?facto|ipo proceeds.{0,60}(?:revis|extension|deviat)", "Change in use of IPO money", -1, 3, 15, FACT),
    (r"ipo proceeds", "IPO money report", 0, 1, 0, FACT),
    (r"credit rating.{0,600}(?:negative outlook|outlook.{0,12}negative|downgrad)", "Credit rating weakened", -1, 3, 10, FACT),
    (r"credit rating.{0,600}upgrad", "Credit rating raised", 1, 3, 0, FACT),
    (r"credit rating", "Credit rating result", 0, 2, 0, FACT),
    (r"buy (?:declaration|intimation)|intention to (?:buy|purchase)", "Insider buying declared", 1, 3, 0, FACT),
    (r"sale (?:declaration|confirmation)|intention to sell|completed (?:his|her|its) sale", "Insider or sponsor selling", -1, 3, 8, FACT),
    (r"transfer|transmission of", "Share transfer", 0, 1, 0, FACT),
    (r"amalgamation|merger|acquisition of (?:the )?(?:shares|company|business)", "Merger or amalgamation", 0, 4, 0, FACT),
    (r"(?:commercial (?:operation|production)|new (?:project|plant|factory|unit)|expansion|bmre|spectrum|capex|signed an? (?:agreement|contract))",
     "Expansion or investment", 1, 3, 0, FACT),
    (r"litigation|writ petition|high court|lawsuit", "Litigation", -1, 3, 10, FACT),
    (r"postpone", "Meeting postponed", -1, 2, 8, FACT),
    (r"restructuring", "Debt restructuring", -1, 4, 20, FACT),
    (r"preference shares|subordinated|zero[- ]coupon|\bbonds?\b|sukuk", "Debt or preference issue", 0, 2, 0, FACT),
    (r"purchase of (?:a )?land|registration of (?:a |the )?land|sale of (?:a )?(?:land|asset)|dispos(?:e|al) of", "Asset purchase or sale", 0, 2, 0, FACT),
    (r"managing director|chairman|chief executive|company secretary|independent director", "Management change", 0, 1, 0, FACT),
    (r"board meeting schedule|lr 16\(1\)", "Results due (board meeting)", 0, 2, 0, FACT),
    (r"\beps\b|financial statements", "Financial results", 0, 4, 0, FACT),
)]
THESIS_BREAKERS = {"Going-concern warning", "Adverse audit opinion", "Operations closed", "Trading suspension", "Enforcement action",
                   "Default or financial distress", "Moved to Z category"}
# How long an item counts: audit and enforcement facts stay until they are cured, news fades.
LASTING = THESIS_BREAKERS | {"Qualified audit opinion", "Audit emphasis of matter", "Investigation"}
COLUMNS = ["DATE", "TIME", "TRADING_CODE", "COMPANY_NAME", "CATEGORY", "DIRECTION", "MATERIALITY", "GOVERNANCE_POINTS", "STAGE",
           "TITLE", "TEXT", "IMPLICATION", "SOURCE", "LINK"]
IMPLICATIONS = {
    "Going-concern warning": "The auditor doubts the company can keep operating.",
    "Adverse audit opinion": "The accounts cannot be relied on.",
    "Qualified audit opinion": "Part of the accounts is disputed, so reported profit and assets may be overstated.",
    "Operations closed": "No production means no operating income.",
    "Unexplained price move (DSE query)": "The company says no undisclosed news explains the move, so it may reverse.",
    "Category cut to B": "Lower dividend. Some investors and lenders treat B shares less favourably.",
    "Moved to Z category": "Longer settlement, no margin loans and weak compliance.",
    "Bonus shares": "More shares for the same profit: earnings per share fall unless profit grows.",
    "Rights issue": "New shares dilute existing holders who do not subscribe.",
    "Debt or preference issue": "Raises funds, and adds interest or fixed dividend cost ahead of shareholders.",
    "Debt restructuring": "Payments are being delayed or changed, a sign of cash strain.",
    "Insider buying declared": "A director or sponsor plans to buy. Confirmation of the purchase matters more than the intention.",
    "Insider or sponsor selling": "Adds supply and may signal lower confidence.",
    "Expansion or investment": "Can add future profit. Cost and funding come first.",
}
ROUTINE = {"Routine notice", "Record date and trading notice"}
# A later item that puts an earlier one right.
CURES = {"Category raised": {"Category cut to B", "Moved to Z category"}, "Business resumed": {"Operations closed"}}
MEMORY_DAYS = 400  # about one audit cycle

_NUM = r"\(?-?[\d,]+(?:\.\d+)?\)?"
_FIGURE = re.compile(rf"(?P<name>EPS|NOCFPS|NAV per share|NAV)\s+(?:was|of|is|stood at)?\s*(?:Tk|BDT)\.?\s*(?P<now>{_NUM})", re.I)


def number(text: str) -> float:
    """Tk figures; brackets mean negative."""
    value = float(re.sub(r"[(),-]", "", text).rstrip("."))
    return -value if text.startswith("(") or text.startswith("-") else value


def parse_figures(text: str) -> dict:
    """EPS, NAV and NOCFPS with the comparison period, from DSE's standard result wording."""
    # Annual form: "EPS of Tk. a, NAV per share of Tk. b and NOCFPS of Tk. c for the year ended X as against Tk. d, Tk. e and Tk. f"
    names = [(m["name"].upper().replace(" PER SHARE", ""), number(m["now"])) for m in _FIGURE.finditer(text)]
    out: dict = {}
    against = re.search(rf"as against ((?:Tk\.? ?{_NUM}(?:, | and |, and )?)+)", text)
    before = [number(x) for x in re.findall(rf"Tk\.? ?({_NUM})", against.group(1))] if against else []
    annual = re.search(r"for the year ended (?:on )?([A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]+,? \d{4})", text)
    if annual and len(before) == len(names):
        for (name, now), old in zip(names, before):
            out.setdefault(name, now)
            out.setdefault(f"{name}_PREV", old)
    else:  # Quarterly form: each figure carries its own "as against"
        for m in _FIGURE.finditer(text):
            name = m["name"].upper().replace(" PER SHARE", "")
            tail = text[m.end():m.end() + 140].split(";")[0]
            out.setdefault(name, number(m["now"]))
            if old := re.search(rf"as against (?:Tk\.? ?)?({_NUM})", tail):
                out.setdefault(f"{name}_PREV", number(old.group(1)))
    if out:
        out["PERIOD"] = annual.group(1) if annual else ""
        out["ANNUAL"] = bool(annual)
    return out


def merge_parts(news: pd.DataFrame) -> pd.DataFrame:
    """DSE splits long items into '(cont.)' parts under one title; join them, oldest part first."""
    if news.empty:
        return news
    n = news.assign(_k=pd.to_numeric(news["NEWS_ID"].str.extract(r"(\d+)$")[0], errors="coerce")).sort_values(["DATE", "TIME", "_k"])
    clean = n["NEWS"].str.replace(r"\((?:cont\.?\s*\d*|cont\. news of [^)]*|end)\)\s*:?", "", regex=True, case=False).str.strip()
    n = n.assign(NEWS=clean)
    n = n.drop_duplicates(["DATE", "TRADING_CODE", "TITLE", "NEWS"])
    keep = {c: "first" for c in n.columns if c not in ("DATE", "TRADING_CODE", "TITLE", "NEWS", "_k")}
    return n.groupby(["DATE", "TRADING_CODE", "TITLE"], as_index=False, sort=False).agg({**keep, "NEWS": " ".join})


def classify(title: str, text: str) -> tuple:
    title = title.partition(":")[2].strip() or title
    body = f"{title} | {text}"
    for pattern, *result in RULES:
        if pattern.search(body):
            return tuple(result)
    return "Other announcement", 0, 1, 0, FACT


def analyse(news: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in merge_parts(news).to_dict("records"):
        category, direction, materiality, points, stage = classify(r["TITLE"], r["NEWS"])
        figures = parse_figures(r["NEWS"]) if category in ("Dividend declaration", "No dividend", "Financial results", "Bonus shares") else {}
        implication = IMPLICATIONS.get(category, "")
        if "EPS" in figures and "EPS_PREV" in figures:
            up = figures["EPS"] > figures["EPS_PREV"]
            implication = f"EPS Tk {figures['EPS']:.2f} against Tk {figures['EPS_PREV']:.2f} a year earlier."
            if category == "Financial results":
                category, direction = ("EPS increase", 1) if up else ("EPS decrease", -1)
                if up and figures["EPS"] <= 0:
                    category, direction = "Smaller loss", 0
            elif category == "Dividend declaration" and not up:
                direction, implication = 0, implication + " The dividend comes with lower profit."
        link = re.search(r"https?://\S+", r["NEWS"])
        rows.append([r["DATE"], r["TIME"], r["TRADING_CODE"], r["COMPANY_NAME"], category, direction, materiality, points, stage, r["TITLE"],
                     r["NEWS"], implication, "DSE", link.group(0).rstrip(".,") if link else "https://www.dse.com.bd/news"])
    return pd.DataFrame(rows, columns=COLUMNS)


def _core(name: str) -> str:
    name = re.sub(r"\b(?:PLC|Ltd|Limited|Company|Co|The|Bangladesh|\(BD\))\b\.?", " ", name, flags=re.I)
    return re.sub(r"[\W_]+", " ", name).strip().lower()


def regulatory_mentions(news: pd.DataFrame, date: str, days: int = 365) -> pd.DataFrame:
    """BSEC and DSE releases that name a listed company. A mention alone is neutral: only enforcement wording counts against it."""
    updates, _, _ = regulatory.load()
    since = (pd.Timestamp(date) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    updates = updates[(updates["DATE"] <= date) & (updates["DATE"] >= since) & (updates["KIND"] != "Draft rule")]
    names = {_core(n): (c, n) for c, n in news[["TRADING_CODE", "COMPANY_NAME"]].drop_duplicates().itertuples(index=False) if n and n != c}
    names = {k: v for k, v in names.items() if len(k) >= 7 and " " in k}
    rows = []
    for u in updates.to_dict("records"):
        note = html.unescape(u.get("NOTE") or "")
        text = html.unescape(f"{u['TITLE']}. {u['DETAILS']} {note}").strip()
        flat = f" {_core(text)} "
        # One release often covers several companies, so only the statements that name a company count for it.
        parts = [(p, f" {_core(p)} ") for p in re.split(r";\s*|\.\s+(?=[A-Z])", text)]
        for key, (code, name) in names.items():
            if f" {key} " not in flat:
                continue
            category, direction, materiality, points, stage = classify("", ". ".join(p for p, c in parts if f" {key} " in c))
            if category not in LASTING:
                category, direction, materiality, points, stage = "Named in a regulator's release", 0, 2, 0, FACT
            rows.append([u["DATE"], "", code, name, category, direction, materiality, points, stage, u["TITLE"], text,
                         IMPLICATIONS.get(category, "Read the document: being named is not a finding.")
                         + (" Based on an English note about a Bangla release, so check the original." if f" {key} " in f" {_core(note)} " else ""), u["SOURCE"], u["URL"]])
    return pd.DataFrame(rows, columns=COLUMNS)


def add_reaction(events: pd.DataFrame, panel, date: str) -> pd.DataFrame:
    """Return against DSEX from the close before the announcement to `date`, and whether that is already a large move."""
    moves, reacted = [], []
    dates = [d for d in panel.dates if d <= date]
    for e in events.to_dict("records"):
        before = [d for d in dates if d < e["DATE"]]
        value = np.nan
        if before and e["TRADING_CODE"] in panel.close.columns:
            start = panel.close.at[before[-1], e["TRADING_CODE"]]
            value = ((panel.close.at[dates[-1], e["TRADING_CODE"]] / start) / (panel.dsex[dates[-1]] / panel.dsex[before[-1]]) - 1) * 100
        moves.append(value)
        reacted.append("Not measurable" if value != value else "Yes" if abs(value) >= 5 else "No")
    return events.assign(EXCESS_MOVE_PCT=moves, REACTED=reacted)


def score_company(events: pd.DataFrame, date: str) -> dict:
    """Disclosure score (50 = nothing material), governance risk (0 = none known) and the items behind them."""
    today, points, risk = datetime.strptime(date, "%Y-%m-%d"), 0.0, 0.0
    seen: set[str] = set()
    cured: set[str] = set()
    for e in sorted(events.to_dict("records"), key=lambda e: e["DATE"], reverse=True):
        age = (today - datetime.strptime(e["DATE"], "%Y-%m-%d")).days
        if not 0 <= age <= MEMORY_DAYS or e["CATEGORY"] in seen | cured:  # a notice is often repeated; count it once
            continue
        seen.add(e["CATEGORY"])
        cured |= CURES.get(e["CATEGORY"], set())
        points += e["DIRECTION"] * e["MATERIALITY"] * 6 * 0.5 ** (age / 30)
        risk += e["GOVERNANCE_POINTS"] * (1.0 if e["CATEGORY"] in LASTING else 0.5 ** (age / 45))
    return {"disclosure": float(np.clip(50 + points, 0, 100)), "governance_risk": float(np.clip(risk, 0, 100)),
            "breakers": sorted(seen & THESIS_BREAKERS)}
