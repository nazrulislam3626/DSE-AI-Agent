"""
fundamental_analyzer.py - Valuation and financial strength, from figures that name their source.

DSE's daily feeds carry no EPS, NAV or free float, so company figures come from three places:
  1. company_data.py, which collects them from the Chittagong Stock Exchange each day.
  2. data/fundamentals.csv, which you can fill from audited accounts or DSE company pages. Every row needs a
     SOURCE_URL; a row without one is shown as unverified and can never support a BUY.
     Your figures win over collected ones when they are as recent or newer.
  3. EPS, NAV and cash flow that companies report in DSE announcements, and the daily NAV of mutual funds,
     which are read automatically from the stored news.
Anything missing stays missing. Nothing is estimated.

    python fundamental_analyzer.py --template     # adds a blank row for every listed company
    python fundamental_analyzer.py --check        # lists missing, stale and inconsistent rows
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import company_data
import disclosure_analyzer as da
from investment_rules import MAX_PE, RISK_FREE_PCT

FUNDAMENTALS_CSV = Path(__file__).resolve().parent / "data" / "fundamentals.csv"
NUMBERS = ["EPS_TTM", "EPS_PREV", "NAV", "NOCFPS", "DPS", "REVENUE_GROWTH_PCT", "DEBT_EQUITY", "INTEREST_COVER", "ROA_PCT",
           "NPL_PCT", "CAPITAL_RATIO_PCT", "COMBINED_RATIO_PCT", "SHARES_MN", "PAID_UP_MN", "FREE_FLOAT_PCT", "SPONSOR_PCT",
           "INSTITUTION_PCT", "PUBLIC_PCT"]
COLUMNS = ["TRADING_CODE", "AS_OF", "PUBLISHED", *NUMBERS, "AUDIT_OPINION", "SOURCE_URL", "RETRIEVED_AT"]
FINANCIALS = {"Bank", "Financial In", "Insurance"}
STALE_DAYS = 460  # a year's accounts plus the time allowed to publish the next


def load(path: Path = FUNDAMENTALS_CSV) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=COLUMNS).fillna("")
    df["TRADING_CODE"] = df["TRADING_CODE"].str.strip().str.upper()
    for col in NUMBERS:
        df[col] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce")
    return df[df[NUMBERS].notna().any(axis=1)]


def problems(row: dict, date: str) -> list[str]:
    """Checks that catch typing errors and old figures before they reach a score."""
    out = []
    if not str(row.get("SOURCE_URL", "")).startswith("http"):
        out.append("no source link")
    if row.get("DOUBT"):
        out.append(row["DOUBT"])
    as_of = pd.to_datetime(row.get("AS_OF"), errors="coerce")
    if pd.isna(as_of):
        out.append("no reporting date")
    elif (pd.Timestamp(date) - as_of).days > STALE_DAYS:
        out.append("figures are out of date")
    for col in ("FREE_FLOAT_PCT", "SPONSOR_PCT", "INSTITUTION_PCT", "PUBLIC_PCT", "NPL_PCT"):
        if row.get(col) == row.get(col) and row.get(col) is not None and not 0 <= row[col] <= 100:
            out.append(f"{col} is outside 0 to 100")
    held = [row.get(c) for c in ("SPONSOR_PCT", "INSTITUTION_PCT", "PUBLIC_PCT")]
    if all(v is not None and v == v for v in held) and sum(held) > 101:
        out.append("shareholdings add to more than 100%")
    return out


def from_disclosures(events: pd.DataFrame, date: str) -> dict[str, dict]:
    """The newest annual EPS, NAV and cash flow each company reported, and fund NAVs."""
    out: dict[str, dict] = {}
    for e in events[events["DATE"] <= date].sort_values("DATE").to_dict("records"):
        text = e["TEXT"]
        if "Net Asset Value" in text and (m := re.search(r"Tk\.? ?([\d.,]+) per unit on the basis of current market price", text)):
            day = re.search(r"on (\d{1,2}-[A-Z][a-z]{2}-\d{4})", text)
            out[e["TRADING_CODE"]] = {"NAV": da.number(m.group(1).rstrip(".")), "AS_OF": str(pd.to_datetime(day.group(1)).date()) if day else e["DATE"],
                                      "SOURCE_URL": e["LINK"], "FUND": True}
            continue
        if "EPS" not in text:
            continue
        fig = da.parse_figures(text)
        if not fig.get("ANNUAL"):  # a quarter's EPS is not a year's: it informs the disclosure score only
            continue
        period = pd.to_datetime(fig["PERIOD"], errors="coerce")
        if pd.isna(period) or str(period.date()) < out.get(e["TRADING_CODE"], {}).get("AS_OF", ""):
            continue
        out[e["TRADING_CODE"]] = {"EPS_TTM": fig.get("EPS"), "EPS_PREV": fig.get("EPS_PREV"), "NAV": fig.get("NAV"),
                                  "NOCFPS": fig.get("NOCFPS"), "AS_OF": str(period.date()), "SOURCE_URL": e["LINK"]}
    return out


def _band(value: float | None, points: list[tuple[float, float]]) -> float | None:
    """Score by straight lines between (value, score) points."""
    if value is None or value != value:
        return None
    return float(np.interp(value, [p[0] for p in points], [p[1] for p in points]))


def ratios(row: dict, price: float, sector: str) -> dict:
    get = lambda k: None if row.get(k) is None or row.get(k) != row.get(k) else float(row[k])  # noqa: E731
    eps, prev, nav, cash, dps = (get(k) for k in ("EPS_TTM", "EPS_PREV", "NAV", "NOCFPS", "DPS"))
    shares, free = get("SHARES_MN"), get("FREE_FLOAT_PCT")
    before, now = (get("GROWTH_BEFORE"), get("GROWTH_NOW")) if get("GROWTH_BEFORE") is not None else (prev, eps)
    sponsor, govt = get("SPONSOR_PCT"), get("GOVT_PCT")
    if free is None and sponsor is not None:  # the part not held by sponsors, directors or the government
        free = max(0.0, 100 - sponsor - (govt or 0))
    r = {"eps": eps, "eps_prev": prev, "nav": nav, "nocfps": cash,
         "pe": price / eps if eps and eps > 0 else None, "pb": price / nav if nav and nav > 0 else None,
         "eps_growth": (now / before - 1) * 100 if now is not None and before and before > 0 and now <= 4 * before else None,  # more than fourfold: the base is too small to mean anything

         "growth_basis": row.get("GROWTH_BASIS"), "eps_audited": get("EPS_AUDITED"), "eps_annualised": get("EPS_ANNUALISED"),
         "nav_basis": row.get("NAV_BASIS"), "credit_rating": row.get("CREDIT_RATING"), "shares_mn": shares,
         "roe": eps / nav * 100 if eps is not None and nav and nav > 0 else None, "roa": get("ROA_PCT"),
         "dividend_yield": dps / price * 100 if dps is not None and price else None,
         "cash_conversion": cash / eps if cash is not None and eps and eps > 0 else None,
         "earnings_yield_gap": eps / price * 100 - RISK_FREE_PCT if eps is not None and price else None,
         "debt_equity": get("DEBT_EQUITY"), "interest_cover": get("INTEREST_COVER"), "revenue_growth": get("REVENUE_GROWTH_PCT"),
         "npl": get("NPL_PCT"), "capital_ratio": get("CAPITAL_RATIO_PCT"), "combined_ratio": get("COMBINED_RATIO_PCT"),
         "free_float": free, "sponsor": sponsor, "market_cap_mn": shares * price if shares else None,
         "free_float_cap_mn": shares * price * free / 100 if shares and free is not None else None}
    if sector == "MutFund":
        r["nav_discount"] = (price / nav - 1) * 100 if nav and nav > 0 else None
    return r


def score(r: dict, sector: str, peers: dict | None = None) -> tuple[float | None, dict[str, float]]:
    """0 to 100 with the parts that made it. Banks, NBFIs and insurers are not judged on debt or operating cash flow."""
    peers = peers or {}
    if sector == "MutFund":
        value = _band(r.get("nav_discount"), [(-40, 85), (-20, 75), (0, 50), (20, 25), (60, 0)])
        return value, {"Price against NAV": value} if value is not None else {}
    pe = 0.0 if r["eps"] is not None and r["eps"] <= 0 else _band(r["pe"], [(5, 90), (10, 80), (15, 65), (25, 40), (MAX_PE, 10), (60, 0)])
    if pe and r["pe"] and peers.get("pe"):
        pe = (pe + _band(r["pe"] / peers["pe"], [(0.5, 90), (1, 55), (2, 10)])) / 2
    parts = {
        "Valuation (P/E)": pe,
        "Price to book": _band(r["pb"], [(0.5, 80), (1, 70), (2, 50), (5, 15), (10, 0)]),
        "Return on equity": 0.0 if r["roe"] is not None and r["roe"] <= 0 else _band(r["roe"], [(0, 0), (8, 40), (15, 70), (25, 95)]),
        "EPS growth": _band(r["eps_growth"], [(-50, 0), (0, 45), (15, 70), (50, 95)]),
        "Dividend yield": _band(r["dividend_yield"], [(0, 20), (3, 55), (6, 80), (9, 90)]),
        "Revenue growth": _band(r["revenue_growth"], [(-20, 10), (0, 45), (15, 75), (30, 90)]),
    }
    if sector in FINANCIALS:
        parts["Bad loans"] = _band(r["npl"], [(2, 95), (5, 75), (10, 40), (20, 5)]) if sector != "Insurance" else None
        parts["Capital ratio"] = _band(r["capital_ratio"], [(8, 0), (12.5, 50), (16, 85)]) if sector != "Insurance" else None
        parts["Combined ratio"] = _band(r["combined_ratio"], [(80, 90), (100, 45), (120, 5)]) if sector == "Insurance" else None
    else:
        parts["Cash behind earnings"] = 0.0 if r["nocfps"] is not None and r["nocfps"] < 0 else _band(r["cash_conversion"], [(0, 5), (0.7, 55), (1.2, 90)])
        parts["Debt to equity"] = _band(r["debt_equity"], [(0, 95), (0.5, 75), (1, 55), (2, 15), (4, 0)])
        parts["Interest cover"] = _band(r["interest_cover"], [(1, 0), (2, 35), (5, 75), (10, 95)])
    parts = {k: v for k, v in parts.items() if v is not None}
    # Three measures are the least that says something about both price and quality.
    return (float(np.mean(list(parts.values()))) if len(parts) >= 3 else None), parts


def ownership(held: pd.DataFrame | None, shares_mn: float | None, price: float, sector: str, session_net_pct: float | None = None) -> dict | None:
    """Who owns the share and which way they moved in the last month. Monthly net foreign buying is an estimate:
    the change in the foreign holding, times the share count, at today's price."""
    if (held is None or held.empty) and session_net_pct is None:
        return None
    out: dict = {"session_net_pct": session_net_pct}
    parts = {}
    if held is not None and len(held):
        now = held.iloc[0]
        out.update(as_of=now["AS_OF"], source=now["SOURCE_URL"], **{k: float(now[f"{c}_PCT"]) for k, c in (
            ("sponsor", "SPONSOR"), ("govt", "GOVT"), ("institution", "INSTITUTION"), ("foreign", "FOREIGN"), ("public", "PUBLIC"))})
        if len(held) > 1 and (pd.Timestamp(now["AS_OF"]) - pd.Timestamp(held.iloc[1]["AS_OF"])).days <= 100:
            prev = held.iloc[1]
            out["previous"] = prev["AS_OF"]
            for k, c in (("sponsor", "SPONSOR"), ("institution", "INSTITUTION"), ("foreign", "FOREIGN"), ("public", "PUBLIC")):
                out[f"{k}_change"] = round(float(now[f"{c}_PCT"] - prev[f"{c}_PCT"]), 2)
            if shares_mn:
                out["foreign_net_mn"] = out["foreign_change"] / 100 * shares_mn * price
        if sector != "MutFund":
            # Under 30% jointly breaks BSEC's minimum. Very high holdings leave little to trade.
            parts["Sponsor, director and government stake"] = _band(out["sponsor"] + out["govt"], [(0, 5), (29.9, 30), (30, 50), (45, 70), (60, 75), (75, 55), (90, 35)])
        if "previous" in out:
            parts["Sponsor and director change"] = _band(out["sponsor_change"], [(-5, 0), (-0.5, 30), (0, 55), (0.5, 75), (2, 95)]) if sector != "MutFund" else None
            parts["Institution change"] = _band(out["institution_change"], [(-3, 10), (0, 50), (3, 90)])
            if out["foreign"] or out["foreign_change"]:
                parts["Foreign holding change"] = _band(out["foreign_change"], [(-1, 5), (0, 50), (1, 95)])
    parts["Foreign trades by session"] = _band(session_net_pct, [(-10, 5), (0, 50), (10, 95)])
    out["parts"] = {k: v for k, v in parts.items() if v is not None}
    out["score"] = float(np.mean(list(out["parts"].values()))) if len(out["parts"]) >= 2 else None
    return out


def value_trap(r: dict, governance_risk: float) -> str | None:
    cheap = (r["pe"] is not None and r["pe"] < 8) or (r["pb"] is not None and r["pb"] < 0.7)
    signs = [text for bad, text in (
        (r["eps"] is not None and r["eps"] <= 0, "it makes a loss"), (r["eps_growth"] is not None and r["eps_growth"] < -15, "EPS is falling"),
        (r["nocfps"] is not None and r["nocfps"] < 0, "operating cash flow is negative"), (governance_risk >= 40, "governance risk is high")) if bad]
    return "Possible value trap: it looks cheap, but " + " and ".join(signs) + "." if cheap and signs else None


def table(events: pd.DataFrame, prices: pd.Series, sectors: pd.Series, date: str, known: str | None = None) -> dict[str, dict]:
    """Ratios, score and data status by trading code, using only figures seen by `known` (normally `date`)."""
    known = known or date
    manual = load()
    published = manual["PUBLISHED"].where(manual["PUBLISHED"] != "", manual["AS_OF"])
    manual = manual[published.where(published != "", "0") <= known].sort_values("AS_OF").drop_duplicates("TRADING_CODE", keep="last")
    rows = company_data.accounts(known)
    for code, held in company_data.holdings(known).items():
        rows.setdefault(code, {"AS_OF": held.iloc[0]["AS_OF"], "SOURCE_URL": held.iloc[0]["SOURCE_URL"]})
        rows[code].update({c: held.iloc[0][c] for c in ("SPONSOR_PCT", "GOVT_PCT", "INSTITUTION_PCT", "FOREIGN_PCT", "PUBLIC_PCT")})
    for r in manual.to_dict("records"):
        mine = {k: v for k, v in r.items() if v == v and v != ""}
        old = rows.get(r["TRADING_CODE"], {})
        if str(r["AS_OF"]) >= str(old.get("AS_OF", "")) or not old:
            if "EPS_TTM" in mine:
                old = {k: v for k, v in old.items() if not k.startswith(("GROWTH", "EPS_"))}
            if "NAV" in mine:
                old = {k: v for k, v in old.items() if k not in ("NAV_BASIS", "DOUBT")}
            rows[r["TRADING_CODE"]] = {**old, **mine, "SOURCE_URL": r["SOURCE_URL"]}
        else:
            rows[r["TRADING_CODE"]] = {**mine, **{k: v for k, v in old.items() if v is not None}}
    for code, found in from_disclosures(events, date).items():
        old = rows.get(code)
        if old is None:
            rows[code] = found
        elif found["AS_OF"] > str(old.get("AS_OF", "")):  # a newer result replaces its own figures; share counts and the like stay
            keep = {k: v for k, v in old.items() if not (found.get("EPS_TTM") is not None and k.startswith(("GROWTH", "EPS_"))) and not (found.get("NAV") is not None and k in ("NAV_BASIS", "DOUBT"))}
            rows[code] = {**keep, **{k: v for k, v in found.items() if v is not None}}
    base = {c: ratios(r, float(prices[c]), sectors.get(c, "")) for c, r in rows.items() if c in prices.index and prices[c] == prices[c]}
    pes = pd.DataFrame({"sector": {c: sectors.get(c, "") for c in base}, "pe": {c: r["pe"] for c, r in base.items()}}, dtype=object)
    peer = {s: float(np.median(g)) for s, g in ((s, g["pe"].dropna().astype(float)) for s, g in pes.groupby("sector")) if len(g) >= 5} if len(pes) else {}
    out = {}
    for code, r in base.items():
        issues = problems(rows[code], date)
        value, parts = score(r, sectors.get(code, ""), {"pe": peer.get(sectors.get(code, ""))})
        out[code] = {**r, "score": value, "parts": parts, "issues": issues, "verified": not issues, "as_of": rows[code].get("AS_OF", ""),
                     "source": rows[code].get("SOURCE_URL", ""), "sector_pe": peer.get(sectors.get(code, ""))}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Maintain data/fundamentals.csv.")
    parser.add_argument("--template", action="store_true", help="Add a blank row for each listed company that has none.")
    parser.add_argument("--check", action="store_true", help="List rows with missing, old or inconsistent figures.")
    args = parser.parse_args()
    import agent
    trades = agent.load_trades()
    date = trades["DATE"].max()
    if args.template:
        old = pd.read_csv(FUNDAMENTALS_CSV, dtype=str, keep_default_na=False) if FUNDAMENTALS_CSV.exists() else pd.DataFrame(columns=COLUMNS)
        day = trades[(trades["DATE"] == date) & (trades["SECTOR"] != "MutFund") & (trades["CATEGORY"] != "Z")]
        codes = day.sort_values("VALUE_MN", ascending=False)["TRADING_CODE"]  # most traded first, so the useful rows come first
        new = pd.DataFrame({"TRADING_CODE": [c for c in codes if c not in set(old["TRADING_CODE"])]})
        pd.concat([old, new]).reindex(columns=COLUMNS).fillna("").to_csv(FUNDAMENTALS_CSV, index=False)
        print(f"{FUNDAMENTALS_CSV}: {len(old)} rows kept, {len(new)} blank rows added.")
    if args.check or not args.template:
        rows = load()
        bad = {r["TRADING_CODE"]: problems(r, date) for r in rows.to_dict("records")}
        print(f"{len(rows)} companies have figures.")
        for code, issues in bad.items():
            if issues:
                print(f"  {code}: {', '.join(issues)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
