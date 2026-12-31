"""
company_data.py - EPS, NAV, share count and shareholding, from the Chittagong Stock Exchange (CSE).

CSE publishes these for companies listed on both exchanges, about 9 in 10 DSE shares:
  * one page with the EPS of every company (read on each run)
  * one page per company: shareholding by month, NAV, dividend, paid-up shares (a few dozen on each run)

    python company_data.py                # daily: all EPS, and the 45 company pages that need it most
    python company_data.py --pages 400    # first time: every company, about 20 minutes

The reader gives its own plain name, waits between pages, and stops at once if the site refuses.
It never pretends to be a browser. Results go to data/company_figures.csv and data/shareholding.csv.
Each figure keeps the day it was first seen, so a look back never uses a figure before it was known.

Foreign buying and selling per session is not published for each share. Put official figures in
data/foreign_trades.csv (python company_data.py --foreign-template) and the engine uses them.
"""

from __future__ import annotations

import argparse
import logging
import re
import ssl
import sys
import time
from datetime import datetime
from pathlib import Path

import certifi
import pandas as pd
import pytz
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
FIGURES_CSV, HOLDINGS_CSV, FOREIGN_CSV = DATA_DIR / "company_figures.csv", DATA_DIR / "shareholding.csv", DATA_DIR / "foreign_trades.csv"
CHECKED_CSV = DATA_DIR / "company_pages_checked.csv"
NAMES_CSV = DATA_DIR / "company_names.csv"
SITE = "https://www.cse.com.bd"
EPS_URL, PAGE_URL = f"{SITE}/market/pe_ratio", f"{SITE}/company/companydetails/"
FIGURE_COLS = ["TRADING_CODE", "SEEN", "EPS_AUDITED", "EPS_ANNUALISED", "INTERIM_MONTHS", "FACE_VALUE", "SHARES_MN", "PAID_UP_MN", "RESERVE_MN", "NAV", "NAV_YEAR",
               "EPS_YEAR", "EPS_YEAR_BEFORE", "BONUS_PCT", "BONUS_PCT_BEFORE", "DPS", "DIVIDEND_FOR", "CREDIT_RATING", "SOURCE_URL"]
HOLDING_COLS = ["TRADING_CODE", "AS_OF", "SPONSOR_PCT", "GOVT_PCT", "INSTITUTION_PCT", "FOREIGN_PCT", "PUBLIC_PCT", "SEEN", "SOURCE_URL"]
FOREIGN_COLS = ["DATE", "TRADING_CODE", "BUY_MN", "SELL_MN", "SOURCE_URL"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DELAY_SECONDS, DAILY_PAGES = 2.5, 45
log = logging.getLogger("company")


class Refused(RuntimeError):
    """The site said no. Stop, and do not look for a way round."""


# --------------------------------------------------------------------------- #
# Reading the site
# --------------------------------------------------------------------------- #
def _context() -> ssl.SSLContext:
    """Full certificate checks. CSE's server leaves out one certificate of its chain: Windows finds it by itself,
    and elsewhere the copy in certs/ fills the gap (it is GlobalSign's public certificate, signed by their root)."""
    if sys.platform == "win32":
        try:
            import truststore
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            pass
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    for extra in (BASE / "certs").glob("*.pem"):
        context.load_verify_locations(extra)
    return context


class _Adapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, ssl_context=_context(), **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        return super().proxy_manager_for(*args, ssl_context=_context(), **kwargs)


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "market-data-reader/1.0"
    s.mount("https://", _Adapter())
    return s


def get(s: requests.Session, url: str) -> str:
    r = s.get(url, timeout=60)
    if r.status_code in (401, 403, 429) or re.search(r"automated access.{0,40}not permitted", r.text[:2000], re.I):
        raise Refused(f"{url} answered {r.status_code}. Collection stopped.")
    r.raise_for_status()
    return r.text


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def number(text: str) -> float | None:
    text = text.replace(",", "").strip()
    return float(text) if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else None


def parse_eps(html: str) -> pd.DataFrame:
    """The all-company EPS table. A row with no interim figure has no annualised EPS: 0.00 there means blank."""
    rows = []
    for block in BeautifulSoup(html, "html.parser").find_all(class_="pe_ratio_tabs_cont"):
        c = list(block.stripped_strings)
        if len(c) < 9 or not re.fullmatch(r"\d+\.?", c[0]) or c[2] not in MONTHS or c[3] not in MONTHS:
            continue
        q1, half, nine, annualised, audited = (number(x) for x in c[4:9])
        months = 9 if nine else 6 if half else 3 if q1 else 0
        rows.append({"TRADING_CODE": c[1].upper(), "EPS_AUDITED": audited or None, "EPS_ANNUALISED": annualised if months else None, "INTERIM_MONTHS": months})
    return pd.DataFrame(rows, columns=["TRADING_CODE", "EPS_AUDITED", "EPS_ANNUALISED", "INTERIM_MONTHS"]).drop_duplicates("TRADING_CODE")


def cash_dividend(text: str) -> float | None:
    """Cash part, % of face value. Forms: '130.00 (Cash-June 2026)', '30.00(10%-Cash & 20%-Stock-...)', '0.00 (No Dividend...)'."""
    parts = re.findall(r"([\d.]+)\s*%\s*-?\s*Cash", text, re.I)
    if parts:
        return sum(float(p) for p in parts)
    if re.search(r"no div|stock|bonus", text, re.I):
        return 0.0
    head = re.match(r"\s*([\d.]+)\s*%?\s*\(.*cash", text, re.I)
    return float(head.group(1)) if head else None


def parse_page(html: str) -> tuple[dict, list[dict]]:
    """Figures and shareholding rows from one company page. Contact details on the page are not read."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    t = [x for x in soup.get_text("\n", strip=True).split("\n") if x.strip()]
    start = next((i for i, x in enumerate(t) if x.strip() == "Current Market Information"), len(t))
    t = [x.strip() for x in t[start:]]

    def after(label: str) -> str:
        i = next((i for i, x in enumerate(t) if x.startswith(label)), None)
        return t[i + 1] if i is not None and i + 1 < len(t) else ""

    shares, face = number(after("Paid up Share")), number(after("Face Value"))
    dividend = after("Dividend(%)")
    cash = cash_dividend(dividend)
    period = re.search(r"([A-Z][a-z]+) (\d{4})\)", dividend)
    f = {"FACE_VALUE": face, "SHARES_MN": shares / 1e6 if shares else None, "PAID_UP_MN": number(after("Paid-up Capital")), "RESERVE_MN": number(after("Reserve / Surplus")),
         "DPS": cash * face / 100 if cash is not None and face else None, "DIVIDEND_FOR": " ".join(period.groups()) if period else ""}
    if "Credit Rating Company" in t:
        i = t.index("Credit Rating Company")
        if i + 2 < len(t) and re.match(r"[A-Z][a-z]{2} \d", t[i + 1]):
            f["CREDIT_RATING"] = t[i + 2]

    years = []
    if "Performance Year" in t:
        rows = t[t.index("Performance Year"):]
        for i, x in enumerate(rows):
            if re.fullmatch(r"(?:19|20)\d\d", x) and len(rows) > i + 8 and all(number(v) is not None for v in rows[i + 1:i + 9]):
                eps, extra, restated, _, nav, nav_restated = (number(v) for v in rows[i + 1:i + 7])
                paid = rows[i + 9] if len(rows) > i + 9 else ""
                years.append({"year": int(x), "eps": restated or eps or extra, "nav": nav_restated or nav,
                              "bonus": sum(float(b) for b in re.findall(r"([\d.]+)%\s*B", paid))})
    years.sort(key=lambda y: -y["year"])
    if years:
        f.update(NAV=years[0]["nav"] or None, NAV_YEAR=years[0]["year"], EPS_YEAR=years[0]["eps"], BONUS_PCT=years[0]["bonus"])
        if len(years) > 1 and years[1]["year"] == years[0]["year"] - 1:
            f.update(EPS_YEAR_BEFORE=years[1]["eps"], BONUS_PCT_BEFORE=years[1]["bonus"])

    holdings = []
    for i, x in enumerate(t):
        if x != "As on" or i + 1 >= len(t):
            continue
        day = pd.to_datetime(t[i + 1], format="%d-%b, %Y", errors="coerce")
        cells = [number(v) for v in t[i + 2:i + 8] if v != "(year ended)"][:5]
        if pd.isna(day) or len(cells) < 5 or None in cells:
            continue
        if not 98 <= sum(cells) <= 102:
            continue  # a row that does not add up is left out, not repaired
        holdings.append({"AS_OF": str(day.date()), **dict(zip(HOLDING_COLS[2:7], cells))})
    return f, holdings


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def read(path: Path, cols: list[str], text: tuple[str, ...] = ("TRADING_CODE", "SEEN", "AS_OF", "DATE", "DIVIDEND_FOR", "CREDIT_RATING", "SOURCE_URL")) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=cols).fillna("")
    for c in cols:
        if c not in text:
            df[c] = pd.to_numeric(df[c].str.replace(",", ""), errors="coerce")
    return df


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def parse_names(html: str) -> dict[str, str]:
    """Trading code to company name, from the search list on every CSE page."""
    found = {}
    for option in BeautifulSoup(html, "html.parser").find_all("option"):
        code, mark, name = option.get_text(" ", strip=True).partition(" | ")
        if mark and re.fullmatch(r"[A-Z0-9&()-]+", code) and name.strip():
            found[code] = tidy_name(name.strip(), code)
    return found


INITIALS = {"AB", "ACI", "ADN", "AFC", "AMCL", "CVO", "IBBL", "BD", "DBH", "EBL", "EXIM", "GQ", "ICB", "IDLC", "IFIC", "IPDC", "IT", "UCB", "II", "III", "IV"}


def tidy_name(name: str, code: str) -> str:
    """JAMUNA BANK PLC. becomes Jamuna Bank PLC. Initials keep their capitals."""
    if name != name.upper():
        return name
    words = []
    for word in name.split():
        bare = word.strip(".,()&'")
        keep = bare in INITIALS or bare == code and len(bare) <= 5 or bare.isalpha() and not re.search("[AEIOUY]", bare) and bare != "LTD"
        words.append(word if keep else re.sub(r"\d*[A-Z]+(?:'S)?", lambda m: m.group().capitalize(), word))
    return re.sub(r"\b(And|Of|The|For)\b", lambda m: m.group().lower() if m.start() else m.group(), " ".join(words))


def store_names(new: dict[str, str]) -> None:
    if len(new) >= 100:  # fewer means the page changed, so the stored list stays
        _write(pd.DataFrame(sorted({**names(), **new}.items()), columns=["TRADING_CODE", "COMPANY_NAME"]), NAMES_CSV)


def names() -> dict[str, str]:
    if not NAMES_CSV.exists():
        return {}
    return dict(pd.read_csv(NAMES_CSV, dtype=str, keep_default_na=False)[["TRADING_CODE", "COMPANY_NAME"]].itertuples(index=False))


def store_figures(new: dict[str, dict], seen: str) -> int:
    """Add a row only when something changed. Older rows stay, so a look back finds what was known then."""
    old = read(FIGURES_CSV, FIGURE_COLS)
    last = {r["TRADING_CODE"]: r for r in old.sort_values("SEEN", kind="stable").to_dict("records")}
    clean = lambda v: None if v is None or v == "" or v != v else round(v, 4) if isinstance(v, float) else v  # noqa: E731
    rows = []
    for code, found in new.items():
        before = {k: clean(v) for k, v in last.get(code, {}).items()}
        row = {**before, **{k: clean(v) for k, v in found.items()}, "TRADING_CODE": code}
        if any(row.get(k) != before.get(k) for k in FIGURE_COLS if k not in ("SEEN", "SOURCE_URL")):
            rows.append({**row, "SEEN": seen})
    if rows:
        both = pd.DataFrame([*old.to_dict("records"), *rows], columns=FIGURE_COLS)
        _write(both.drop_duplicates(["TRADING_CODE", "SEEN"], keep="last").sort_values(["TRADING_CODE", "SEEN"]), FIGURES_CSV)
    return len(rows)


def store_holdings(rows: list[dict]) -> int:
    old = read(HOLDINGS_CSV, HOLDING_COLS)
    both = pd.DataFrame([*old.to_dict("records"), *rows], columns=HOLDING_COLS).drop_duplicates(["TRADING_CODE", "AS_OF"], keep="first")
    if len(both) > len(old):
        _write(both.sort_values(["TRADING_CODE", "AS_OF"]), HOLDINGS_CSV)
    return len(both) - len(old)


def order(codes: list[str], checked: dict[str, str], news: set[str]) -> list[str]:
    """Pages never read first (codes come most traded first), then companies with news, then the ones read longest ago."""
    return sorted(codes, key=lambda c: (0, "") if c not in checked else (1, "") if c in news else (2, checked[c]))


def collect(pages: int = DAILY_PAGES, delay: float = DELAY_SECONDS) -> int:
    import agent
    trades, news = agent.load_trades(), agent.load_news()
    last_day = trades["DATE"].max()
    day = trades[(trades["DATE"] == last_day)].sort_values("VALUE_MN", ascending=False)
    listed = list(day["TRADING_CODE"])
    today = datetime.now(pytz.timezone("Asia/Dhaka")).strftime("%Y-%m-%d")
    s = session()
    page = get(s, EPS_URL)
    eps = parse_eps(page)
    if len(eps) < 100:
        raise RuntimeError(f"Only {len(eps)} rows in the EPS table: the page may have changed, so nothing was stored.")
    store_names(parse_names(page))
    known = set(eps["TRADING_CODE"])
    found = {r["TRADING_CODE"]: {**{k: (None if v != v else v) for k, v in r.items()}, "SOURCE_URL": PAGE_URL + r["TRADING_CODE"]} for r in eps.to_dict("records") if r["TRADING_CODE"] in set(listed)}
    log.info("EPS table: %d companies, %d of them on DSE.", len(eps), len(found))
    changed = store_figures(found, today)

    done = pd.read_csv(CHECKED_CSV, dtype=str) if CHECKED_CSV.exists() else pd.DataFrame(columns=["TRADING_CODE", "CHECKED"])
    checked = dict(zip(done["TRADING_CODE"], done["CHECKED"]))
    fresh = set(news.loc[news["DATE"] >= str((pd.Timestamp(last_day) - pd.Timedelta(days=3)).date()), "TRADING_CODE"])
    queue = [c for c in order([c for c in listed if c in known], checked, fresh) if checked.get(c) != today][:pages]
    figures, holdings, failed = {}, [], 0

    def save() -> None:
        nonlocal changed, figures, holdings
        changed += store_figures(figures, today)
        store_holdings(holdings)
        _write(pd.DataFrame(sorted(checked.items()), columns=["TRADING_CODE", "CHECKED"]), CHECKED_CSV)
        figures, holdings = {}, []

    try:
        for i, code in enumerate(queue, 1):
            time.sleep(delay)
            try:
                f, held = parse_page(get(s, PAGE_URL + code))
            except Refused:
                raise
            except requests.RequestException as err:
                failed += 1
                log.warning("%s: %s", code, err)
                if failed >= 5:
                    raise RuntimeError("Five pages failed, so collection stopped.") from err
                continue
            if f.get("SHARES_MN"):
                figures[code] = {**f, "SOURCE_URL": PAGE_URL + code}
                holdings += [{"TRADING_CODE": code, "SEEN": today, "SOURCE_URL": PAGE_URL + code, **h} for h in held]
            checked[code] = today
            if i % 25 == 0:
                save()
                log.info("%d of %d pages read.", i, len(queue))
    finally:
        save()
    log.info("%d pages read, %d companies with new figures, %d of %d listed shares not on CSE.", len(queue) - failed, changed, len([c for c in listed if c not in known]), len(listed))
    return 0


# --------------------------------------------------------------------------- #
# For the engine: only what was known on a date
# --------------------------------------------------------------------------- #
def accounts(date: str) -> dict[str, dict]:
    """Figures in the form fundamental_analyzer uses, with the choices made here:
    EPS is the lower of the last audited year and the current year's pace, so one good quarter cannot make a share look cheap.
    NAV is reduced for a bonus issue declared with the same accounts, because the share count has already grown."""
    df = read(FIGURES_CSV, FIGURE_COLS)
    df = df[df["SEEN"] <= date].sort_values("SEEN").drop_duplicates("TRADING_CODE", keep="last")
    out = {}
    for r in df.to_dict("records"):
        v = {k: (None if x != x or x == "" else x) for k, x in r.items()}
        audited, pace, months = v["EPS_AUDITED"], v["EPS_ANNUALISED"], v["INTERIM_MONTHS"] or 0
        both = [x for x in (audited, pace) if x is not None]
        if not both and v["NAV"] is None and v["SHARES_MN"] is None:
            continue
        cut, cut_before = 1 + (v["BONUS_PCT"] or 0) / 100, 1 + (v["BONUS_PCT_BEFORE"] or 0) / 100
        year = int(v["NAV_YEAR"]) if v["NAV_YEAR"] else None
        paid = re.search(r"\d{4}", v["DIVIDEND_FOR"] or "")
        # Growth: this year's pace once half the year is in, else one audited year against the one before.
        if months >= 6 and audited and audited > 0 and pace is not None:
            now, before, basis = pace, audited, f"{int(months)}-month pace against the last audited year"
        elif audited is not None and v["EPS_YEAR"] and year and paid and int(paid.group()) == year + 1:
            now, before, basis = audited, v["EPS_YEAR"] / cut, "last audited year against the year before"
        elif v["EPS_YEAR"] is not None and v["EPS_YEAR_BEFORE"] is not None:
            now, before, basis = v["EPS_YEAR"], v["EPS_YEAR_BEFORE"] / cut_before, "last audited year against the year before"
        else:
            now = before = basis = None
        end = pd.to_datetime(f"1 {v['DIVIDEND_FOR']}", errors="coerce") if v["DIVIDEND_FOR"] else pd.NaT
        as_of = str((end + pd.offsets.MonthEnd(0)).date()) if not pd.isna(end) else f"{year}-12-31" if year else v["SEEN"]
        # When newer accounts are out but the page still shows an older NAV, capital plus reserves is the better figure.
        book = (v["PAID_UP_MN"] + v["RESERVE_MN"]) / v["SHARES_MN"] if v["PAID_UP_MN"] and v["RESERVE_MN"] is not None and v["SHARES_MN"] else None
        doubt = None
        latest = int(paid.group()) if paid else int(date[:4]) - 1
        if v["NAV"] is not None and year and year >= latest:
            nav, nav_basis = v["NAV"] / cut, f"reported for {year}" + (", reduced for the bonus issue" if cut > 1 else "")
        else:
            nav, nav_basis = book, "paid-up capital plus reserves, per share" if book is not None else None
            # In a year's accounts the two agree closely. A large gap a year later means one of them is wrong or old.
            if book is not None and v["NAV"] is not None and year == latest - 1 and not 0.7 <= book / (v["NAV"] / cut or 1) <= 1.4:
                nav, nav_basis, doubt = min(book, v["NAV"] / cut), f"the lower of {year}'s NAV and paid-up capital plus reserves, which disagree", "NAV figures disagree on the source page"
        out[v["TRADING_CODE"]] = {
            "EPS_TTM": min(both) if both else None, "EPS_PREV": None, "GROWTH_NOW": now, "GROWTH_BEFORE": before, "GROWTH_BASIS": basis,
            "EPS_AUDITED": audited, "EPS_ANNUALISED": pace, "NAV": nav, "NAV_BASIS": nav_basis, "DOUBT": doubt, "DPS": v["DPS"],
            "SHARES_MN": v["SHARES_MN"], "PAID_UP_MN": v["PAID_UP_MN"], "CREDIT_RATING": v["CREDIT_RATING"], "AS_OF": min(as_of, date),
            "PUBLISHED": v["SEEN"], "SOURCE_URL": v["SOURCE_URL"], "ORIGIN": "CSE"}
    return out


def holdings(date: str) -> dict[str, pd.DataFrame]:
    """Shareholding by month for each company, newest first."""
    df = read(HOLDINGS_CSV, HOLDING_COLS)
    df = df[df["SEEN"] <= date].sort_values("AS_OF", ascending=False)
    return {c: g.reset_index(drop=True) for c, g in df.groupby("TRADING_CODE")}


def foreign_trades(date: str) -> pd.DataFrame:
    """Official buy and sell by foreign investors, Tk mn. TRADING_CODE MARKET is the whole market. Rows without a source are ignored."""
    df = read(FOREIGN_CSV, FOREIGN_COLS)
    df["TRADING_CODE"] = df["TRADING_CODE"].str.strip().str.upper()
    ok = df["SOURCE_URL"].str.startswith("http") & (df["DATE"] <= date) & (df["BUY_MN"] >= 0) & (df["SELL_MN"] >= 0)
    return df[ok].drop_duplicates(["DATE", "TRADING_CODE"], keep="last").assign(NET_MN=lambda d: d["BUY_MN"] - d["SELL_MN"]).sort_values("DATE")


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect company figures and shareholding from CSE.")
    parser.add_argument("--pages", type=int, default=DAILY_PAGES, help="Company pages to read in this run.")
    parser.add_argument("--delay", type=float, default=DELAY_SECONDS, help="Seconds between pages (at least 1).")
    parser.add_argument("--foreign-template", action="store_true", help="Create an empty data/foreign_trades.csv.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    if args.foreign_template:
        if not FOREIGN_CSV.exists():
            _write(pd.DataFrame(columns=FOREIGN_COLS), FOREIGN_CSV)
        print(f"{FOREIGN_CSV}: one row for each session and share, with BUY_MN and SELL_MN in Tk million and a SOURCE_URL.")
        return 0
    try:
        return collect(args.pages, max(1.0, args.delay))
    except (Refused, RuntimeError, requests.RequestException) as err:
        log.error("%s Stored figures are kept.", err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
