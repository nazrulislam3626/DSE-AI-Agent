"""
scraper.py - Deterministic DSE (Dhaka Stock Exchange) data ingestion.

Collects the day's share prices and corporate news/disclosures and appends them
to two append-only master CSVs:

    data/dse_daily_trades.csv
    data/dse_daily_news.csv

Sources (checked against the live site in Nov 2026, when dsebd.org began
redirecting to the new dse.com.bd site):

  Prices
    1. https://www.dse.com.bd/api/live/snapshot           (JSON, primary)
    2. https://old.dsebd.org/latest_share_price_scroll_l.php (HTML table,
       parsed with BeautifulSoup, fallback)
  News / disclosures
    1. https://www.dse.com.bd/api/live/news/browse?cursor=  (JSON, paginated)
    2. https://www.dse.com.bd/news  (HTML page; the embedded Next.js payload is
       parsed with BeautifulSoup, fallback)

Every row is tagged with DATE = the trading date in Asia/Dhaka (UTC+6), so a
GitHub Actions runner on UTC still records the correct Dhaka date.

If the market did not trade today (Friday, Saturday, a public holiday, or the
source still shows a previous session) the script logs the reason and exits
with status 0 without touching the CSVs.

Usage:
    python scraper.py              # normal daily run
    python scraper.py --force      # store whatever session the source reports,
                                   # tagged with that session's own date
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytz
import requests
from bs4 import BeautifulSoup

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DHAKA_TZ = pytz.timezone("Asia/Dhaka")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRADES_CSV = DATA_DIR / "dse_daily_trades.csv"
NEWS_CSV = DATA_DIR / "dse_daily_news.csv"

NEW_SITE = "https://www.dse.com.bd"
OLD_SITE = "https://old.dsebd.org"
PRICE_SNAPSHOT_URL = f"{NEW_SITE}/api/live/snapshot"
PRICE_HTML_URL = f"{OLD_SITE}/latest_share_price_scroll_l.php"
NEWS_API_URL = f"{NEW_SITE}/api/live/news/browse"
NEWS_HTML_URL = f"{NEW_SITE}/news"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

REQUEST_TIMEOUT = 30  # seconds
MAX_RETRIES = 4
BACKOFF_SECONDS = 3
MAX_NEWS_PAGES = 10  # safety cap on pagination

NUMERIC_COLS = ["LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "TRADE", "VALUE_MN", "VOLUME"]
TRADE_COLUMNS = [
    "DATE", "TRADING_CODE", "LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE",
    "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME", "CATEGORY", "SECTOR", "BOARD", "SOURCE",
]
NEWS_COLUMNS = [
    "DATE", "NEWS_ID", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TIME",
    "TITLE", "NEWS", "SOURCE",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | scraper | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("scraper")


class MarketClosedError(RuntimeError):
    """Raised when the source shows no trading session for today's Dhaka date."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def dhaka_now() -> datetime:
    return datetime.now(DHAKA_TZ)


def dhaka_today() -> str:
    return dhaka_now().strftime("%Y-%m-%d")


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def fetch(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    """GET with timeout and exponential-backoff retries on network/5xx/429 errors."""
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            # 4xx other than 429 will not get better on retry.
            if status is not None and 400 <= status < 500 and status != 429:
                break
            wait = BACKOFF_SECONDS * (2 ** (attempt - 1))
            log.warning("GET %s failed (attempt %d/%d): %s - retrying in %ds",
                        url, attempt, MAX_RETRIES, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}")


def clean_numeric(value: Any) -> float:
    """Strip commas/whitespace; map '', '-', '--', 'N/A', None to 0.0."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return 0.0 if pd.isna(value) else float(value)
    text = str(value).strip().replace(",", "").replace("−", "-")
    if text in {"", "-", "--", "---", "N/A", "n/a", "NA", "nan", "None"}:
        return 0.0
    try:
        return float(text)
    except ValueError:
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        return float(match.group()) if match else 0.0


def safe_pct_change(change: pd.Series, ycp: pd.Series) -> pd.Series:
    """PCT_CHANGE = CHANGE / YCP * 100, returning 0.0 where YCP is 0."""
    ycp_safe = ycp.where(ycp != 0)
    pct = (change / ycp_safe) * 100.0
    return pct.fillna(0.0).round(4)


def finalize_trades(df: pd.DataFrame, trade_date: str, source: str) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        df[col] = df[col].map(clean_numeric).astype(float)
    df["TRADING_CODE"] = df["TRADING_CODE"].astype(str).str.strip().str.upper()
    df = df[df["TRADING_CODE"] != ""].copy()
    df["PCT_CHANGE"] = safe_pct_change(df["CHANGE"], df["YCP"])
    df["DATE"] = trade_date
    df["SOURCE"] = source
    for col in ("CATEGORY", "SECTOR", "BOARD"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df = df.drop_duplicates(subset=["DATE", "TRADING_CODE"], keep="last")
    return df[TRADE_COLUMNS].sort_values("TRADING_CODE").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def scrape_prices_json(session: requests.Session, force: bool) -> pd.DataFrame:
    """Primary source: the JSON snapshot behind dse.com.bd's Latest Share Price page."""
    payload = fetch(session, PRICE_SNAPSHOT_URL).json()
    prices = payload.get("prices") or {}
    sess = prices.get("session") or (payload.get("market") or {}).get("session") or {}
    session_date = str(sess.get("sessionDate") or sess.get("date") or "")
    trading_day = bool(sess.get("tradingDay", True))
    today = dhaka_today()

    if force and sess.get("isOpen") and session_date != today:
        # While trading, DSE already serves today's prices but still reports the previous session's date.
        raise MarketClosedError(f"DSE is trading now; today's prices are not final and {session_date} is no longer served.")

    if not force:
        if not trading_day:
            raise MarketClosedError(f"DSE reports {today} is not a trading day (holiday/weekend).")
        if session_date and session_date != today:
            raise MarketClosedError(
                f"Latest DSE session is {session_date}, not today ({today}); market closed today."
            )
        if sess.get("isOpen"):
            log.warning("Market session is still open - storing an intraday snapshot.")

    cols = prices.get("cols") or []
    rows = prices.get("rows") or []
    if not cols or not rows:
        raise RuntimeError("Price snapshot JSON contained no rows.")

    raw = pd.DataFrame(rows, columns=cols)
    df = pd.DataFrame({
        "TRADING_CODE": raw["code"],
        "LTP": raw["ltp"],
        "HIGH": raw["high"],
        "LOW": raw["low"],
        "CLOSEP": raw["close"],
        "YCP": raw["ycp"],
        "TRADE": raw["trades"],
        "VALUE_MN": raw["value"],
        "VOLUME": raw["volume"],
        "CATEGORY": raw.get("category", ""),
        "SECTOR": raw.get("sector", ""),
        "BOARD": raw.get("board", ""),
    })
    for col in ("LTP", "YCP"):
        df[col] = df[col].map(clean_numeric)
    # DSE's CHANGE column is LTP - YCP. A security with no trade today has LTP 0;
    # its change is 0, not -YCP.
    df["CHANGE"] = (df["LTP"] - df["YCP"]).where(df["LTP"] > 0, 0.0).round(4)

    # DSE's "Latest Share Price" table covers the main (PUBLIC) board.
    if "BOARD" in df.columns and (df["BOARD"] == "PUBLIC").any():
        df = df[df["BOARD"] == "PUBLIC"].copy()

    if force and not session_date:
        raise RuntimeError("Price snapshot JSON gave no session date.")
    trade_date = session_date if force else today
    return finalize_trades(df, trade_date, source="dse.com.bd/api/live/snapshot")


def _parse_html_trade_date(soup: BeautifulSoup) -> str | None:
    """Parse 'Latest Share Price On Nov 26, 2026 at 2:25 PM' into YYYY-MM-DD."""
    text = soup.get_text(" ", strip=True)
    match = re.search(r"Latest Share Price On\s+([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})", text)
    if not match:
        return None
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(re.sub(r"\s+", " ", match.group(1)), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def scrape_prices_html(session: requests.Session, force: bool) -> pd.DataFrame:
    """Fallback source: classic DSE HTML table, parsed with BeautifulSoup."""
    resp = fetch(session, PRICE_HTML_URL)
    soup = BeautifulSoup(resp.text, "html.parser")

    page_date = _parse_html_trade_date(soup)
    today = dhaka_today()
    if not force and page_date and page_date != today:
        raise MarketClosedError(f"Price page shows session {page_date}, not today ({today}).")

    table = soup.select_one("table.shares-table") or max(
        soup.find_all("table"), key=lambda t: len(t.find_all("tr")), default=None
    )
    if table is None:
        raise RuntimeError("Could not locate the share price table in the HTML page.")

    records = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(cells) < 11:
            continue  # header or malformed row
        records.append({
            "TRADING_CODE": cells[1],
            "LTP": cells[2],
            "HIGH": cells[3],
            "LOW": cells[4],
            "CLOSEP": cells[5],
            "YCP": cells[6],
            "CHANGE": cells[7],
            "TRADE": cells[8],
            "VALUE_MN": cells[9],
            "VOLUME": cells[10],
            "BOARD": "PUBLIC",
        })
    if not records:
        raise RuntimeError("Share price table had no data rows.")

    if force and not page_date:
        raise RuntimeError("Price page gave no session date.")
    trade_date = page_date if force else today
    return finalize_trades(pd.DataFrame(records), trade_date, source="old.dsebd.org (HTML)")


def scrape_prices(session: requests.Session, force: bool) -> pd.DataFrame:
    try:
        df = scrape_prices_json(session, force)
        log.info("Prices: %d securities from JSON snapshot.", len(df))
        return df
    except MarketClosedError:
        raise
    except Exception as exc:  # noqa: BLE001 - fall through to the HTML source
        log.warning("JSON price source failed (%s); falling back to HTML table.", exc)
    df = scrape_prices_html(session, force)
    log.info("Prices: %d securities from HTML table.", len(df))
    return df


# --------------------------------------------------------------------------- #
# News / disclosures
# --------------------------------------------------------------------------- #
def _news_rows_to_df(rows: list[dict], source: str) -> pd.DataFrame:
    records = []
    for r in rows:
        records.append({
            "DATE": str(r.get("filedAt") or "").strip(),
            "NEWS_ID": str(r.get("id") or "").strip(),
            "TRADING_CODE": str(r.get("code") or "").strip().upper(),
            "COMPANY_NAME": str(r.get("name") or "").strip(),
            "NEWS_TYPE": str(r.get("type") or "").strip(),
            "TIME": str(r.get("time") or "").strip(),
            "TITLE": re.sub(r"\s+", " ", str(r.get("summary") or "")).strip(),
            "NEWS": re.sub(r"\s+", " ", str(r.get("body") or "")).strip(),
            "SOURCE": source,
        })
    df = pd.DataFrame(records, columns=NEWS_COLUMNS)
    return df.drop_duplicates(subset=["NEWS_ID"], keep="first").reset_index(drop=True)


def scrape_news_api(session: requests.Session, news_date: str) -> pd.DataFrame:
    """Page through the disclosures feed (newest first) until we pass news_date."""
    collected: list[dict] = []
    # Items come back with ids below the cursor. The plain first page can be an hours-old cached
    # copy that misses the newest items, so start from an id far above any real one.
    cursor: str | None = "999999999999"
    for _ in range(MAX_NEWS_PAGES):
        params = {"cursor": cursor} if cursor else None
        data = fetch(session, NEWS_API_URL, params=params).json()
        rows = data.get("rows") or []
        if not rows:
            break
        collected.extend(rows)
        oldest = min(str(r.get("filedAt") or "9999-99-99") for r in rows)
        next_cursor = data.get("nextCursor")
        if oldest < news_date or not next_cursor or str(next_cursor) == str(cursor):
            break
        cursor = str(next_cursor)
    df = _news_rows_to_df(collected, source="dse.com.bd/api/live/news")
    return df[df["DATE"] == news_date]


def _extract_disclosures_from_html(html: str) -> list[dict]:
    """Pull the 'disclosures' JSON array out of the Next.js flight payload."""
    soup = BeautifulSoup(html, "html.parser")
    blobs = []
    for script in soup.find_all("script"):
        text = script.string or script.get_text() or ""
        if "disclosures" in text:
            blobs.append(text)
    for blob in blobs:
        # The payload is a JS string literal containing escaped JSON.
        candidates = (
            blob,
            blob.replace('\\\\', '\x00').replace('\\"', '"').replace('\x00', '\\'),
            blob.encode("utf-8").decode("unicode_escape", errors="ignore"),
        )
        for candidate in candidates:
            start = candidate.find('"disclosures":[')
            if start == -1:
                continue
            i = candidate.index("[", start)
            depth, in_str, esc = 0, False, False
            for j in range(i, len(candidate)):
                ch = candidate[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(candidate[i:j + 1])
                        except json.JSONDecodeError:
                            break
    return []


def scrape_news_html(session: requests.Session, news_date: str) -> pd.DataFrame:
    resp = fetch(session, NEWS_HTML_URL)
    rows = _extract_disclosures_from_html(resp.text)
    if not rows:
        raise RuntimeError("No disclosures found in the news page HTML.")
    df = _news_rows_to_df(rows, source="dse.com.bd/news (HTML)")
    return df[df["DATE"] == news_date]


def scrape_news(session: requests.Session, news_date: str) -> pd.DataFrame:
    try:
        df = scrape_news_api(session, news_date)
        log.info("News: %d disclosures for %s from JSON feed.", len(df), news_date)
        return df
    except Exception as exc:  # noqa: BLE001
        log.warning("JSON news source failed (%s); falling back to HTML page.", exc)
    try:
        df = scrape_news_html(session, news_date)
        log.info("News: %d disclosures for %s from HTML page.", len(df), news_date)
        return df
    except Exception as exc:  # noqa: BLE001
        log.error("News scraping failed on all sources: %s", exc)
        return pd.DataFrame(columns=NEWS_COLUMNS)


# --------------------------------------------------------------------------- #
# Persistence (append-only, deduplicated by DATE)
# --------------------------------------------------------------------------- #
def append_dedup_by_date(new_df: pd.DataFrame, path: Path, columns: list[str],
                         key_cols: list[str]) -> int:
    """Replace any existing rows for the dates in new_df, then append.

    Writes to a temp file and renames it, so a crash never leaves a half-written
    master CSV. Returns the number of rows written for the new date(s).
    """
    if new_df.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = new_df.reindex(columns=columns)
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        existing = existing.reindex(columns=columns)
        dates = set(new_df["DATE"].astype(str))
        existing = existing[~existing["DATE"].astype(str).isin(dates)]
        combined = pd.concat([existing.astype(str), new_df.astype(str)], ignore_index=True)
    else:
        combined = new_df.astype(str)
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    combined = combined.sort_values(key_cols).reset_index(drop=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(path)
    return len(new_df)


def gha_annotation(level: str, message: str) -> None:
    """Show a message on the GitHub Actions run summary (no-op outside Actions)."""
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}", flush=True)


def gha_notice(message: str) -> None:
    gha_annotation("notice", message)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape DSE prices and disclosures.")
    parser.add_argument("--force", action="store_true",
                        help="Store the latest session even if it is not today's date.")
    args = parser.parse_args(argv)

    now = dhaka_now()
    log.info("Run started at %s (Asia/Dhaka).", now.strftime("%Y-%m-%d %H:%M:%S %Z"))

    # First run: with no price history yet, a holiday or weekend run would leave
    # data/ empty and the dashboard blank. Seed it with the latest session the
    # source reports (tagged with that session's own date) instead.
    force = args.force
    if not force and (not TRADES_CSV.exists() or TRADES_CSV.stat().st_size == 0):
        log.info("No price history in %s yet - storing the latest available session.",
                 TRADES_CSV.name)
        force = True

    # DSE trades Sunday-Thursday. Friday = 4, Saturday = 5 in Python's weekday().
    if not force and now.weekday() in (4, 5):
        log.info("MARKET CLOSED: %s is a %s (DSE weekend). Nothing to do; CSVs untouched.",
                 now.strftime("%Y-%m-%d"), now.strftime("%A"))
        gha_notice(f"DSE closed on {now:%Y-%m-%d} ({now:%A}); no new data stored.")
        return 0

    session = build_session()
    try:
        trades = scrape_prices(session, force)
    except MarketClosedError as exc:
        log.info("MARKET CLOSED: %s CSVs untouched.", exc)
        gha_notice(f"{exc} No new data stored (run with force to store the latest session).")
        return 0
    except Exception as exc:  # noqa: BLE001
        log.error("Price scraping failed on all sources: %s. CSVs untouched.", exc)
        gha_annotation("error", f"Price scraping failed on all DSE sources: {exc}")
        return 1

    if trades.empty or trades["TRADE"].sum() == 0:
        log.info("MARKET CLOSED: no trades recorded for %s. CSVs untouched.",
                 trades["DATE"].iloc[0] if not trades.empty else dhaka_today())
        return 0

    trade_date = str(trades["DATE"].iloc[0])
    n_trades = append_dedup_by_date(trades, TRADES_CSV, TRADE_COLUMNS, ["DATE", "TRADING_CODE"])
    log.info("Saved %d price rows for %s -> %s", n_trades, trade_date, TRADES_CSV.name)

    news = scrape_news(session, trade_date)
    if not news.empty and NEWS_CSV.exists() and NEWS_CSV.stat().st_size > 0:
        # The feed sometimes returns fewer items than before, so never drop ones already stored.
        # DSE also renumbers its items, so the same item is recognised by its content, not its id.
        stored = pd.read_csv(NEWS_CSV, dtype=str, keep_default_na=False)
        news = pd.concat([stored[stored["DATE"] == trade_date], news]).drop_duplicates(
            ["TRADING_CODE", "TITLE", "NEWS"], keep="last")
    n_news = append_dedup_by_date(news, NEWS_CSV, NEWS_COLUMNS, ["DATE", "NEWS_ID"])
    if n_news == 0 and not NEWS_CSV.exists():
        pd.DataFrame(columns=NEWS_COLUMNS).to_csv(NEWS_CSV, index=False)
    log.info("Saved %d news rows for %s -> %s", n_news, trade_date, NEWS_CSV.name)

    import market_data  # imported here because market_data uses this module's helpers
    market_data.update_all(session, trade_date)
    return 0


if __name__ == "__main__":
    sys.exit(main())
