"""
market_data.py - Market-wide figures and past sessions from DSE's public pages.

  data/dse_market_daily.csv   one row per session: turnover, trades, DSEX/DS30/DSES,
                              breadth and the day's DSEX range
  data/dse_index_history.csv  DSEX close for about the last year

scraper.py calls update_all() after saving the day's prices. It also fills in up to
three missed sessions in dse_daily_trades.csv. To load more past sessions at once:

    python market_data.py --backfill 40
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

import scraper as s

MARKET_CSV = s.DATA_DIR / "dse_market_daily.csv"
INDEX_CSV = s.DATA_DIR / "dse_index_history.csv"
RECENT_URL = f"{s.NEW_SITE}/recent-market-information"
INDEX_HISTORY_URL = f"{s.NEW_SITE}/api/live/index-history"
INDEX_INTRADAY_URL = f"{s.NEW_SITE}/api/live/index-intraday"
ARCHIVE_URL = f"{s.OLD_SITE}/day_end_archive.php"

RECENT_COLS = ["DATE", "TRADES", "VOLUME", "TURNOVER_MN", "MCAP_EQUITY_MN", "MCAP_MN", "DSEX", "DSES", "DS30"]
EXTRA_COLS = ["DSEX_PREV", "DSEX_OPEN", "DSEX_HIGH", "DSEX_LOW", "ADVANCED", "DECLINED", "UNCHANGED", "NEXT_SESSION"]
MARKET_COLS = RECENT_COLS + EXTRA_COLS


def _read(path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    return pd.DataFrame()


def _upsert(path, new: pd.DataFrame, cols: list[str]) -> None:
    """Merge by DATE. A new non-blank value wins; a blank never erases a stored value."""
    new = new.reindex(columns=cols).astype(object).where(lambda d: d.notna(), "").astype(str).set_index("DATE")
    old = _read(path)
    if not old.empty:
        old = old.reindex(columns=cols).fillna("").set_index("DATE")
        new = new.where(new != "").combine_first(old.where(old != "")).fillna("")
    out = new.reindex(columns=cols[1:]).sort_index().reset_index()
    tmp = path.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


def fetch_recent(session: requests.Session) -> pd.DataFrame:
    """The 'Recent Market Information' table: about 30 to 40 sessions, newest first."""
    soup = BeautifulSoup(s.fetch(session, RECENT_URL).text, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(cells) >= 9 and len(cells[0]) == 10 and cells[0][4] == "-":
            rows.append([cells[0], *[s.clean_numeric(c) for c in cells[1:9]]])
    if not rows:
        raise RuntimeError("Recent market table not found.")
    return pd.DataFrame(rows, columns=RECENT_COLS)


def fetch_today(session: requests.Session, trade_date: str) -> pd.DataFrame:
    market = s.fetch(session, s.PRICE_SNAPSHOT_URL).json().get("market") or {}
    sess = market.get("session") or {}
    # While trading, DSE serves today's unfinished figures under the previous session's date.
    if sess.get("isOpen") or sess.get("sessionDate") != trade_date:
        return pd.DataFrame(columns=MARKET_COLS)
    idx = {i["key"]: i for i in market.get("indices") or []}
    totals, breadth = market.get("totals") or {}, market.get("breadth") or {}
    today = (sess.get("today") or {}).get("date") or ""
    row = {
        "DATE": trade_date, "TRADES": totals.get("trades"), "VOLUME": totals.get("volume"),
        "TURNOVER_MN": totals.get("turnover"), "DSEX": idx.get("DSEX", {}).get("value"),
        "DSES": idx.get("DSES", {}).get("value"), "DS30": idx.get("DS30", {}).get("value"),
        "DSEX_PREV": idx.get("DSEX", {}).get("prev"), "ADVANCED": breadth.get("advanced"),
        "DECLINED": breadth.get("declined"), "UNCHANGED": breadth.get("unchanged"),
        "NEXT_SESSION": today if today > trade_date else (sess.get("next") or {}).get("date"),
    }
    intraday = s.fetch(session, INDEX_INTRADAY_URL, params={"code": "DSEX"}).json()
    values = [p["value"] for p in intraday.get("points") or [] if p.get("value")]
    if values and intraday.get("day") == trade_date:
        row.update(DSEX_OPEN=values[0], DSEX_HIGH=max(values), DSEX_LOW=min(values))
    return pd.DataFrame([row])


def fetch_index_history(session: requests.Session) -> pd.DataFrame:
    points = s.fetch(session, INDEX_HISTORY_URL, params={"code": "DSEX", "range": "1Y"}).json().get("points") or []
    rows = []
    for p in points:
        try:
            day = datetime.strptime(p["t"].replace("Sept", "Sep"), "%d %b '%y").strftime("%Y-%m-%d")
        except ValueError:
            continue
        rows.append({"DATE": day, "DSEX": p["value"]})
    if not rows:
        raise RuntimeError("DSEX history was empty.")
    return pd.DataFrame(rows)


def fetch_archive_day(date: str) -> pd.DataFrame:
    """One past session of all securities from the old site's day-end archive."""
    params = {"startDate": date, "endDate": date, "inst": "All Instrument", "archive": "data"}
    resp = requests.get(ARCHIVE_URL, params=params, headers=s.HEADERS, timeout=90)
    resp.raise_for_status()
    rows = []
    for tr in BeautifulSoup(resp.text, "html.parser").find_all("tr"):
        c = [td.get_text(strip=True) for td in tr.find_all("td", recursive=False)]
        if len(c) == 12 and c[1] == date:
            rows.append(dict(zip(["TRADING_CODE", "LTP", "HIGH", "LOW", "OPENP", "CLOSEP", "YCP", "TRADE",
                                  "VALUE_MN", "VOLUME"], c[2:])))
    if not rows:
        raise RuntimeError(f"No archive rows for {date}.")
    return pd.DataFrame(rows)


def backfill_trades(limit: int) -> int:
    """Add missing past sessions, limited to securities on today's main board."""
    trades = _read(s.TRADES_CSV)
    market = _read(MARKET_CSV)
    if trades.empty or market.empty:
        return 0
    latest = trades["DATE"].max()
    have = set(trades["DATE"])
    missing = [d for d in sorted(market["DATE"], reverse=True) if d < latest][:limit]
    missing = [d for d in missing if d not in have]
    if not missing:
        return 0
    # The archive has no sector or category, so today's classification is used.
    info = trades[trades["DATE"] == latest].set_index("TRADING_CODE")[["CATEGORY", "SECTOR", "BOARD"]]

    def one(date: str) -> pd.DataFrame | None:
        try:
            df = fetch_archive_day(date)
        except Exception as exc:  # noqa: BLE001 - a gap is acceptable, a crash is not
            s.log.warning("Past session %s not loaded: %s", date, exc)
            return None
        df["TRADING_CODE"] = df["TRADING_CODE"].str.replace(r"\(.*\)$", "", regex=True).str.upper()
        df = df[df["TRADING_CODE"].isin(info.index)].join(info, on="TRADING_CODE")
        ltp, ycp = df["LTP"].map(s.clean_numeric), df["YCP"].map(s.clean_numeric)
        df["CHANGE"] = (ltp - ycp).where(ltp > 0, 0.0).round(4)
        return s.finalize_trades(df, date, source="old.dsebd.org (archive)")

    # One request at a time, saved as it arrives: the old site fails under parallel load.
    added = failures = 0
    for date in missing:
        df = one(date)
        if df is None:
            failures += 1
            if failures >= 3:
                s.log.warning("Old site is not responding well; stopping. Run again later for the rest.")
                break
            time.sleep(10)
            continue
        s.append_dedup_by_date(df, s.TRADES_CSV, s.TRADE_COLUMNS, ["DATE", "TRADING_CODE"])
        added, failures = added + 1, 0
        time.sleep(1)
    s.log.info("Past sessions added: %d of %d missing.", added, len(missing))
    return added

def update_all(session: requests.Session, trade_date: str, backfill: int = 3) -> None:
    """Refresh market files. Each step may fail without stopping the daily run."""
    steps = (
        ("recent market table", lambda: _upsert(MARKET_CSV, fetch_recent(session), MARKET_COLS)),
        ("today's market figures", lambda: _upsert(MARKET_CSV, fetch_today(session, trade_date), MARKET_COLS)),
        ("DSEX history", lambda: _upsert(INDEX_CSV, fetch_index_history(session), ["DATE", "DSEX"])),
        ("past sessions", lambda: backfill_trades(backfill)),
    )
    for name, step in steps:
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            s.log.warning("Could not update %s: %s", name, exc)
    s.log.info("Market files updated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update DSE market history.")
    parser.add_argument("--backfill", type=int, default=3, help="How many recent past sessions to check.")
    args = parser.parse_args()
    stored = _read(s.TRADES_CSV)
    if stored.empty:
        sys.exit("Run scraper.py first.")
    update_all(s.build_session(), stored["DATE"].max(), args.backfill)
