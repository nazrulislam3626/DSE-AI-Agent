"""Tests for the market overview over a day and longer periods."""

import re

import numpy as np
import pandas as pd
import pytest

import infographic
import market_period as mp
import market_view as mv
from test_engine import make_news, make_trades, world  # noqa: F401 - world is a fixture


def tables(trades, sessions):
    """Exchange-wide figures that match the synthetic trades."""
    n = np.arange(len(sessions))
    market = pd.DataFrame({"DATE": sessions, "TURNOVER_MN": 1000.0 + n, "TRADES": 2e5, "VOLUME": 1e8, "MCAP_EQUITY_MN": 3e6, "MCAP_MN": 6e6 + n, "DSEX": 5000.0 + n,
                           "DS30": 2000.0, "DSES": 1000.0})
    return market, pd.Series(market["DSEX"].to_numpy(), sessions)


@pytest.fixture
def market():
    trades = make_trades(sessions=150)
    sessions = sorted(trades["DATE"].unique())
    return trades, sessions, *tables(trades, sessions)


def test_periods_cover_calendar_time(market):
    trades, _, rows, index = market
    m = mp.Market(trades, rows, index, "2026-07-29")  # a Wednesday; the synthetic weeks run Monday to Friday
    assert m.window("daily") == (["2026-07-29"], ["2026-07-28"])
    days, before = m.window("weekly")
    assert (days[0], days[-1], len(days)) == ("2026-07-23", "2026-07-29", 5) and (before[0], before[-1]) == ("2026-07-16", "2026-07-22")
    assert m.window("monthly")[0][0] == "2026-06-30" and m.window("quarterly")[0][0] == "2026-04-30"
    assert m.window("half_yearly")[1] == []  # the history does not reach back a full year


def test_changes_run_from_the_close_before_the_period(market):
    trades, sessions, rows, index = market
    v = mp.Market(trades, rows, index, sessions[-1]).period("weekly")
    base = sessions[sessions.index(v["from"]) - 1]
    assert v["base"] == base and v["dsex_pct"] == pytest.approx((index.iloc[-1] / index[base] - 1) * 100)
    close = trades.pivot_table(index="DATE", columns="TRADING_CODE", values="CLOSEP")
    pd.testing.assert_series_equal(v["returns"].sort_index(), (close.iloc[-1] / close.loc[base] - 1) * 100, check_names=False)
    assert v["turnover"] == pytest.approx(rows["TURNOVER_MN"].tail(v["sessions"]).mean()) and v["turnover_chg"] > 0
    assert sum(s["share"] for s in v["sectors"]) == pytest.approx(100) and sum(s["share_chg"] for s in v["sectors"]) == pytest.approx(0, abs=1e-9)


def test_a_bonus_issue_is_not_a_fall(market):
    trades, sessions, rows, index = market
    t, day = trades.copy(), sessions[-3]
    later = (t["TRADING_CODE"] == "S00") & (t["DATE"] >= day)
    before = mp.Market(t, rows, index, sessions[-1]).period("weekly")["returns"]["S00"]
    for col in ("LTP", "HIGH", "LOW", "CLOSEP", "YCP"):
        t.loc[later, col] = t.loc[later, col] / 2
    assert mp.Market(t, rows, index, sessions[-1]).period("weekly")["returns"]["S00"] == pytest.approx(before, abs=0.1)


def test_missing_history_is_reported_and_not_compared(market):
    trades, sessions, rows, index = market
    short = trades[trades["DATE"] >= sessions[-10]]
    v = mp.Market(short, rows.tail(15), index, sessions[-1]).period("monthly")
    assert v["stock_days"] == 10 and not v["complete"] and v["stock_from"] == sessions[-10] and v["market_days"] == 15
    assert v["turnover_chg"] is None and v["mcap_pct"] is None and all(s["share_chg"] is None for s in v["sectors"])
    assert v["dsex_pct"] is not None  # DSEX has its own, longer history
    first = short[short["DATE"] == sessions[-10]].set_index("TRADING_CODE")["YCP"]  # the close before the first stored session
    last = short[short["DATE"] == sessions[-1]].set_index("TRADING_CODE")["CLOSEP"]
    assert v["returns"]["S01"] == pytest.approx((last["S01"] / first["S01"] - 1) * 100)


def test_market_pe_and_value_movers():
    codes = [f"C{i}" for i in range(120)]
    prices, accounts = pd.Series(10.0, codes), {c: {"EPS_AUDITED": 1.0, "SHARES_MN": 5.0} for c in codes}
    assert mp.market_pe(accounts, prices, pd.Series("Bank", codes)) == (pytest.approx(10), 120)
    assert mp.market_pe(accounts, prices, pd.Series("MutFund", codes)) is None
    accounts["C3"]["EPS_AUDITED"], accounts["C4"]["EPS_AUDITED"] = -500.0, None  # one huge loss must not distort the ratio
    assert mp.market_pe(accounts, prices, pd.Series("Bank", codes)) == (pytest.approx(10), 118)
    returns = pd.Series(0.0, codes)
    returns["C1"], returns["C2"] = 25.0, -20.0
    up, down = mp.value_movers(accounts, prices, returns)
    assert up == [{"TRADING_CODE": "C1", "ADDED_MN": pytest.approx(10)}] and down == [{"TRADING_CODE": "C2", "ADDED_MN": pytest.approx(-12.5)}]
    assert mp.value_movers({}, prices, returns) is None


def test_company_figures_stored_just_after_the_date(monkeypatch):
    stored = {f"C{i}": {"PUBLISHED": "2026-12-31"} for i in range(120)}
    monkeypatch.setattr(mv.company_data, "accounts", lambda date: stored if date >= "2026-12-31" else {})
    assert mv.overview_accounts("2026-12-31") == (stored, None)
    assert mv.overview_accounts("2026-12-30") == (stored, "2026-12-31")
    assert mv.overview_accounts("2026-12-20") == ({}, None)


@pytest.mark.parametrize("sessions", [1, 2, 8, 150])
def test_every_page_can_be_drawn(world, monkeypatch, sessions):  # noqa: F811
    trades = make_trades(sessions=sessions)
    dates = sorted(trades["DATE"].unique())
    rows, _ = tables(trades, dates)
    rows.to_csv(world[2] / "dse_market_daily.csv", index=False)
    rows[["DATE", "DSEX"]].to_csv(world[2] / "dse_index_history.csv", index=False)
    monkeypatch.setattr(infographic.regulatory, "load", lambda: (pd.DataFrame(columns=["DATE", "SOURCE", "KIND", "TITLE", "DETAILS", "URL", "NOTE"]), None, {}))
    news = make_news((dates[-1], "S01", "Dividend", "Cash dividend <b>"))
    for period in mp.PERIODS:
        f = mv.build_view(trades, news, dates[-1], period)
        report = infographic.build(trades, news, dates[-1], "# AI headline\n## A. Rise\nText", period)
        pages = [mv.commentary_html(f, None), mv.sectors_html(f), *(infographic.report_html(report, n) for n in infographic.PAGES)]
        for page in pages:
            text = re.sub(r"<style.*?</style>", "", page, flags=re.S)
            assert not re.search(r"\b(nan|None|inf)\b", text), (period, re.search(r".{60}\b(nan|None|inf)\b.{20}", text, re.S))
        assert ("AI headline" in pages[2]) == (period == "daily")  # a day's AI text never heads a longer period
        assert mp.PERIODS[period][0] in mv.figures_csv(f)


def test_pages_work_without_market_files(world):  # noqa: F811
    trades = make_trades(sessions=6)
    for period in mp.PERIODS:
        f = mv.build_view(trades, make_news((trades["DATE"].max(), "S01", "AGM", "x")), trades["DATE"].max(), period)
        assert mv.commentary_html(f, None) and mv.sectors_html(f)


def test_file_names():
    assert infographic.file_name("2026-12-30", "pdf") == "dse_infographic_2026-12-30.pdf"
    assert infographic.file_name("2026-12-30", "png", 1, "weekly") == "dse_infographic_2026-12-30_weekly_1page.png"


def test_bo_accounts_show_their_own_date(tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "DATA_DIR", tmp_path)
    assert mv.bo_accounts("2026-12-30", "2026-12-24") is None
    (tmp_path / "bo_accounts.csv").write_text("DATE,BO_ACCOUNTS,SOURCE_URL\n2026-06-30,1000,x\n2026-11-30,1100,x\n2026-12-28,1210,x\n")
    week, half = mv.bo_accounts("2026-12-30", "2026-12-24"), mv.bo_accounts("2026-12-30", "2026-07-01")
    assert (week["count"], week["date"], week["since"], week["chg"]) == (1210, "2026-12-28", "2026-11-30", pytest.approx(10))
    assert half["since"] == "2026-06-30" and half["chg"] == pytest.approx(21)
    assert mv.bo_accounts("2026-07-15", "2026-07-15") == {"date": "2026-06-30", "count": 1000, "url": "x", "since": None, "chg": None}
