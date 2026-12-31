"""Tests for the company figures and shareholding from CSE. The pages here are small imitations of the real layout."""

import pandas as pd
import pytest

from test_engine import cd, eng, fa, make_news, world  # noqa: F401


def page(eps_rows, holding_rows, dividend="130.00 (Cash-June 2026)"):
    cell = lambda *v: "".join(f"<td>{x}</td>" for x in v)  # noqa: E731
    return ("<div>SHARE | 99 | menu</div><h1>Current Market Information</h1><table><tr>" + cell("Company Secretary", "A Person", "01700000000") + "</tr><tr>" + cell("Paid-up Capital in BDT* (mn)", "1,000.00")
            + cell("Face Value", "10") + cell("Paid up Share", "100000000") + "</tr><tr>" + cell("Reserve / Surplus(mn)", "3,000.00") + "</tr></table><table>"
            + "".join(f"<tr><td> As on <b>{d}</b> {'(year ended)' if i else ''}</td>{cell(*v)}</tr>" for i, (d, *v) in enumerate(holding_rows)) + "</table><table><tr>"
            + cell("Dividend(%)", dividend) + "</tr></table><table><tr><td>Performance Year</td></tr>" + "".join(f"<tr>{cell(*r)}</tr>" for r in eps_rows) + "</table>")


HELD = [("30-Nov, 2026", 44.34, 0, 13.27, 13.52, 28.87), ("31-Oct, 2026", 44.15, 0, 13.92, 13.89, 28.04)]
YEARS = [(2025, 8.38, 0, 0, 0, 54.32, 0, 10901.14, 0, "10%C,20%B", 3.28), (2024, 6.74, 0, 0, 0, 46.08, 0, 7800.87, 0, "12.5%C,12.5%B", 4.28)]


def test_company_page():
    f, held = cd.parse_page(page(YEARS, HELD))
    assert (f["SHARES_MN"], f["PAID_UP_MN"], f["DPS"], f["DIVIDEND_FOR"]) == (100, 1000, 13, "June 2026")
    assert (f["NAV"], f["NAV_YEAR"], f["EPS_YEAR"], f["BONUS_PCT"], f["EPS_YEAR_BEFORE"]) == (54.32, 2025, 8.38, 20, 6.74)
    assert [h["AS_OF"] for h in held] == ["2026-11-30", "2026-10-31"] and held[0]["FOREIGN_PCT"] == 13.52
    assert "Person" not in str(f) and "017" not in str(f)  # contact details are never kept


def test_shareholding_that_does_not_add_up_is_left_out():
    assert cd.parse_page(page([], [("30-Nov, 2026", 44, 0, 13, 13, 60)]))[1] == []
    assert cd.parse_page("<h1>Current Market Information</h1>")[0]["SHARES_MN"] is None


@pytest.mark.parametrize("text,cash", [("130.00 (Cash-June 2026)", 130), ("30.00(10%-Cash & 20%-Stock-December 2025)", 10), ("0.00 (No Dividend- December 2025)", 0), ("10.00 (Stock-June 2026)", 0), ("", None)])
def test_cash_dividend(text, cash):
    assert cd.cash_dividend(text) == cash


def test_eps_table():
    row = lambda n, code, *v: f'<div class="pe_ratio_tabs_cont"><div>{n}.</div><div>{code}</div><div><table><tr><td>Jul</td><td>Jun</td></tr></table></div>' + "".join(f"<div>{x}</div>" for x in v) + "</div>"  # noqa: E731
    e = cd.parse_eps(row(1, "AAA", 8.77, "0.00", "0.00", 35.08, 31.24, 215.4) + row(2, "BBB", "0.00", "0.00", "0.00", "0.00", -0.70, 3.3) + row(3, "CCC", "0.00", "0.00", -1.84, -2.45, -2.24, 3.1)).set_index("TRADING_CODE")
    assert (e.loc["AAA", "EPS_ANNUALISED"], e.loc["AAA", "INTERIM_MONTHS"]) == (35.08, 3)
    assert pd.isna(e.loc["BBB", "EPS_ANNUALISED"]) and e.loc["CCC", "EPS_ANNUALISED"] == -2.45  # 0.00 means not reported; a loss is a figure


def test_a_refusal_stops_the_collection():
    class Site:
        status_code, text = 403, "Forbidden"

        def get(self, *a, **k):
            return self
    with pytest.raises(cd.Refused):
        cd.get(Site(), "https://example.com")
    assert "Mozilla" not in cd.session().headers["User-Agent"]


def test_page_order():
    checked = {"OLD": "2026-12-01", "NEW": "2026-12-30", "RESULT": "2026-12-30"}
    assert cd.order(["NEW", "OLD", "RESULT", "NEVER"], checked, {"RESULT"}) == ["NEVER", "RESULT", "OLD", "NEW"]


FIG = {"EPS_AUDITED": 5.0, "EPS_ANNUALISED": 9.0, "INTERIM_MONTHS": 9, "FACE_VALUE": 10.0, "SHARES_MN": 100.0, "PAID_UP_MN": 1000.0, "RESERVE_MN": 3000.0, "NAV": 48.0,
       "NAV_YEAR": 2025, "EPS_YEAR": 6.0, "EPS_YEAR_BEFORE": 5.0, "BONUS_PCT": 20.0, "BONUS_PCT_BEFORE": 0.0, "DPS": 2.0, "DIVIDEND_FOR": "December 2025", "SOURCE_URL": "https://example.com/a"}


def test_choices_made_for_the_accounts(world):  # noqa: F811
    cd.store_figures({"S00": FIG, "S01": {**FIG, "DIVIDEND_FOR": "December 2026"}, "S02": {**FIG, "INTERIM_MONTHS": 3}}, "2026-02-01")
    a = cd.accounts("2026-03-01")
    assert a["S00"]["EPS_TTM"] == 5 and a["S00"]["NAV"] == pytest.approx(40)  # the lower EPS; NAV spread over the bonus shares
    assert (a["S00"]["GROWTH_NOW"], a["S00"]["GROWTH_BEFORE"]) == (9, 5)
    assert a["S01"]["NAV"] == 40 and "reserves" in a["S01"]["NAV_BASIS"]  # the reported NAV is older than the accounts
    assert (a["S02"]["GROWTH_NOW"], a["S02"]["GROWTH_BEFORE"]) == (6, 5)  # one quarter is too little to call growth
    assert cd.accounts("2026-01-31") == {}
    cd.store_figures({"S03": {**FIG, "DIVIDEND_FOR": "December 2026", "RESERVE_MN": -500.0}}, "2026-02-01")
    odd = cd.accounts("2026-03-01")["S03"]
    assert odd["NAV"] == 5 and fa.problems({**odd}, "2026-03-01") == ["NAV figures disagree on the source page"]


def test_only_changes_are_added_and_history_is_kept(world):  # noqa: F811
    assert cd.store_figures({"S00": FIG}, "2026-02-01") == 1
    assert cd.store_figures({"S00": FIG}, "2026-02-02") == 0
    assert cd.store_figures({"S00": {"EPS_AUDITED": 7.0}}, "2026-02-03") == 1
    assert cd.accounts("2026-02-02")["S00"]["EPS_AUDITED"] == 5 and cd.accounts("2026-02-03")["S00"]["EPS_AUDITED"] == 7
    assert cd.accounts("2026-02-03")["S00"]["SHARES_MN"] == 100


def hold(code, seen, *months):
    cd.store_holdings([{"TRADING_CODE": code, "AS_OF": d, "SPONSOR_PCT": s, "GOVT_PCT": 0.0, "INSTITUTION_PCT": i, "FOREIGN_PCT": f, "PUBLIC_PCT": 100 - s - i - f, "SEEN": seen, "SOURCE_URL": "https://example.com/a"} for d, s, i, f in months])


def test_ownership_score_and_monthly_foreign_flow(world):  # noqa: F811
    hold("UP", "2026-02-10", ("2026-01-31", 45, 20, 6), ("2025-12-31", 44, 18, 5))
    hold("DOWN", "2026-02-10", ("2026-01-31", 25, 15, 4), ("2025-12-31", 28, 18, 5))
    held = cd.holdings("2026-02-10")
    up, down = (fa.ownership(held[c], 100, 50.0, "Bank") for c in ("UP", "DOWN"))
    assert up["foreign_net_mn"] == pytest.approx(50) and down["foreign_net_mn"] == pytest.approx(-50)
    assert up["score"] > 75 and down["score"] < 25
    assert fa.ownership(None, 100, 50.0, "Bank") is None and cd.holdings("2026-02-09") == {}


def test_collected_figures_reach_the_score_without_look_ahead(world, monkeypatch):  # noqa: F811
    trades, dates, _ = world
    codes = [f"S{k:02d}" for k in range(12)]
    cd.store_figures({c: FIG for c in codes}, dates[-3])
    for c in codes:
        hold(c, dates[-3], ("2026-02-28", 45, 20, 6), ("2026-01-31", 44, 18, 5))
    engine = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x")))
    before, after = engine.rank(dates[-4])["rows"]["S00"], engine.rank(dates[-1])["rows"]["S00"]
    assert before["scores"]["fundamental"] is None and before["scores"]["ownership"] is None and before["coverage"] == 0.65
    assert after["coverage"] == 1 and after["fundamentals"]["verified"] and after["fundamentals"]["free_float"] == 55
    assert after["fundamentals"]["market_cap_mn"] == pytest.approx(100 * after["close"])


def test_your_own_newer_figures_win(world):  # noqa: F811
    trades, dates, tmp = world
    cd.store_figures({"S00": FIG}, dates[0])
    pd.DataFrame([{"TRADING_CODE": "S00", "AS_OF": "2026-01-31", "PUBLISHED": dates[5], "EPS_TTM": 4, "EPS_PREV": 2, "SOURCE_URL": "https://example.com/mine"}]).reindex(columns=fa.COLUMNS).to_csv(tmp / "fundamentals.csv", index=False)
    f = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x"))).rank(dates[-1])["rows"]["S00"]["fundamentals"]
    assert f["eps"] == 4 and f["eps_growth"] == 100 and f["nav"] == 40 and f["source"].endswith("mine")


def test_foreign_trades_need_a_source(world):  # noqa: F811
    trades, dates, _ = world
    rows = [[dates[-1], "S00", 40, 10, "https://example.com/f"], [dates[-1], "S01", 40, 10, ""], [dates[-1], "MARKET", 100, 150, "https://example.com/f"]]
    pd.DataFrame(rows, columns=cd.FOREIGN_COLS).to_csv(cd.FOREIGN_CSV, index=False)
    result = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x"))).rank(dates[-1])
    assert result["rows"]["S00"]["ownership"]["session_net_pct"] == pytest.approx(30 / trades[(trades["TRADING_CODE"] == "S00") & (trades["DATE"] == dates[-1])]["VALUE_MN"].iloc[0] * 100)
    assert result["rows"]["S01"]["ownership"] is None and result["foreign_market"]["NET_MN"].iloc[0] == -50
