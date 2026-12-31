"""Tests for the one-page share infographics and the company names they show."""

import re

import company_data
import investment_dashboard as dash
import investment_rules as rules
import market_view as mv
import share_infographic as share
import stock_scoring_engine as engine_mod
from test_engine import make_news, world  # noqa: F401 - world is a fixture


def test_every_share_can_be_drawn(world):  # noqa: F811
    trades, news = world[0], make_news(("2026-02-10", "S01", "Dividend", "Cash dividend"))
    engine = engine_mod.Engine(trades, news)
    result = engine.rank(str(trades["DATE"].max()))
    dash.names(result, engine.news)
    for r in result["rows"].values():
        page = share.page_html(r, result, engine.panel)
        assert r["code"] in page and r["signal"] in page and rules.DISCLAIMER[:40] in page
        assert not re.search(r"\b(nan|None)\b", re.sub(r"<style.*?</style>", "", page, flags=re.S)), r["code"]


def test_missing_figures_are_named_not_guessed(world):  # noqa: F811
    trades, news = world[0], make_news(("2026-02-10", "S01", "Dividend", "Cash dividend"))
    engine = engine_mod.Engine(trades, news)
    result = engine.rank(str(trades["DATE"].max()))
    r = {**next(iter(result["rows"].values())), "fundamentals": None, "ownership": None, "plan": {}}
    page = share.page_html(r, result, engine.panel)
    assert "No company figures are stored" in page and "No shareholding figures" in page and "Not enough price history for a stop" in page


def test_text_from_outside_is_escaped(world):  # noqa: F811
    trades, news = world[0], make_news(("2026-02-10", "S01", "Dividend", "Cash dividend"))
    engine = engine_mod.Engine(trades, news)
    result = engine.rank(str(trades["DATE"].max()))
    r = {**next(iter(result["rows"].values())), "company": "<script>x</script>"}
    assert "<script>" not in share.page_html(r, result, engine.panel)


def test_nothing_is_made_where_signals_are_off(monkeypatch, tmp_path):
    monkeypatch.setenv("STOCK_SIGNALS", "off")
    monkeypatch.setattr(mv, "PAGE_DIR", tmp_path)
    assert share.main([]) == 0 and not list(tmp_path.iterdir())


def test_axis_numbers_are_round():
    assert share.ticks(23.7, 39.5) == [25, 30, 35]
    assert share.ticks(9.95, 10.05)


def test_company_names():
    html = ("<select><option>Select</option><option value='JAMUNABANK|Main'>JAMUNABANK | JAMUNA BANK PLC.</option>"
            "<option>BSRMLTD | BSRM LIMITED</option><option>AMCL(PRAN) | PRIME 1ST OF INDIA'S LTD.</option></select>")
    assert company_data.parse_names(html) == {"JAMUNABANK": "Jamuna Bank PLC.", "BSRMLTD": "BSRM Limited", "AMCL(PRAN)": "Prime 1st of India's Ltd."}
