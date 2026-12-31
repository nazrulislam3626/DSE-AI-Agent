"""Tests for the stock selection engine. Run: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402
import backtesting_engine  # noqa: E402
import company_data as cd  # noqa: E402
import disclosure_analyzer as da  # noqa: E402
import fundamental_analyzer as fa  # noqa: E402
import investment_rules as rules  # noqa: E402
import prediction_engine as pe  # noqa: E402
import stock_scoring_engine as eng  # noqa: E402
from market_features import Panel  # noqa: E402


def make_trades(sessions=45, stocks=12, seed=1, drift=0.001):
    rng = np.random.default_rng(seed)
    dates = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2026-01-01", periods=sessions)]
    rows = []
    for k in range(stocks):
        price = 50.0 + k
        for d in dates:
            old, price = price, round(price * (1 + rng.normal(drift * (k % 3 - 1), 0.015)), 2)
            vol = rng.integers(400_000, 900_000)
            rows.append([d, f"S{k:02d}", price, max(old, price) * 1.004, min(old, price) * 0.996, price, old, price - old, (price / old - 1) * 100, 900.0,
                         vol * price / 1e6, float(vol), "A", ["Bank", "Textile", "IT", "Cement"][k % 4], "PUBLIC", "test"])
    return pd.DataFrame(rows, columns=["DATE", "TRADING_CODE", "LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME", "CATEGORY", "SECTOR", "BOARD", "SOURCE"])


def make_news(*items):
    rows = [[d, f"psi-{i}", code, f"{code} Industries PLC.", "Price sensitive", "10:00", f"{code}: {title}", text, "x"] for i, (d, code, title, text) in enumerate(items)]
    return pd.DataFrame(rows, columns=["DATE", "NEWS_ID", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TIME", "TITLE", "NEWS", "SOURCE"])


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Synthetic data in an empty data folder, so stored market data never affects a test."""
    monkeypatch.setattr(eng.mv, "DATA_DIR", tmp_path)
    for name in ("FIGURES_CSV", "HOLDINGS_CSV", "FOREIGN_CSV", "CHECKED_CSV", "NAMES_CSV"):
        monkeypatch.setattr(cd, name, tmp_path / f"{name}.csv")
    monkeypatch.setattr(eng, "HISTORY_CSV", tmp_path / "recommendations.csv")
    monkeypatch.setattr(fa, "FUNDAMENTALS_CSV", tmp_path / "fundamentals.csv")
    monkeypatch.setattr(fa.load, "__defaults__", (tmp_path / "fundamentals.csv",))
    monkeypatch.setattr(da.regulatory, "load", lambda: (pd.DataFrame(columns=["DATE", "SOURCE", "KIND", "TITLE", "DETAILS", "URL", "NOTE"]), None, {}))
    trades = make_trades()
    dates = sorted(trades["DATE"].unique())
    index = pd.Series(5000 * np.cumprod(1 + np.full(260, 0.0005)), [f"{d:%Y-%m-%d}" for d in pd.bdate_range(end=dates[-1], periods=260)])
    monkeypatch.setattr(eng, "index_series", lambda: (index, dates))
    return trades, dates, tmp_path


def test_weights_make_100():
    assert sum(rules.WEIGHTS.values()) == 100


@pytest.mark.parametrize("price,limit", [(200, 10), (200.1, 8.75), (1000, 7.5), (1500, 6.25), (5000, 5), (6000, 3.75)])
def test_price_limits(price, limit):
    assert rules.price_limit(price) == limit


def test_rsi_matches_the_brief(world):
    trades, dates, _ = world
    quiet = (trades["TRADING_CODE"] == "S03") & trades["DATE"].isin(dates[5:9])  # days without a trade: DSE repeats the last close
    last = trades.loc[(trades["TRADING_CODE"] == "S03") & (trades["DATE"] == dates[4]), "CLOSEP"].iloc[0]
    trades.loc[quiet, ["TRADE", "VOLUME", "VALUE_MN"]] = 0
    trades.loc[quiet | ((trades["TRADING_CODE"] == "S03") & (trades["DATE"] == dates[9])), "YCP"] = last
    trades.loc[quiet, ["LTP", "CLOSEP"]] = last
    p = Panel(trades, pd.Series(1.0, dates), dates)
    for code in ("S00", "S03"):
        t = trades[(trades["TRADING_CODE"] == code) & (trades["TRADE"] > 0)]
        assert p.f["rsi"][code].iloc[-1] == pytest.approx(agent.wilder_rsi(t["CLOSEP"]), abs=0.01)


def test_no_look_ahead(world):
    """A past ranking must not change when later sessions are added."""
    trades, dates, _ = world
    cut = dates[34]
    news = make_news((dates[40], "S01", "Going concern", "Material Uncertainty Related to Going Concern"))
    full = eng.Engine(trades, news).rank(cut)
    part = eng.Engine(trades[trades["DATE"] <= cut], news[news["DATE"] <= cut]).rank(cut)
    assert [(r["code"], round(r["risk_adjusted"], 6), r["signal"]) for r in full["top"]] == [(r["code"], round(r["risk_adjusted"], 6), r["signal"]) for r in part["top"]]
    assert full["rows"]["S01"]["signal"] != "EXIT"


def test_restated_previous_close_adjusts_history(world):
    trades, dates, _ = world
    ex = dates[30]
    after = (trades["TRADING_CODE"] == "S00") & (trades["DATE"] >= ex)
    trades.loc[after, ["LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE"]] /= 2  # 1:1 bonus, with the previous close restated
    p = Panel(trades, pd.Series(1.0, dates), dates)
    assert abs(p.f["r1"].at[ex, "S00"]) < 8
    assert p.raw_close.at[dates[29], "S00"] > 1.8 * p.close.at[dates[29], "S00"]


def test_missing_session_is_not_a_corporate_action(world):
    trades, dates, _ = world
    gap = trades[trades["DATE"] != dates[20]]
    p = Panel(gap, pd.Series(1.0, dates), dates)
    assert p.missing == [dates[20]] and not p.adjusted.any()


@pytest.mark.parametrize("title,text,category,direction", [
    ("Suspension for Record Date", "Trading of the shares will remain suspended on record date.", "Record date and trading notice", 0),
    ("Basis for Qualified Opinion", "The auditor has given the Basis for Qualified Opinion paragraph.", "Qualified audit opinion", -1),
    ("Material Uncertainty Related to Going Concern & Emphasis of Matter", "x", "Going-concern warning", -1),
    ("Query Response", "there is no undisclosed price sensitive information", "Unexplained price move (DSE query)", -1),
    ("Category Change", "will be placed in 'B' category from existing 'A' category", "Category cut to B", -1),
    ("Category Change", "will be placed in 'A' category from existing 'B' category", "Category raised", 1),
    ("Lifting of Suspension & Resumption of Marine Cargo Insurance Business", "IDRA has lifted the suspension", "Business resumed", 1),
    ("BSEC consent to issue Subordinated Certificate", "adhere to the conditions imposed by BSEC. Subordinated bond", "Debt or preference issue", 0),
    ("Trade suspension of a sukuk", "Trade suspension of Beximco Green Sukuk", "Trading suspension", -1),
    ("Regarding venue of AGM", "Refer to earlier news regarding Dividend Declaration", "Meeting or company notice", 0),
    ("Penalty", "BSEC has imposed a fine of Tk 1 crore on the company", "Enforcement action", -1),
])
def test_classification(title, text, category, direction):
    got = da.classify(f"XYZ: {title}", text)
    assert got[:2] == (category, direction)


def test_stages_are_kept_apart():
    assert da.classify("X: y", "It is alleged that the price was influenced")[4] == "Allegation"
    assert da.classify("X: y", "BSEC formed an enquiry committee")[4] == "Investigation"
    assert da.classify("X: y", "BSEC imposed a penalty on the directors")[4] == "Final finding"


def test_figures_from_result_notices():
    annual = da.parse_figures("The Company has also reported EPS of Tk. (0.53), NAV per share of Tk. (10.17) and NOCFPS of Tk. 0.00 for the year ended June 30, 2023 "
                              "as against Tk. (54.57), Tk. (9.63) and Tk. (1.72) respectively for the year ended June 30, 2022.")
    assert (annual["EPS"], annual["EPS_PREV"], annual["NAV"], annual["NOCFPS_PREV"], annual["ANNUAL"]) == (-0.53, -54.57, -10.17, -1.72, True)
    quarter = da.parse_figures("(Q1 Un-audited): EPS was Tk. 0.55 for July-September 2026 as against Tk. 0.45 for July-September 2025; NOCFPS was Tk. 1.10 for July-September 2026 as against Tk. (0.20)")
    assert (quarter["EPS"], quarter["EPS_PREV"], quarter["NOCFPS_PREV"], quarter["ANNUAL"]) == (0.55, 0.45, -0.2, False)


def test_a_cure_cancels_the_cut():
    e = da.analyse(make_news(("2026-02-01", "S01", "Category Change", "placed in 'B' category from existing 'A' category"),
                             ("2026-02-05", "S01", "Category Change", "placed in 'A' category from existing 'B' category")))
    assert da.score_company(e, "2026-02-06")["governance_risk"] == 0


def accounts(tmp, codes, **change):
    row = {"AS_OF": "2025-12-31", "PUBLISHED": "2026-01-10", "EPS_TTM": 6, "EPS_PREV": 4, "NAV": 40, "NOCFPS": 8, "DPS": 3, "DEBT_EQUITY": 0.2, "SHARES_MN": 100,
           "FREE_FLOAT_PCT": 45, "SOURCE_URL": "https://example.com/accounts.pdf", **change}
    pd.DataFrame([{"TRADING_CODE": c, **row} for c in codes]).reindex(columns=fa.COLUMNS).to_csv(tmp / "fundamentals.csv", index=False)


def test_no_buy_without_accounts(world):
    trades, dates, _ = world
    result = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x"))).rank(dates[-1])
    assert result["top"] and all(r["signal"] == "WATCH" and r["coverage"] == 0.65 for r in result["top"])
    assert any("verified EPS" in x for x in result["top"][0]["unmet"])


def test_a_regulator_release_does_not_count_as_company_news(world, monkeypatch):
    """Before company news starts, disclosure and governance stay missing, even if BSEC named one company."""
    trades, dates, _ = world
    release = pd.DataFrame([[dates[20], "BSEC", "Press release", "S03 Industries PLC. was named", "", "https://example.com", ""]],
                           columns=["DATE", "SOURCE", "KIND", "TITLE", "DETAILS", "URL", "NOTE"])
    monkeypatch.setattr(da.regulatory, "load", lambda: (release, None, {}))
    engine = eng.Engine(trades, make_news((dates[30], "S03", "Notice", "x")))
    assert len(engine.events[engine.events["DATE"] == dates[20]]) == 1
    before, after = engine.rank(dates[25])["rows"]["S00"], engine.rank(dates[30])["rows"]["S00"]
    assert before["scores"]["disclosure"] is None and before["scores"]["governance"] is None and before["coverage"] == 0.4
    assert after["scores"]["disclosure"] is not None and after["coverage"] == 0.65


def test_a_release_on_several_companies_is_read_company_by_company(monkeypatch):
    """Wording taken from a real Commission meeting note."""
    note = ("1042nd Commission meeting. Decisions include: Runner Automobiles PLC may issue Tk 250 crore of preference shares; minimum block-market order raised; "
            "penalties over irregularities at Sonali Paper &amp; Board Mills and unpaid dividends at Aamra Technologies.")
    release = pd.DataFrame([["2026-12-08", "BSEC", "Press release", "x", "", "https://example.com", note]], columns=["DATE", "SOURCE", "KIND", "TITLE", "DETAILS", "URL", "NOTE"])
    monkeypatch.setattr(da.regulatory, "load", lambda: (release, None, {}))
    names = pd.DataFrame([["RUNNERAUTO", "Runner Automobiles PLC."], ["AAMRATECH", "aamra technologies limited"], ["SONALIPAPR", "Sonali Paper & Board Mills Ltd."]], columns=["TRADING_CODE", "COMPANY_NAME"])
    got = da.regulatory_mentions(names, "2026-12-30").set_index("TRADING_CODE")
    assert got.loc["RUNNERAUTO", "GOVERNANCE_POINTS"] == 0
    assert list(got.loc[["AAMRATECH", "SONALIPAPR"], "CATEGORY"]) == ["Enforcement action"] * 2 and "check the original" in got.loc["AAMRATECH", "IMPLICATION"]


def test_buy_is_possible_and_needs_a_source(world, monkeypatch):
    trades, dates, tmp = world
    monkeypatch.setattr(rules, "BUY_SCORE", 40)
    monkeypatch.setattr(rules, "BUY_MIN_TECHNICAL", 0)
    monkeypatch.setattr(rules, "BUY_MIN_REWARD_RISK", 0)
    monkeypatch.setattr(rules, "RSI_OVERBOUGHT", 101)
    news = make_news((dates[0], "S00", "Notice", "x"))
    codes = [f"S{k:02d}" for k in range(12)]
    accounts(tmp, codes)
    assert any(r["signal"] == "BUY" for r in eng.Engine(trades, news).rank(dates[-1])["top"])
    accounts(tmp, codes, SOURCE_URL="")
    assert not any(r["signal"] == "BUY" for r in eng.Engine(trades, news).rank(dates[-1])["top"])
    accounts(tmp, codes, PUBLISHED="2099-01-01")  # not yet published on the ranking date
    assert eng.Engine(trades, news).rank(dates[-1])["with_fundamentals"] == 0


def test_verified_event_means_exit_and_z_is_never_listed(world):
    trades, dates, _ = world
    trades.loc[trades["TRADING_CODE"] == "S05", "CATEGORY"] = "Z"
    result = eng.Engine(trades, make_news((dates[-3], "S04", "Inspection", "found the operation/production closed."))).rank(dates[-1])
    assert result["rows"]["S04"]["signal"] == "EXIT" and result["rows"]["S05"]["signal"] == "AVOID"
    assert not {"S04", "S05"} & {r["code"] for r in result["top"]}


def test_sector_cap_and_short_history(world):
    trades, dates, _ = world
    trades["SECTOR"] = "Bank"
    news = make_news((dates[0], "S00", "Notice", "x"))
    assert len(eng.Engine(trades, news).rank(dates[-1])["top"]) == rules.MAX_PER_SECTOR
    short = eng.Engine(trades[trades["DATE"] <= dates[9]], news).rank(dates[9])
    assert short["top"] == [] and any("history" in k for k in short["excluded"])


def test_unexplained_run_is_avoided(world):
    trades, dates, _ = world
    m = (trades["TRADING_CODE"] == "S02") & trades["DATE"].isin(dates[-6:])
    trades.loc[m, ["LTP", "HIGH", "LOW", "CLOSEP"]] = trades.loc[m, ["LTP", "HIGH", "LOW", "CLOSEP"]].mul([1.09 ** i for i in range(1, 7)], axis=0)
    trades["YCP"] = trades.groupby("TRADING_CODE")["CLOSEP"].shift().fillna(trades["YCP"])
    r = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x"))).rank(dates[-1])["rows"]["S02"]
    assert r["signal"] == "AVOID" and "no verified disclosure" in r["unmet"][0]


def test_first_record_is_kept_and_stop_triggers_exit(world):
    trades, dates, _ = world
    news = make_news((dates[0], "S00", "Notice", "x"))
    result = eng.Engine(trades, news).rank(dates[-1])
    eng.save_history(result)
    first = eng.HISTORY_CSV.read_text()
    result["top"][0]["signal"] = "BUY"
    eng.save_history(result)
    assert eng.HISTORY_CSV.read_text() == first
    held = pd.DataFrame([[dates[-2], 1, "S00", "BUY", 80, 75, 60, 9999.0, 99, 1, "1.0", ""]], columns=eng.HISTORY_COLS)
    assert eng.Engine(trades, news, history=held).rank(dates[-1])["rows"]["S00"]["signal"] == "EXIT"


def test_position_size_respects_the_risk_limit():
    p = eng.risk_plan({"close": 100.0, "atr": 3.0, "resistance": 99.0, "turnover20": 500.0})
    assert p["stop"] == pytest.approx(94) and p["target"] == pytest.approx(112)
    assert p["shares"] * 100 <= rules.EXAMPLE_PORTFOLIO_TK * rules.MAX_POSITION
    assert p["shares"] * 6 <= rules.EXAMPLE_PORTFOLIO_TK * rules.RISK_PER_TRADE + 1e-6


def test_backtest_enters_the_next_day(world):
    trades, dates, _ = world
    engine = eng.Engine(trades, make_news((dates[0], "S00", "Notice", "x")))
    c = engine.panel.close["S00"]
    assert engine.panel.forward(5)["S00"].iloc[10] == pytest.approx((c.iloc[16] / c.iloc[11] - 1) * 100)
    out = backtesting_engine.run(engine, 5)
    assert out["ranking_days"] == 45 - 14 - 6 and out["average_net_pct"] < out["average_return_pct"] and not out["enough_evidence"] and out["sharpe"] is None


def test_folds_leave_a_gap():
    dates = [str(i) for i in range(200)]
    for train, cal, test in pe.folds(dates, 5, 60, 5):
        assert int(cal[0]) - int(train[-1]) > 5 and int(test[0]) - int(cal[-1]) > 5


@pytest.mark.parametrize("drift,seed", [(0, 3), (0, 4), (0.004, 3)])
def test_forecasts_are_published_only_when_there_is_something_to_find(world, drift, seed):
    """The key safeguard: random prices never give a probability, while a real, strong pattern is found."""
    pytest.importorskip("sklearn")
    trades = make_trades(sessions=150, stocks=25, seed=seed, drift=drift)
    dates = sorted(trades["DATE"].unique())
    panel = Panel(trades, trades.groupby("DATE")["CLOSEP"].mean(), dates)
    out = pe.evaluate(pe.dataset(panel, 5), 5, len(dates))
    print(out["publish"], {k: {m: (v["auc"], v.get("ece")) for m, v in t["models"].items()} if "models" in t else t for k, t in out["targets"].items()})
    assert set(out["targets"]) == {"rise", "beat DSEX"} and out["explanation"]
    assert bool(out["publish"]) == bool(drift)


def test_signals_are_off_in_public_places(monkeypatch):
    monkeypatch.delenv("STOCK_SIGNALS", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert not rules.signals_enabled() and agent.active_tools() == agent.TOOLS
    monkeypatch.setenv("STOCK_SIGNALS", "on")
    assert rules.signals_enabled() and len(agent.active_tools()) == 3
    monkeypatch.delenv("GITHUB_ACTIONS")
    monkeypatch.delenv("STOCK_SIGNALS")
    assert rules.signals_enabled()
