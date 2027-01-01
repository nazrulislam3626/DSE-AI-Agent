"""
dashboard.py - Streamlit dashboard for the DSE daily AI analysis agent.

Run locally:
    streamlit run dashboard.py
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from datetime import datetime, time as dtime
from pathlib import Path

import altair as alt
import pandas as pd
import pytz
import streamlit as st

import scraper
import regulatory
import investment_rules
import market_features
import company_data
import market_period
import market_view
import infographic
import disclosure_analyzer
import fundamental_analyzer
import stock_scoring_engine
import backtesting_engine
import prediction_engine
import share_infographic
import investment_dashboard

DHAKA_TZ = pytz.timezone("Asia/Dhaka")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRADES_CSV = DATA_DIR / "dse_daily_trades.csv"
NEWS_CSV = DATA_DIR / "dse_daily_news.csv"

NUMERIC_COLS = ["LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]

st.set_page_config(page_title="DSE daily market", page_icon="📈", layout="wide")


# After an update, Streamlit Cloud can run the new dashboard.py while the modules it imports are still the
# old ones in memory. So reload them, once per change on disk, each after the modules that it imports.
@st.cache_resource(show_spinner=False)
def reload_modules(versions: tuple[int, ...]) -> None:
    for module in MODULES:
        sys.modules[module.__name__] = module  # Streamlit may have dropped it, and reload() needs it there
        importlib.reload(module)


MODULES = (scraper, regulatory, investment_rules, market_features, company_data, market_period, market_view, infographic, disclosure_analyzer, fundamental_analyzer,
           stock_scoring_engine, backtesting_engine, prediction_engine, share_infographic, investment_dashboard)
reload_modules(tuple(Path(module.__file__).stat().st_mtime_ns for module in MODULES))


# --------------------------------------------------------------------------- #
# Data access (cached, invalidated when the CSV changes on disk). The mtime_key
# argument must not start with an underscore: Streamlit leaves those out of the cache key.
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_trades(mtime_key: float) -> pd.DataFrame:
    if not TRADES_CSV.exists() or TRADES_CSV.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(TRADES_CSV, dtype={"DATE": str, "TRADING_CODE": str}, keep_default_na=False)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["DATE_DT"] = pd.to_datetime(df["DATE"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_news(mtime_key: float) -> pd.DataFrame:
    if not NEWS_CSV.exists() or NEWS_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=["DATE", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TIME", "TITLE", "NEWS"])
    return pd.read_csv(NEWS_CSV, dtype=str, keep_default_na=False)


ENGINE_FILES = ("dse_daily_trades.csv", "dse_daily_news.csv", "dse_market_daily.csv", "dse_index_history.csv", "regulatory_updates.csv",
                "fundamentals.csv", "company_figures.csv", "shareholding.csv", "foreign_trades.csv", "recommendations.csv", "dse_trades_history.csv", "dse_news_history.csv")


@st.cache_resource(show_spinner="Analysing all shares…", max_entries=2)
def load_engine(mtimes: tuple[float, ...]) -> stock_scoring_engine.Engine:
    return stock_scoring_engine.Engine(load_trades(mtimes[0]).drop(columns="DATE_DT"), load_news(mtimes[1]))


@st.cache_resource(show_spinner="Ranking shares…", max_entries=6)
def load_ranking(mtimes: tuple[float, ...], date: str) -> dict:
    engine = load_engine(mtimes)
    result = engine.rank(date)
    investment_dashboard.names(result, engine.news)
    return result


def read_brief(date: str) -> str | None:
    path = DATA_DIR / f"brief_{date}.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


def market_status(latest_date: str) -> tuple[str, str]:
    """Approximate DSE status from the Dhaka clock (Sun-Thu, 10:00-14:00)."""
    now = datetime.now(DHAKA_TZ)
    is_weekday = now.weekday() not in (4, 5)  # Friday / Saturday closed
    in_hours = dtime(10, 0) <= now.time() <= dtime(14, 30)
    today = now.strftime("%Y-%m-%d")
    if not is_weekday:
        return "🔴 Closed (weekend)", now.strftime("%A, %d %b %Y %H:%M")
    if in_hours:
        return "🟢 Trading hours", now.strftime("%A, %d %b %Y %H:%M")
    if latest_date == today:
        return "🟡 Closed - today's data loaded", now.strftime("%A, %d %b %Y %H:%M")
    if now.time() < dtime(10, 0):
        return "🟡 Pre-open", now.strftime("%A, %d %b %Y %H:%M")
    return "🔴 Closed - no data for today (holiday?)", now.strftime("%A, %d %b %Y %H:%M")


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
trades = load_trades(_mtime(TRADES_CSV))
news = load_news(_mtime(NEWS_CSV))

st.html(market_view.CSS)

if trades.empty:
    st.warning("No trade data yet. Run `python scraper.py` (and then `python agent.py`) to populate `data/`.")
    st.stop()

dates = sorted(trades["DATE"].dropna().unique(), reverse=True)
latest_date = dates[0]

PAGES = ["Market overview", "Top 10 opportunities", "Company deep-dive", "Disclosures and regulation", "Predictive analytics", "Investment report"]
with st.sidebar:
    page = st.radio("Page", PAGES)
    st.divider()
    st.header("Controls")
    date_options = [datetime.strptime(d, "%Y-%m-%d").date() for d in dates]
    selected = st.date_input(
        "Trading date",
        value=date_options[0],
        min_value=min(date_options),
        max_value=max(date_options),
        help="Defaults to the latest trading date in the dataset.",
    )
    selected_str = selected.strftime("%Y-%m-%d")
    if selected_str not in dates:
        earlier = [d for d in dates if d <= selected_str]
        fallback = earlier[0] if earlier else latest_date
        st.info(f"No trading on {selected_str}; showing {fallback}.")
        selected_str = fallback

    st.divider()
    st.subheader("Market status")
    status, clock = market_status(latest_date)
    st.markdown(f"**{status}**")
    st.caption(f"Dhaka time: {clock}")
    st.caption(f"Latest data: {latest_date} · {len(dates)} trading day(s) stored")

day = trades[trades["DATE"] == selected_str].copy()
traded = day[day["TRADE"] > 0]

mtimes = tuple(_mtime(DATA_DIR / name) for name in ENGINE_FILES)
signals_on = investment_rules.signals_enabled()

# --------------------------------------------------------------------------- #
# Market overview
# --------------------------------------------------------------------------- #
if page == "Market overview":
    regime = market_features.market_regime(load_engine(mtimes).index, selected_str)
    period = st.segmented_control("Period", list(market_period.PERIODS), default="daily", format_func=lambda k: market_period.PERIODS[k][0],
                                  help="Applies to all three tabs. Each period ends on the trading date chosen on the left.") or "daily"
    prices = trades.drop(columns="DATE_DT")
    view = market_view.build_view(prices, news, selected_str, period)
    st.caption(f"Market trend: **{regime['name']}**. {regime['why']}.")
    tab1, tab_sectors, tab_info = st.tabs(["Commentary", "Sector flows", "Infographic"])
    with tab1:
        st.html(market_view.svg_to_images(market_view.commentary_html(view, read_brief(selected_str))))
        export_cols = [c for c in day.columns if c != "DATE_DT"]
        c1, c2 = st.columns(2)
        c1.download_button("Download these figures (CSV)", data=market_view.figures_csv(view).encode("utf-8-sig"),
                           file_name=f"dse_market_{selected_str}_{period}.csv", mime="text/csv", width="stretch")
        c2.download_button("Download the day's prices (CSV)", data=day[export_cols].to_csv(index=False).encode("utf-8"),
                           file_name=f"dse_trades_{selected_str}.csv", mime="text/csv", width="stretch")

    with tab_sectors:
        st.html(market_view.svg_to_images(market_view.sectors_html(view)))

    with tab_info:
        report = infographic.build(prices, news, selected_str, read_brief(selected_str), period)
        pages = st.selectbox("Version", list(infographic.PAGES), format_func=infographic.PAGES.get,
                             help="Applies to the preview and to the PDF, Word and PNG downloads.")
        if infographic.find_browser() is None:
            st.warning("Downloads need Microsoft Edge, Google Chrome or Chromium on the computer that runs this dashboard.")
        else:
            for column, (kind, label) in zip(st.columns(3), (("pdf", "PDF"), ("docx", "Word"), ("png", "PNG image"))):
                missing = kind == "docx" and importlib.util.find_spec("docx") is None
                # The file is made when the button is clicked, which takes a few seconds.
                column.download_button(f"Download {label}", data=lambda k=kind, n=pages: infographic.MAKERS[k](report, n),
                                       file_name=infographic.file_name(selected_str, kind, pages, period), mime=infographic.FORMATS[kind],
                                       on_click="ignore", width="stretch", disabled=missing,
                                       help="Install python-docx to use this." if missing else None)
        st.html(infographic.CSS + market_view.svg_to_images(infographic.report_html(report, pages)))

# --------------------------------------------------------------------------- #
# Top 10 opportunities
# --------------------------------------------------------------------------- #
if page == "Top 10 opportunities":
    if signals_on:
        investment_dashboard.page_top(st, load_ranking(mtimes, selected_str), prediction_engine.load_validation() if selected_str == latest_date else {},
                                      load_engine(mtimes).panel)
    else:
        st.info(investment_dashboard.OFF_TEXT)

# --------------------------------------------------------------------------- #
# Company deep-dive
# --------------------------------------------------------------------------- #
if page == "Company deep-dive":
    codes = sorted(day["TRADING_CODE"].unique())
    default_code = (day.sort_values("VALUE_MN", ascending=False)["TRADING_CODE"].iloc[0]
                    if not day.empty else codes[0])
    c1, c2 = st.columns([2, 1])
    code = c1.selectbox("Ticker", codes, index=codes.index(default_code))
    lookback = c2.slider("Sessions to show", min_value=5, max_value=250, value=60, step=5)

    hist = (trades[(trades["TRADING_CODE"] == code) & (trades["DATE"] <= selected_str)]
            .sort_values("DATE_DT").tail(lookback))
    if hist.empty:
        st.info("No history for this ticker.")
    else:
        last = hist.iloc[-1]
        m1, m2, m3, m4, m5 = st.columns([1, 1, 1.6, 1.2, 1])
        m1.metric("Close", f"{last['CLOSEP']:,.2f}", f"{last['PCT_CHANGE']:.2f}%")
        m2.metric("LTP", f"{last['LTP']:,.2f}")
        m3.metric("Day Range", f"{last['LOW']:,.2f} - {last['HIGH']:,.2f}")
        m4.metric("Volume", f"{int(last['VOLUME']):,}")
        m5.metric("Value (BDT Mn)", f"{last['VALUE_MN']:,.2f}")

        x = alt.X("DATE_DT:T", title=None, axis=alt.Axis(format="%d %b", grid=False, labelOverlap=True))
        tips = [alt.Tooltip("DATE_DT:T", title="Date", format="%d %b %Y"), alt.Tooltip("CLOSEP:Q", title="Close", format=",.2f"),
                alt.Tooltip("PCT_CHANGE:Q", title="% change", format="+.2f"), alt.Tooltip("VOLUME:Q", title="Volume", format=",.0f")]
        base = alt.Chart(hist).encode(x=x, tooltip=tips)
        investment_dashboard.technical_charts(st, load_engine(mtimes).panel, code, selected_str, lookback)
        st.subheader(f"{code} volume")
        st.altair_chart(base.mark_bar(color="#9db7ec", size=max(3, min(20, 600 // len(hist)))).encode(
            y=alt.Y("VOLUME:Q", title=None, axis=alt.Axis(format="~s"))).properties(height=200), width="stretch")

        if len(hist) < 2:
            st.caption("Only one session stored so far - charts fill in as daily runs accumulate.")

        st.subheader("Recent Daily Trade Metrics")
        cols = ["DATE", "LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]
        st.dataframe(hist.sort_values("DATE", ascending=False)[cols].head(20),
                     width="stretch", hide_index=True)
    investment_dashboard.page_deep(st, load_ranking(mtimes, selected_str), prediction_engine.load_validation() if selected_str == latest_date else {},
                                   load_engine(mtimes).panel, code)

# --------------------------------------------------------------------------- #
# Disclosures and regulation
# --------------------------------------------------------------------------- #
if page == "Disclosures and regulation":
    tab_alerts, tab3, tab_reg = st.tabs(["Alerts and impact", "Company news", "Regulatory updates"])
    with tab_alerts:
        investment_dashboard.page_monitor(st, load_engine(mtimes), selected_str)
    with tab3:
        day_news = news[news["DATE"] == selected_str].copy() if not news.empty else news
        if day_news.empty:
            st.info(f"No disclosures stored for {selected_str}.")
        else:
            f1, f2, f3 = st.columns([2, 1, 1])
            query = f1.text_input("Search title, text or company", placeholder="e.g. dividend, EPS, board meeting")
            types = sorted(t for t in day_news["NEWS_TYPE"].unique() if t)
            type_sel = f2.multiselect("Type", types, default=types)
            code_opts = sorted(c for c in day_news["TRADING_CODE"].unique() if c)
            code_sel = f3.multiselect("Trading code", code_opts)

            filtered = day_news
            if type_sel:
                filtered = filtered[filtered["NEWS_TYPE"].isin(type_sel)]
            if code_sel:
                filtered = filtered[filtered["TRADING_CODE"].isin(code_sel)]
            if query:
                q = query.lower()
                mask = (filtered["TITLE"].str.lower().str.contains(q, regex=False)
                        | filtered["NEWS"].str.lower().str.contains(q, regex=False)
                        | filtered["COMPANY_NAME"].str.lower().str.contains(q, regex=False)
                        | filtered["TRADING_CODE"].str.lower().str.contains(q, regex=False))
                filtered = filtered[mask]

            st.caption(f"{len(filtered)} of {len(day_news)} disclosures")
            st.dataframe(
                filtered.sort_values("TIME", ascending=False)[
                    ["TIME", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TITLE", "NEWS"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "TIME": "Time",
                    "TRADING_CODE": "Code",
                    "COMPANY_NAME": "Company",
                    "NEWS_TYPE": "Type",
                    "TITLE": st.column_config.TextColumn("Title", width="medium"),
                    "NEWS": st.column_config.TextColumn("Details", width="large"),
                },
            )

    with tab_reg:
        reg_date = datetime.now(DHAKA_TZ).strftime("%Y-%m-%d") if selected_str == latest_date else selected_str
        st.html(market_view.regulatory_html(reg_date))
        updates, offers, _ = regulatory.load()
        link = st.column_config.LinkColumn("Document", display_text="Open")
        st.subheader("Search all updates")
        r1, r2, r3 = st.columns([2, 1, 1])
        reg_query = r1.text_input("Search title or summary", placeholder="e.g. margin, IPO, dividend")
        kind_sel = r2.multiselect("Kind", sorted(updates["KIND"].unique()))
        source_sel = r3.multiselect("Source", sorted(updates["SOURCE"].unique()))
        found = updates[updates["DATE"] <= reg_date].assign(SUMMARY=updates["NOTE"].where(updates["NOTE"] != "", updates["DETAILS"]))
        if kind_sel:
            found = found[found["KIND"].isin(kind_sel)]
        if source_sel:
            found = found[found["SOURCE"].isin(source_sel)]
        if reg_query:
            found = found[(found["TITLE"] + " " + found["SUMMARY"]).str.contains(reg_query, case=False, regex=False)]
        st.caption(f"{len(found):,} updates")
        st.dataframe(found[["DATE", "SOURCE", "KIND", "TITLE", "SUMMARY", "URL"]], width="stretch", hide_index=True, column_config={
            "DATE": "Date", "SOURCE": "Source", "KIND": "Kind", "TITLE": st.column_config.TextColumn("Title", width="large"),
            "SUMMARY": st.column_config.TextColumn("Summary", width="large"), "URL": link})
        st.subheader("All IPOs, QIOs, repeat offers and rights issues")
        st.dataframe(offers[offers["DATE"] <= reg_date].assign(AMOUNT_CRORE=pd.to_numeric(offers["AMOUNT_CRORE"], errors="coerce")),
                     width="stretch", hide_index=True, column_config={
            "DATE": "Consent", "TYPE": "Type", "COMPANY": "Company", "OPEN": "Opens", "CLOSE": "Closes",
            "AMOUNT_CRORE": st.column_config.NumberColumn("Tk crore", format="%.2f"), "URL": link})

# --------------------------------------------------------------------------- #
# Predictive analytics
# --------------------------------------------------------------------------- #
if page == "Predictive analytics":
    if signals_on:
        investment_dashboard.page_predictive(st, prediction_engine.load_validation(), investment_dashboard.load_backtest())
    else:
        st.info(investment_dashboard.OFF_TEXT)

# --------------------------------------------------------------------------- #
# Investment report
# --------------------------------------------------------------------------- #
if page == "Investment report":
    if signals_on:
        investment_dashboard.page_report(st, load_ranking(mtimes, selected_str), prediction_engine.load_validation() if selected_str == latest_date else {},
                                         load_engine(mtimes))
    else:
        st.info(investment_dashboard.OFF_TEXT)

st.caption("Data: Dhaka Stock Exchange (dse.com.bd) and BSEC (sec.gov.bd). AI commentary is generated by an AI model from that data "
           "and is not investment advice.")
