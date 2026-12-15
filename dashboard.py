"""
dashboard.py - Streamlit dashboard for the DSE daily AI analysis agent.

Run locally:
    streamlit run dashboard.py
"""

from __future__ import annotations

from datetime import datetime, time as dtime
from pathlib import Path

import pandas as pd
import pytz
import streamlit as st

DHAKA_TZ = pytz.timezone("Asia/Dhaka")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRADES_CSV = DATA_DIR / "dse_daily_trades.csv"
NEWS_CSV = DATA_DIR / "dse_daily_news.csv"
LATEST_BRIEF = DATA_DIR / "latest_brief.md"

NUMERIC_COLS = ["LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]

st.set_page_config(page_title="DSE AI Market Dashboard", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Data access (cached, invalidated when the CSV changes on disk)
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_trades(_mtime_key: float) -> pd.DataFrame:
    if not TRADES_CSV.exists() or TRADES_CSV.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(TRADES_CSV, dtype={"DATE": str, "TRADING_CODE": str}, keep_default_na=False)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["DATE_DT"] = pd.to_datetime(df["DATE"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_news(_mtime_key: float) -> pd.DataFrame:
    if not NEWS_CSV.exists() or NEWS_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=["DATE", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TIME", "TITLE", "NEWS"])
    return pd.read_csv(NEWS_CSV, dtype=str, keep_default_na=False)


def read_brief(date: str) -> tuple[str | None, str]:
    archived = DATA_DIR / f"brief_{date}.md"
    if archived.exists():
        return archived.read_text(encoding="utf-8"), archived.name
    if LATEST_BRIEF.exists():
        return LATEST_BRIEF.read_text(encoding="utf-8"), LATEST_BRIEF.name
    return None, ""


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

st.title("📈 Dhaka Stock Exchange - AI Daily Market Dashboard")

if trades.empty:
    st.warning("No trade data yet. Run `python scraper.py` (and then `python agent.py`) to populate `data/`.")
    st.stop()

dates = sorted(trades["DATE"].dropna().unique(), reverse=True)
latest_date = dates[0]

with st.sidebar:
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

# Previous session for KPI deltas
prev_dates = [d for d in dates if d < selected_str]
prev_day = trades[trades["DATE"] == prev_dates[0]] if prev_dates else pd.DataFrame()

turnover = float(day["VALUE_MN"].sum())
advancers = int((traded["CHANGE"] > 0).sum())
decliners = int((traded["CHANGE"] < 0).sum())
total_trades = int(day["TRADE"].sum())

if not prev_day.empty:
    p_traded = prev_day[prev_day["TRADE"] > 0]
    d_turnover = f"{turnover - float(prev_day['VALUE_MN'].sum()):,.2f}"
    d_adv = int(advancers - (p_traded["CHANGE"] > 0).sum())
    d_dec = int(decliners - (p_traded["CHANGE"] < 0).sum())
    d_trades = f"{total_trades - int(prev_day['TRADE'].sum()):,}"
else:
    d_turnover = d_adv = d_dec = d_trades = None

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Turnover (BDT Mn)", f"{turnover:,.2f}", d_turnover)
k2.metric("Advancers", f"{advancers}", d_adv)
k3.metric("Decliners", f"{decliners}", d_dec, delta_color="inverse")
k4.metric("Total Trades", f"{total_trades:,}", d_trades)
st.caption(f"Showing {selected_str} · {len(traded)} of {len(day)} securities traded · "
           f"unchanged: {int((traded['CHANGE'] == 0).sum())}")

tab1, tab2, tab3 = st.tabs([
    "🧠 AI Daily Market Brief",
    "🔍 Stock Drill-Down & Technicals",
    "📰 Corporate News & Disclosures",
])

# --------------------------------------------------------------------------- #
# Tab 1 - AI brief + turnover leaders + CSV download
# --------------------------------------------------------------------------- #
with tab1:
    left, right = st.columns([3, 2], gap="large")
    with left:
        brief, brief_name = read_brief(selected_str)
        if brief:
            if brief_name == LATEST_BRIEF.name and selected_str != latest_date:
                st.info(f"No archived brief for {selected_str}; showing the latest brief.")
            st.markdown(brief)
        else:
            st.info("No AI brief yet. Run `python agent.py` to generate one.")
    with right:
        st.subheader("Top 10 Turnover Leaders")
        top10 = (day.sort_values("VALUE_MN", ascending=False)
                 .head(10)[["TRADING_CODE", "CLOSEP", "PCT_CHANGE", "VALUE_MN", "VOLUME", "TRADE"]]
                 .reset_index(drop=True))
        top10.index = top10.index + 1
        st.dataframe(
            top10,
            width="stretch",
            column_config={
                "TRADING_CODE": "Code",
                "CLOSEP": st.column_config.NumberColumn("Close", format="%.2f"),
                "PCT_CHANGE": st.column_config.NumberColumn("% Chg", format="%.2f%%"),
                "VALUE_MN": st.column_config.NumberColumn("Value (Mn)", format="%.2f"),
                "VOLUME": st.column_config.NumberColumn("Volume", format="%d"),
                "TRADE": st.column_config.NumberColumn("Trades", format="%d"),
            },
        )
        if turnover:
            share = float(top10["VALUE_MN"].sum()) / turnover * 100
            st.caption(f"Top 10 names = {share:.1f}% of the day's turnover.")
        export_cols = [c for c in day.columns if c != "DATE_DT"]
        st.download_button(
            "⬇️ Download Daily CSV",
            data=day[export_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"dse_trades_{selected_str}.csv",
            mime="text/csv",
            width="stretch",
        )

# --------------------------------------------------------------------------- #
# Tab 2 - Stock drill-down
# --------------------------------------------------------------------------- #
with tab2:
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
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Close", f"{last['CLOSEP']:,.2f}", f"{last['PCT_CHANGE']:.2f}%")
        m2.metric("LTP", f"{last['LTP']:,.2f}")
        m3.metric("Day Range", f"{last['LOW']:,.2f} - {last['HIGH']:,.2f}")
        m4.metric("Volume", f"{int(last['VOLUME']):,}")
        m5.metric("Value (BDT Mn)", f"{last['VALUE_MN']:,.2f}")

        chart_df = hist.set_index("DATE_DT")
        st.subheader(f"{code} - Closing Price")
        st.line_chart(chart_df[["CLOSEP"]].rename(columns={"CLOSEP": "Close"}), height=300)
        st.subheader(f"{code} - Volume")
        st.bar_chart(chart_df[["VOLUME"]].rename(columns={"VOLUME": "Volume"}), height=220)

        if len(hist) < 2:
            st.caption("Only one session stored so far - charts fill in as daily runs accumulate.")

        st.subheader("Recent Daily Trade Metrics")
        cols = ["DATE", "LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]
        st.dataframe(hist.sort_values("DATE", ascending=False)[cols].head(20),
                     width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 3 - News & disclosures
# --------------------------------------------------------------------------- #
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

st.caption("Data: Dhaka Stock Exchange (dse.com.bd). AI commentary is generated by Claude from that data "
           "and is not investment advice.")
