"""
agent.py - Agentic DSE daily market analyst powered by Anthropic Claude.

Pipeline
  1. Load data/dse_daily_trades.csv and pre-compute deterministic market metrics
     in Python (turnover, breadth, top gainers/losers/turnover leaders, liquidity
     concentration, circuit-breaker proximity).
  2. Hand those metrics to Claude together with two tools, and let Claude
     investigate top movers in an agentic tool-use loop:
        - get_stock_technical_history(trading_code, days=14)
        - get_corporate_news(trading_code)
  3. Save Claude's Markdown report to data/latest_brief.md and an archived copy
     data/brief_YYYY-MM-DD.md.

Environment
  ANTHROPIC_API_KEY   required (loaded from .env locally, from GitHub Secrets in CI)
  ANTHROPIC_MODEL     optional, default "claude-sonnet-5-5"
  ANTHROPIC_EFFORT    optional: low | medium | high | xhigh | max
  ANTHROPIC_FALLBACKS optional, default "on": server-side refusal fallback

Usage
  python agent.py                  # analyse the latest trading date in the CSV
  python agent.py --date 2026-11-26
  python agent.py --force          # regenerate even if that day's brief exists
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic
import numpy as np
import pandas as pd
import pytz
from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DHAKA_TZ = pytz.timezone("Asia/Dhaka")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRADES_CSV = DATA_DIR / "dse_daily_trades.csv"
NEWS_CSV = DATA_DIR / "dse_daily_news.csv"
LATEST_BRIEF = DATA_DIR / "latest_brief.md"

load_dotenv(BASE_DIR / ".env")

# Claude Sonnet 4 (claude-sonnet-4-20250514) was retired on 2026-06-15, so the
# default is the current Sonnet. Override with ANTHROPIC_MODEL if needed.
DEFAULT_MODEL = "claude-sonnet-5-5"
MODEL = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
EFFORT = os.getenv("ANTHROPIC_EFFORT", "").strip().lower()
USE_FALLBACKS = os.getenv("ANTHROPIC_FALLBACKS", "on").strip().lower() not in {"0", "off", "false", "no"}
# Models that accept the server-side refusal fallback (fallbacks="default").
FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

MAX_TOKENS = 16000
MAX_AGENT_TURNS = 20
RSI_PERIOD = 14
CIRCUIT_PROXIMITY_PCT = 9.5  # flag moves within ~0.5pp of DSE's common 10% band

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | agent | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("agent")

SYSTEM_PROMPT = """You are a senior institutional equity analyst covering the Dhaka Stock Exchange (DSE), writing the end-of-day market brief for portfolio managers.

Grounding rules (strict):
- Every number in your report must come verbatim (or by simple arithmetic you show) from the MARKET_SUMMARY JSON in the user message or from tool outputs. Never use outside knowledge for prices, volumes, EPS, dividends, dates or index levels.
- If data is missing or a tool returns an error or insufficient history, say so plainly instead of estimating.
- Do not invent index levels (DSEX/DS30) or foreign-flow figures; they are not in the data.
- Attribute a move to news only when get_corporate_news returns a relevant item; otherwise describe the move as having no disclosed catalyst in the dataset.

Investigation:
- Before writing, use get_stock_technical_history on the most important movers (at least the top 3 gainers, top 3 losers and top 3 turnover leaders; more if useful) and get_corporate_news on the same names.
- You may call several tools in one turn.

DSE context to apply when the data supports it:
- Liquidity concentration: comment on the share of turnover taken by the top names.
- Circuit-breaker dynamics: DSE applies daily price bands (commonly about 10% for most price ranges); moves near the band (see near_circuit lists) can indicate locked or one-sided trading. Only discuss this if the data shows such moves.
- Note thin trading (low trade counts) and Z-category or speculative names where the data shows category.
- RSI above 70 or below 30 and volume ratios far above 1.0 are worth flagging.

Output: a clean, well-structured Markdown report with these sections:
# DSE Daily Market Brief - <date>
## Executive Summary  (3-5 bullet points)
## Market Breadth & Turnover
## Top Gainers  (Markdown table, then commentary)
## Top Losers  (Markdown table, then commentary)
## Turnover Leaders & Liquidity Concentration
## Stock Deep-Dives  (one short subsection per investigated stock: technicals + news)
## Corporate Actions & Disclosures
## Risks & What to Watch Next Session
End with a one-line disclaimer that this is data-driven commentary, not investment advice.
Return only the report Markdown, with no preamble."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_stock_technical_history",
        "description": (
            "Return technical indicators and recent history for one DSE security from the local "
            "trade database: 14-day RSI (Wilder) on closing prices, period high/low over the "
            "last `days` trading sessions, latest volume versus the average volume of the prior "
            "`days` sessions, and the last 5 trading days of OHLC/close/volume/value data. Use it "
            "to judge momentum, overbought/oversold conditions and abnormal volume."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "trading_code": {
                    "type": "string",
                    "description": "DSE trading code, e.g. 'GP', 'BATBC', 'SQURPHARMA'.",
                },
                "days": {
                    "type": "integer",
                    "description": "Look-back window in trading sessions (default 14).",
                    "minimum": 2,
                    "maximum": 250,
                },
            },
            "required": ["trading_code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_corporate_news",
        "description": (
            "Return recent corporate announcements for one DSE security from the local news "
            "database: price-sensitive information, EPS/quarterly results, board meeting "
            "schedules, dividend declarations, AGM/record dates and regulatory notices. Each item "
            "carries its filing date, time, type, title and full text, plus tags for EPS, "
            "dividend and board-meeting content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "trading_code": {
                    "type": "string",
                    "description": "DSE trading code, e.g. 'GP'.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of items, newest first (default 10).",
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": ["trading_code"],
            "additionalProperties": False,
        },
    },
]


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
NUMERIC_COLS = ["LTP", "HIGH", "LOW", "CLOSEP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VALUE_MN", "VOLUME"]


def load_trades() -> pd.DataFrame:
    if not TRADES_CSV.exists() or TRADES_CSV.stat().st_size == 0:
        raise FileNotFoundError(f"{TRADES_CSV} not found or empty - run scraper.py first.")
    df = pd.read_csv(TRADES_CSV, dtype={"DATE": str, "TRADING_CODE": str}, keep_default_na=False)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in ("CATEGORY", "SECTOR", "BOARD"):
        if col not in df.columns:
            df[col] = ""
    df["TRADING_CODE"] = df["TRADING_CODE"].str.strip().str.upper()
    return df.sort_values(["DATE", "TRADING_CODE"]).reset_index(drop=True)


def load_news() -> pd.DataFrame:
    cols = ["DATE", "NEWS_ID", "TRADING_CODE", "COMPANY_NAME", "NEWS_TYPE", "TIME", "TITLE", "NEWS", "SOURCE"]
    if not NEWS_CSV.exists() or NEWS_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(NEWS_CSV, dtype=str, keep_default_na=False)
    df["TRADING_CODE"] = df["TRADING_CODE"].str.strip().str.upper()
    return df


def _round(x: Any, nd: int = 2) -> Any:
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    return [{c: _round(v) for c, v in row.items()} for row in df[cols].to_dict(orient="records")]


# --------------------------------------------------------------------------- #
# Deterministic market summary
# --------------------------------------------------------------------------- #
def compute_market_summary(trades: pd.DataFrame, date: str) -> dict[str, Any]:
    day = trades[trades["DATE"] == date].copy()
    if day.empty:
        raise ValueError(f"No trade rows for {date}.")
    traded = day[day["TRADE"] > 0]

    advancers = int((traded["CHANGE"] > 0).sum())
    decliners = int((traded["CHANGE"] < 0).sum())
    unchanged = int((traded["CHANGE"] == 0).sum())
    total_turnover = float(day["VALUE_MN"].sum())

    cols = ["TRADING_CODE", "CATEGORY", "SECTOR", "LTP", "YCP", "CHANGE", "PCT_CHANGE", "TRADE", "VOLUME", "VALUE_MN"]
    gainers = traded.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=[False, False]).head(5)
    losers = traded.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=[True, False]).head(5)
    leaders = day.sort_values("VALUE_MN", ascending=False).head(5)
    top10_value = float(day.sort_values("VALUE_MN", ascending=False).head(10)["VALUE_MN"].sum())

    near_up = traded[traded["PCT_CHANGE"] >= CIRCUIT_PROXIMITY_PCT]
    near_down = traded[traded["PCT_CHANGE"] <= -CIRCUIT_PROXIMITY_PCT]

    sector_turnover: list[dict] = []
    if (day["SECTOR"].astype(str).str.len() > 0).any():
        sec = (day.groupby("SECTOR", dropna=False)["VALUE_MN"].sum()
               .sort_values(ascending=False).head(8))
        sector_turnover = [
            {"SECTOR": s or "Unclassified", "VALUE_MN": round(float(v), 2),
             "SHARE_PCT": round(float(v) / total_turnover * 100, 2) if total_turnover else 0.0}
            for s, v in sec.items()
        ]

    dates = sorted(trades["DATE"].unique())
    idx = dates.index(date)
    prev_date = dates[idx - 1] if idx > 0 else None
    prev_turnover = float(trades.loc[trades["DATE"] == prev_date, "VALUE_MN"].sum()) if prev_date else None

    return {
        "date": date,
        "previous_trading_date_in_dataset": prev_date,
        "securities_listed_in_data": int(len(day)),
        "securities_traded": int(len(traded)),
        "total_turnover_bdt_mn": round(total_turnover, 3),
        "previous_day_turnover_bdt_mn": round(prev_turnover, 3) if prev_turnover is not None else None,
        "turnover_change_pct": (round((total_turnover - prev_turnover) / prev_turnover * 100, 2)
                                if prev_turnover else None),
        "total_trades": int(day["TRADE"].sum()),
        "total_volume": int(day["VOLUME"].sum()),
        "breadth": {
            "advancers": advancers,
            "decliners": decliners,
            "unchanged": unchanged,
            "advance_decline_ratio": round(advancers / decliners, 3) if decliners else None,
        },
        "top_5_gainers": _records(gainers, cols),
        "top_5_losers": _records(losers, cols),
        "top_5_turnover_leaders": _records(leaders, cols),
        "liquidity_concentration": {
            "top_5_share_of_turnover_pct": round(float(leaders["VALUE_MN"].sum()) / total_turnover * 100, 2)
            if total_turnover else 0.0,
            "top_10_share_of_turnover_pct": round(top10_value / total_turnover * 100, 2) if total_turnover else 0.0,
        },
        "near_circuit_upper": _records(near_up.sort_values("PCT_CHANGE", ascending=False),
                                       ["TRADING_CODE", "PCT_CHANGE", "TRADE", "VALUE_MN"]),
        "near_circuit_lower": _records(near_down.sort_values("PCT_CHANGE"),
                                       ["TRADING_CODE", "PCT_CHANGE", "TRADE", "VALUE_MN"]),
        "sector_turnover_top8": sector_turnover,
        "trading_days_in_dataset": len(dates),
    }


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
def wilder_rsi(closes: pd.Series, period: int = RSI_PERIOD) -> float | None:
    """Wilder's RSI on a chronological close series; None if history is too short."""
    closes = closes.astype(float).reset_index(drop=True)
    if len(closes) < period + 1:
        return None
    delta = closes.diff().dropna()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.iloc[:period].mean()
    avg_loss = losses.iloc[:period].mean()
    for g, l in zip(gains.iloc[period:], losses.iloc[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - 100.0 / (1.0 + rs), 2)


class ToolBox:
    def __init__(self, trades: pd.DataFrame, news: pd.DataFrame, as_of: str):
        # Only use data up to the analysis date (no look-ahead).
        self.trades = trades[trades["DATE"] <= as_of]
        self.news = news[news["DATE"] <= as_of] if not news.empty else news
        self.as_of = as_of

    def get_stock_technical_history(self, trading_code: str, days: int = 14) -> dict[str, Any]:
        code = str(trading_code).strip().upper()
        days = max(2, min(int(days or 14), 250))
        hist = self.trades[self.trades["TRADING_CODE"] == code].sort_values("DATE")
        if hist.empty:
            return {"error": f"No trade history for trading_code '{code}'."}

        # Use only sessions where the stock actually traded for price stats.
        traded = hist[(hist["TRADE"] > 0) & (hist["CLOSEP"] > 0)]
        closes = traded["CLOSEP"] if not traded.empty else hist["CLOSEP"]
        window = hist.tail(days)
        latest = hist.iloc[-1]
        prior = hist.iloc[:-1].tail(days)
        avg_vol = float(prior["VOLUME"].mean()) if not prior.empty else None
        vol_ratio = (round(float(latest["VOLUME"]) / avg_vol, 3) if avg_vol else None)

        rsi = wilder_rsi(closes, RSI_PERIOD)
        window_high = window[["HIGH", "CLOSEP"]].max(axis=1)
        window_low = window.loc[window["LOW"] > 0, "LOW"]

        return {
            "trading_code": code,
            "as_of": str(latest["DATE"]),
            "sessions_available": int(len(hist)),
            "lookback_sessions_used": int(len(window)),
            "rsi_14": rsi,
            "rsi_note": None if rsi is not None else (
                f"Insufficient history: RSI-14 needs {RSI_PERIOD + 1} traded sessions, "
                f"{len(closes)} available."),
            "period_high": _round(float(window_high.max())),
            "period_low": _round(float(window_low.min())) if not window_low.empty else None,
            "latest_close": _round(float(latest["CLOSEP"])),
            "latest_ltp": _round(float(latest["LTP"])),
            "latest_pct_change": _round(float(latest["PCT_CHANGE"])),
            "latest_volume": int(latest["VOLUME"]),
            "avg_volume_prior_sessions": _round(avg_vol) if avg_vol is not None else None,
            "volume_vs_avg_ratio": vol_ratio,
            "category": str(latest.get("CATEGORY", "")),
            "sector": str(latest.get("SECTOR", "")),
            "last_5_sessions": _records(
                hist.tail(5),
                ["DATE", "LTP", "HIGH", "LOW", "CLOSEP", "YCP", "PCT_CHANGE", "TRADE", "VOLUME", "VALUE_MN"],
            ),
        }

    def get_corporate_news(self, trading_code: str, limit: int = 10) -> dict[str, Any]:
        code = str(trading_code).strip().upper()
        limit = max(1, min(int(limit or 10), 50))
        if self.news.empty:
            return {"trading_code": code, "items": [], "note": "News database is empty."}
        mask = (self.news["TRADING_CODE"] == code) | self.news["TITLE"].str.upper().str.startswith(f"{code}:")
        items = self.news[mask].sort_values(["DATE", "TIME"], ascending=False).head(limit)
        out = []
        for row in items.to_dict(orient="records"):
            text = f"{row.get('TITLE', '')} {row.get('NEWS', '')}".lower()
            out.append({
                "date": row.get("DATE"),
                "time": row.get("TIME"),
                "type": row.get("NEWS_TYPE"),
                "title": row.get("TITLE"),
                "text": row.get("NEWS"),
                "tags": [tag for tag, keys in (
                    ("eps", ("eps", "earnings per share", "financial statements", "q1", "q2", "q3")),
                    ("dividend", ("dividend", "cash dividend", "stock dividend", "record date")),
                    ("board_meeting", ("board meeting", "meeting of the board", "lr 16(1)")),
                    ("agm_egm", ("agm", "egm", "annual general meeting")),
                ) if any(k in text for k in keys)],
            })
        return {
            "trading_code": code,
            "items_found": len(out),
            "items": out,
            "note": None if out else "No announcements for this code in the news database.",
        }

    def dispatch(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        try:
            if name == "get_stock_technical_history":
                result = self.get_stock_technical_history(args.get("trading_code", ""), args.get("days", 14))
            elif name == "get_corporate_news":
                result = self.get_corporate_news(args.get("trading_code", ""), args.get("limit", 10))
            else:
                return json.dumps({"error": f"Unknown tool '{name}'."}), True
            return json.dumps(result, default=str), "error" in result
        except Exception as exc:  # noqa: BLE001 - surface tool errors to Claude
            log.exception("Tool %s failed", name)
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


# --------------------------------------------------------------------------- #
# Claude agent loop
# --------------------------------------------------------------------------- #
def _content_for_history(content: list[Any]) -> list[Any]:
    """Prepare response content for replay.

    After a server-side refusal fallback, thinking/tool_use blocks that appear
    before the last `fallback` block belong to the model that declined and must
    not be echoed back; the fallback block itself stays where it was.
    """
    last_fb = max((i for i, b in enumerate(content) if getattr(b, "type", "") == "fallback"), default=-1)
    if last_fb < 0:
        return list(content)
    drop = {"thinking", "redacted_thinking", "tool_use"}
    return [b for i, b in enumerate(content) if i >= last_fb or getattr(b, "type", "") not in drop]


def run_agent(summary: dict[str, Any], toolbox: ToolBox) -> tuple[str, dict[str, Any]]:
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    messages: list[dict[str, Any]] = [{
        "role": "user",
        "content": (
            f"Write today's DSE market brief for {summary['date']}.\n\n"
            "MARKET_SUMMARY (pre-computed deterministically from dse_daily_trades.csv; "
            "VALUE_MN is BDT million, PCT_CHANGE is percent vs YCP):\n"
            f"```json\n{json.dumps(summary, indent=2, default=str)}\n```\n\n"
            "Investigate the key movers with your tools, then write the report."
        ),
    }]

    request: dict[str, Any] = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM_PROMPT,
        "tools": TOOLS,
    }
    if EFFORT in {"low", "medium", "high", "xhigh", "max"}:
        request["output_config"] = {"effort": EFFORT}
    use_fallbacks = USE_FALLBACKS and MODEL in FALLBACK_MODELS
    if use_fallbacks:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"

    stats = {"model": MODEL, "turns": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
    response = None
    for turn in range(1, MAX_AGENT_TURNS + 1):
        stats["turns"] = turn
        response = client.beta.messages.create(messages=messages, **request)
        stats["input_tokens"] += getattr(response.usage, "input_tokens", 0) or 0
        stats["output_tokens"] += getattr(response.usage, "output_tokens", 0) or 0
        stats["served_by"] = response.model
        log.info("Turn %d: stop_reason=%s", turn, response.stop_reason)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise RuntimeError(f"Claude declined the request: {details}")

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": _content_for_history(response.content)})
            continue

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": _content_for_history(response.content)})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                stats["tool_calls"] += 1
                payload, is_error = toolbox.dispatch(block.name, dict(block.input or {}))
                log.info("  tool %s(%s) -> %d chars%s", block.name, json.dumps(block.input),
                         len(payload), " [error]" if is_error else "")
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": payload,
                    **({"is_error": True} if is_error else {}),
                })
            # All results go back in ONE user message.
            messages.append({"role": "user", "content": results})
            continue

        # end_turn, max_tokens or stop_sequence: take the text we have.
        break
    else:
        log.warning("Reached MAX_AGENT_TURNS=%d; using the last response.", MAX_AGENT_TURNS)

    text = "\n".join(b.text for b in (response.content if response else []) if b.type == "text").strip()
    if response is not None and response.stop_reason == "max_tokens":
        log.warning("Report hit max_tokens and may be truncated.")
        text += "\n\n> _Note: the report reached the output limit and may be truncated._"
    if not text:
        raise RuntimeError("Claude returned no report text.")
    return text, stats


# --------------------------------------------------------------------------- #
# Deterministic fallback brief (used when the API is unavailable)
# --------------------------------------------------------------------------- #
def _md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_None._"
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    body = "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows)
    return head + body


def deterministic_brief(summary: dict[str, Any], reason: str) -> str:
    b = summary["breadth"]
    cols = ["TRADING_CODE", "LTP", "CHANGE", "PCT_CHANGE", "VALUE_MN"]
    return (
        f"# DSE Daily Market Brief - {summary['date']}\n\n"
        f"> AI commentary unavailable ({reason}). Figures below are computed directly from the data.\n\n"
        "## Market Breadth & Turnover\n"
        f"- Total turnover: **BDT {summary['total_turnover_bdt_mn']:,.2f} mn**\n"
        f"- Trades: {summary['total_trades']:,} | Volume: {summary['total_volume']:,}\n"
        f"- Advancers {b['advancers']} / Decliners {b['decliners']} / Unchanged {b['unchanged']}\n"
        f"- Top 10 names took {summary['liquidity_concentration']['top_10_share_of_turnover_pct']}% of turnover\n\n"
        f"## Top Gainers\n{_md_table(summary['top_5_gainers'], cols)}\n\n"
        f"## Top Losers\n{_md_table(summary['top_5_losers'], cols)}\n\n"
        f"## Turnover Leaders\n{_md_table(summary['top_5_turnover_leaders'], cols)}\n\n"
        "_Data-driven summary, not investment advice._\n"
    )


def save_brief(markdown: str, date: str, meta: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(DHAKA_TZ).strftime("%Y-%m-%d %H:%M %Z")
    footer = (
        f"\n\n---\n<sub>Generated {stamp} · model: {meta.get('served_by') or meta.get('model', 'n/a')} · "
        f"tool calls: {meta.get('tool_calls', 0)} · source: DSE via dse_daily_trades.csv / dse_daily_news.csv</sub>\n"
    )
    content = markdown.rstrip() + footer
    LATEST_BRIEF.write_text(content, encoding="utf-8")
    (DATA_DIR / f"brief_{date}.md").write_text(content, encoding="utf-8")
    log.info("Saved %s and brief_%s.md", LATEST_BRIEF.name, date)


def gha_annotation(level: str, message: str) -> None:
    """Show a message on the GitHub Actions run summary (no-op outside Actions)."""
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}", flush=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the DSE daily AI market brief.")
    parser.add_argument("--date", help="Trading date YYYY-MM-DD (default: latest in CSV).")
    parser.add_argument("--force", action="store_true", help="Regenerate even if the brief exists.")
    args = parser.parse_args(argv)

    try:
        trades = load_trades()
    except FileNotFoundError as exc:
        # Nothing scraped yet (e.g. the first run fell on a holiday): not an error.
        log.warning("%s Nothing to analyse.", exc)
        gha_annotation("warning", "No trade data yet, so no brief was generated.")
        return 0
    news = load_news()

    date = args.date or str(trades["DATE"].max())
    if date not in set(trades["DATE"]):
        log.error("Date %s not found in %s.", date, TRADES_CSV.name)
        return 1

    archive = DATA_DIR / f"brief_{date}.md"
    if (archive.exists() and not args.force
            and "AI commentary unavailable" not in archive.read_text(encoding="utf-8")):
        log.info("Brief for %s already exists (market likely closed today). Use --force to regenerate.", date)
        return 0

    summary = compute_market_summary(trades, date)
    log.info("Summary for %s: turnover BDT %.2f mn, A/D/U %d/%d/%d", date,
             summary["total_turnover_bdt_mn"], summary["breadth"]["advancers"],
             summary["breadth"]["decliners"], summary["breadth"]["unchanged"])

    if not os.getenv("ANTHROPIC_API_KEY"):
        log.error("ANTHROPIC_API_KEY is not set; writing a metrics-only brief.")
        gha_annotation("error", "ANTHROPIC_API_KEY is not set. Add a repository secret named exactly "
                       "ANTHROPIC_API_KEY (Settings > Secrets and variables > Actions). "
                       "A metrics-only brief was saved instead.")
        save_brief(deterministic_brief(summary, "ANTHROPIC_API_KEY not set"), date, {"model": "none"})
        return 1

    toolbox = ToolBox(trades, news, as_of=date)
    try:
        report, stats = run_agent(summary, toolbox)
    except anthropic.APIConnectionError as exc:
        log.error("Could not reach the Anthropic API: %s", exc)
        save_brief(deterministic_brief(summary, "API connection error"), date, {"model": MODEL})
        return 1
    except anthropic.APIStatusError as exc:
        log.error("Anthropic API error %s: %s", exc.status_code, exc.message)
        gha_annotation("error", f"Anthropic API error {exc.status_code}"
                       + (" - check that the ANTHROPIC_API_KEY secret is a valid key." if exc.status_code in (401, 403) else ""))
        save_brief(deterministic_brief(summary, f"API error {exc.status_code}"), date, {"model": MODEL})
        return 1
    except RuntimeError as exc:
        log.error("%s", exc)
        save_brief(deterministic_brief(summary, str(exc)[:120]), date, {"model": MODEL})
        return 1

    save_brief(report, date, stats)
    log.info("Done: %d turns, %d tool calls, %d in / %d out tokens.", stats["turns"],
             stats["tool_calls"], stats["input_tokens"], stats["output_tokens"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
