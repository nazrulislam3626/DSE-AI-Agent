"""
investment_rules.py - Every weight, limit and assumption of the stock selection engine, in one place.

Change a number here and the scores, dashboard, report and tests all follow. Market rules carry the
source and the date they were checked, because DSE and BSEC change them.
"""

from __future__ import annotations

import os
from pathlib import Path

ENGINE_VERSION = "1.1"

# --- Composite score: eight parts, 100 points -------------------------------------------------- #
# Version 1.1 (31 Dec 2026) added ownership and raised fundamentals, once company figures were collected daily.
# The ten points came from momentum, technical and governance (5 each; governance also cuts the score as a risk).
# This is a judgement about what the data can support. It was not fitted to past returns.
WEIGHTS = {"momentum": 15, "technical": 10, "fundamental": 25, "ownership": 10, "disclosure": 15, "governance": 10,
           "liquidity": 10, "market": 5}
LABELS = {"momentum": "Volume and price momentum", "technical": "Technical analysis", "fundamental": "Fundamental strength", "ownership": "Shareholding and foreign flow",
          "disclosure": "PSI and disclosures", "governance": "Regulatory and governance", "liquidity": "Liquidity and size",
          "market": "Sector and market"}

# --- Eligibility: a security that fails any of these is never ranked ---------------------------- #
MIN_SESSIONS = 15            # stored sessions needed before RSI-14 exists
MIN_AVG_TURNOVER_MN = 5.0    # Tk 50 lakh a day over 20 sessions
MIN_TRADED_SHARE = 0.90      # traded on at least 90% of the last 20 sessions
EXCLUDED_CATEGORIES = {"Z", "G"}

# --- Signals (on the risk-adjusted score) ------------------------------------------------------- #
BUY_SCORE, HOLD_SCORE, WATCH_SCORE = 70, 55, 50
BUY_MIN_COVERAGE = 0.85      # share of the 100 points backed by data; no BUY without fundamentals
BUY_MIN_FUNDAMENTAL, BUY_MIN_TECHNICAL, BUY_MAX_GOVERNANCE_RISK = 55, 60, 30
BUY_MIN_REWARD_RISK = 1.25   # after costs on both sides
BUY_MIN_SESSIONS = 30
AVOID_GOVERNANCE_RISK = 60
RSI_OVERBOUGHT, RSI_OVERSOLD = 75, 30
RUN_UP_PCT = 25.0            # 7-session rise that needs a verified disclosure behind it
MAX_PE = 40.0                # BSEC margin rules stop margin loans above this P/E
MAX_PER_SECTOR = 3           # in the Top 10
TOP_N = 10

# --- Risk plan ---------------------------------------------------------------------------------- #
RISK_PER_TRADE = 0.01        # of the portfolio, if the stop is hit
MAX_POSITION = 0.10          # of the portfolio in one stock
MAX_ADV_SHARE = 0.05         # of average daily turnover, for one order
STOP_ATR, TARGET_ATR = 2.0, 4.0  # the target is the 20-session high when that is above the price
STOP_MIN, STOP_MAX = 0.03, 0.12
EXAMPLE_PORTFOLIO_TK = 1_000_000
COST_PER_SIDE = 0.005        # assumption: commission, tax at source and slippage. Set it to your broker's rate.

# --- Prediction: probabilities stay hidden until all of these are met --------------------------- #
HORIZONS = (5, 20)
PUBLISH_MIN_SESSIONS = {5: 120, 20: 250}
PUBLISH_MIN_BLOCKS = 12      # test periods that do not overlap
PUBLISH_MIN_AUC = 0.53
PUBLISH_MAX_ECE = 0.05       # expected calibration error

# --- Market rules and reference figures, with sources -------------------------------------------- #
# Daily price limits by previous close: up to (Tk), limit (%).
PRICE_BANDS = ((200, 10.0), (500, 8.75), (1000, 7.5), (2000, 6.25), (5000, 5.0), (float("inf"), 3.75))
# Scrip netting (same-day buy and sell) began on 27 Dec 2026 for selected DS30 shares.
SCRIP_NETTING = {
    "SQURPHARMA", "BRACBANK", "WALTONHIL", "BXPHARMA", "CITYBANK", "PUBALIBANK", "GP", "BATBC", "LHB", "EBL", "PRIMEBANK",
    "BSRMLTD", "ROBI", "RENATA", "BEACONPHAR", "IDLC", "OLYMPIC", "ACMELAB", "PADMAOIL", "MPETROLEUM", "BSRMSTEEL", "MJLBD",
    "JAMUNAOIL", "BSC", "BSCPLC", "DELTALIFE", "LOVELLO"}
MARKET_RULES = (
    ("Daily price limits", "10% up to Tk 200, 8.75% to Tk 500, 7.5% to Tk 1,000, 6.25% to Tk 2,000, 5% to Tk 5,000, then 3.75%. "
     "No limit on the session after a corporate declaration.", "https://www.cse.com.bd/trading/price_limit", "2026-12-31"),
    ("Settlement", "A, B and N shares settle on T+2 and Z on T+3. A move to T+1 is planned for 4 January 2027, but press reports "
     "in December said DSE had not confirmed that date.", "https://assetick.com/learn/articles/scrip-netting-and-t1", "2026-12-31"),
    ("Scrip netting", "Same-day buy and sell, for 27 DS30 shares from 27 December 2026. Not for Z shares or margin accounts.",
     "https://www.thedailystar.net/business/economy/news/dse-allows-same-day-trading-27-stocks-dec-27-4368156", "2026-12-31"),
    ("Sponsor and director holding", "Sponsors and directors must jointly hold at least 30% of a listed company.",
     "https://today.thefinancialexpress.com.bd/print/regulator-plans-crackdown-on-non-compliant-sponsor-directors-1770655578", "2026-12-31"),
    ("Margin loans", "Only A and B shares with a P/E of 40 or less qualify (rules amended in August 2026). The engine uses the same "
     "P/E as its ceiling for a BUY.",
     "https://thefinancialexpress.com.bd/bangladesh/revised-margin-rules-gazetted-to-broaden-credit-access-limit-risks", "2026-12-31"),
    ("Return on Treasury bills", "The 364-day yield averaged 8.52% in September 2026, with inflation at 8.34%. A share's earnings yield "
     "is compared with this.", "https://www.bb.org.bd/pub/monthly/selectedecooind/2026_september.pdf", "2026-12-31"),
)
RISK_FREE_PCT = 8.52         # 364-day Treasury bill, September 2026 average (Bangladesh Bank); update by hand

DISCLAIMER = ("Decision support from fixed rules, not investment advice and not a promise of return. The score is not a probability "
              "of profit. Check the original disclosure and the audited accounts before acting.")


def price_limit(previous_close: float) -> float:
    return next(limit for top, limit in PRICE_BANDS if previous_close <= top)


def signals_enabled() -> bool:
    """Named stock signals are on for a private copy and off where the public can read them.

    GitHub Actions commits its output to the repository and Streamlit Cloud serves an open page, so both
    stay off until the owner sets STOCK_SIGNALS=on there (a repository variable, or an app secret).
    """
    wanted = os.getenv("STOCK_SIGNALS", "").strip().lower()
    if wanted:
        return wanted in {"on", "1", "true", "yes"}
    return os.getenv("GITHUB_ACTIONS") != "true" and not Path("/mount/src").exists()
