# DSE AI Agent

An AI agent that writes a daily market brief for the **Dhaka Stock Exchange (DSE)**. It collects the day's prices and corporate disclosures, computes market metrics in Python, then uses an AI model (**Google Gemini**, **Anthropic Claude** or a local **Ollama** model) to write a Markdown report on the top movers. A Streamlit dashboard shows the results, and GitHub Actions runs the pipeline every trading day.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LLM](https://img.shields.io/badge/LLM-Gemini%20%7C%20Claude%20%7C%20Ollama-orange) ![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red) ![Daily run](https://github.com/nazrulislam3626/DSE-AI-Agent/actions/workflows/daily_dse_pipeline.yml/badge.svg)

![Market overview for 30 Dec 2026](docs/dashboard.png)

## Problem

DSE publishes prices and hundreds of disclosures (dividends, AGM dates, regulatory notices) every session, but there is no simple daily view that ties price moves to the news behind them. Retail investors and analysts end up reading raw tables and scrolling news feeds by hand. This project automates that first pass: what moved, how broad the move was, and which disclosures might explain it.

## Method

1. **Collect** (`scraper.py`). Pulls the full price snapshot and the news feed from DSE's public JSON endpoints, with HTML fallbacks. Data is cleaned, stamped with the Dhaka trading date, and appended atomically to CSV masters. Closed days and holidays are detected and skipped.
2. **Compute** (`agent.py`). All numbers are computed in pandas first: breadth (advancers, decliners, unchanged), turnover, top gainers, losers and turnover leaders.
3. **Regulatory updates** (`regulatory.py`). BSEC and DSE press releases, rules, orders, directives, draft rules, approvals, and the IPO, QIO and rights issue lists.
4. **Investigate** (`agent.py`). Gemini or Claude receives the pre-computed JSON and can call two tools: technicals (RSI-14 with Wilder smoothing, volume ratio) and company news lookup. The system prompt requires every figure in the brief to come from the JSON or a tool output, which keeps the model from inventing numbers.
5. **Publish** (`dashboard.py`, GitHub Actions). The brief is saved as Markdown, committed back to the repo by the daily workflow, and shown in a Streamlit dashboard with price charts and news.
6. **Overview** (`market_period.py`, `market_view.py`). Measures the market over a day, a week, 15 days, a month, a quarter and half a year. See [Market overview](#market-overview).
7. **Rank** (`stock_scoring_engine.py`). Fixed, published rules score every share and list up to ten candidates with a signal, the evidence for and against, and a stop. See [Investment engine](#investment-engine).
8. **Infographic** (`infographic.py`). An A4 summary of the same data, as one page or two, made every day as PDF, Word and PNG.

## Results: one-day backtest

This first test, made before the investment engine existed, scores the daily gainers, losers and turnover lists on the next day's close (picks from 25 Nov 2026, scored on 26 Nov 2026; equal weight, no costs). Details are in [`backtest/`](backtest/results_2026-11-25_to_26.md).

| Ranking | Hit rate | Avg next-day return | vs benchmark |
|---|---|---|---|
| Top 5 gainers (momentum) | 2/5 | +0.56% | +0.29 pts |
| Top 5 turnover leaders | 2/5 | +0.38% | +0.11 pts |
| Top 5 losers (contrarian) | 2/5 | -0.08% | -0.36 pts |
| Benchmark: all 35 stocks, equal weight | 57% up | +0.27% | |

**Caveat:** one day and five stocks per list is far too little to be statistically meaningful. Treat this as a smoke test of the pipeline, not evidence that any rule works. The engine has its own longer test, described next.

## Investment engine

The engine ranks shares with fixed rules in [`investment_rules.py`](investment_rules.py). The AI model does not choose the shares or set the scores; it only explains them.

**Who can be listed.** At least 15 stored sessions, an average turnover of Tk 5 million a day, trades on 90% of sessions, and not in category Z or G. At most three shares per sector. If fewer than ten qualify, the list is shorter.

| Part of the score | Weight | What it reads |
|---|---|---|
| Volume and price momentum | 15% | Returns and volume over 1, 3, 7 and 30 sessions, compared with DSEX |
| Technical analysis | 10% | Moving averages, RSI, MACD, Bollinger band, 20-session high |
| Fundamental strength | 25% | P/E, price to book, return on equity, EPS growth, dividend yield; cash flow and debt when you add them |
| Shareholding and foreign flow | 10% | Sponsor/director, institution and foreign holdings and their monthly change; foreign trades by session when you add them |
| PSI and disclosures | 15% | Each notice sorted by type, direction, importance and stage |
| Regulatory and governance | 10% | Audit opinions, enforcement, category cuts, late or missing accounts |
| Liquidity and size | 10% | Turnover, how often it trades, market value |
| Sector and market | 5% | Sector strength and the DSEX trend |

A penalty for volatility, governance and thin trading gives the **risk-adjusted score**. Missing data lowers it and is never filled in with a guess.

| Signal | Meaning |
|---|---|
| BUY | Score of 70 or more **and** every check passes: verified accounts, 85% of the data present, P/E of 40 or less, not overbought, no unexplained run, reward at least 1.25 times the risk after costs |
| HOLD | Listed as BUY before, and nothing has broken the case |
| WATCH | Scores well, but a check is not met. The page says which one |
| AVOID | Too weak, not eligible, or an unexplained price run. No new money |
| EXIT | A stop was hit, or a severe event such as a going-concern warning or a closed factory |

**Share infographics.** Each Top 10 share gets one A4 page with its score, price chart, company figures, owners, risk plan and what is still missing for a BUY. **Top 10 opportunities** in the dashboard has a preview and downloads as PDF or PNG, for one share or all ten. **Company deep-dive** does the same for any share. The daily run saves all ten in `dashboard_output/`. They name shares, so they are made only where signals are on.

**Company figures.** DSE's daily feed has no EPS, NAV or shareholding, and its site does not permit automated access. The Chittagong Stock Exchange (CSE) publishes these figures for about nine in ten DSE shares, so `company_data.py` reads them there:

```bash
python company_data.py --pages 400   # first time: every company, about 20 minutes
python company_data.py               # daily: all EPS, and the 45 company pages that need it most
```

- It uses its own plain name, waits between pages, and stops if the site refuses. The results stay on your computer and are not committed to git.
- **EPS** is the lower of the last audited year and this year's pace, so one good quarter cannot make a share look cheap.
- **NAV** is reduced for a bonus issue declared with the same accounts. If CSE's page shows an older NAV than the latest accounts, paid-up capital plus reserves is used.
- **Free float** is the part not held by sponsors, directors or the government.
- **Monthly foreign flow** is an estimate: the change in the foreign holding, times the share count, at today's price.
- **Foreign buying and selling by session** is not published for each share. `python company_data.py --foreign-template` makes `data/foreign_trades.csv`, where you can add official figures (Tk million, with a source link; use the code `MARKET` for the whole market).

A figure is used only from the day it was first seen, so looking back at an older date never uses later information.

For shares that are not on CSE, or to add cash flow, debt and bank ratios, fill in figures from the audited accounts:

```bash
python fundamental_analyzer.py --template   # makes data/fundamentals.csv
python fundamental_analyzer.py --check      # lists missing or doubtful figures
```

Each row needs `SOURCE_URL`, the link to the document. Rows without it are not treated as verified.

**Reports and tests.**

```bash
python stock_scoring_engine.py    # ranking; adds the day to data/recommendations.csv, never rewrites it
python backtesting_engine.py      # past rankings against DSEX, after 0.5% cost a side (an assumption)
python prediction_engine.py       # trains and checks the models
python investment_dashboard.py    # PDF, Excel and CSV in dashboard_output/, and the share infographics
python share_infographic.py --code SIMTEX   # one share, as PDF and PNG
python -m pytest tests            # pip install pytest first
```

**Result so far: no evidence that the ranking works.** On 33 sessions (15 Nov to 30 Dec 2026), the Top 10 lost 1.24% on average over 5 sessions after costs, while DSEX gained 0.36%. Only three of those holding periods do not overlap, which is far too few to judge either way. That test used version 1.0 of the weights. Version 1.1 added shareholding and raised fundamentals to 25%; the change is a judgement and was not tuned to past returns.

**Forecasts.** Logistic regression, random forest and gradient boosting are tested on sessions they never saw, for 5 and 20 sessions ahead. A probability is shown only after at least 120 sessions (5 ahead) or 250 sessions (20 ahead), 12 separate test periods, an AUC of 0.53 and a calibration error of 5% or less. Until then the page says why nothing is shown.

**Known limits.** Older sessions carry today's category and sector. Companies that were delisted are missing. Dividends are not added to returns. Rules read English text, so a Bangla BSEC release counts only when it has an English note. A release is matched to a company by name, and only companies with stored DSE news have a stored name. The market rules in `investment_rules.py` carry a source and the date they were checked; check them again when BSEC or DSE changes them.

**Public copies.** `STOCK_SIGNALS` turns named signals `on` or `off`. They are on by default on your own computer and off in GitHub Actions and on Streamlit Community Cloud. To turn them on there, add a repository variable (Actions) and an app secret (Streamlit) named `STOCK_SIGNALS` with the value `on`. Check first whether publishing them needs registration under the BSEC (Research Analysis) Rules, 2013.

## Market overview

The **Period** control on the **Market overview** page sets all three tabs: **Commentary**, **Sector flows** and **Infographic**. A period ends on the chosen trading date and covers calendar time: a week is every session after the same weekday of the week before. Changes run from the last close before the period. Turnover and trades are averages per session, compared with the same length of time before.

- **Commentary:** DSEX, DS30, DSES, turnover, trades, market value, shares that rose and fell, a table of every index over every period, and market health: the median share, shares ahead of DSEX, trade in rising shares, the share of the ten busiest, shares above their 20-session average, volatility, the largest fall from a peak, turnover rate and average trade.
- **Sector flows:** a sector map, each sector's share of trade and how it changed, and price change over every period.
- **Needs company figures (the PC only):** market P/E, and the shares that lifted or weighed on market value. The P/E is our own estimate, not the one DSE publishes: market value divided by last audited earnings, for companies that made a profit. Funds and loss-making companies are left out. If no company figures were stored by the chosen date, the page uses those stored in the week after and says so; the ranking engine never does this.

- **Investor (BO) accounts** come from `data/bo_accounts.csv`, one row per count with its date and source. The tile always shows the date of the count. Add a row when CDBL publishes a newer figure.

**History.** DSEX closes reach back about a year. Turnover, DS30, DSES and share prices start when this project began to store them, so the longer periods say how many sessions they cover, and a comparison is shown only when at least 80% of the sessions on both sides are stored. The AI brief covers one day; text for longer periods is written from the figures by fixed rules.

## Project layout

```text
dse-ai-agent/
├── .github/workflows/daily_dse_pipeline.yml   # Sun–Thu 09:00 UTC (15:00 Asia/Dhaka) + manual runs
├── data/                                      # CSV masters + daily briefs (tracked in git)
│   ├── dse_daily_trades.csv
│   ├── dse_daily_news.csv
│   ├── latest_brief.md
│   └── brief_YYYY-MM-DD.md
├── docs/dashboard.png                         # README screenshot
├── backtest/                                  # one-day backtest script, data and results
├── scraper.py
├── market_period.py                           # figures over a day, week, 15 days, month, quarter, half-year
├── market_data.py                             # index and turnover history
├── regulatory.py                              # BSEC and DSE updates
├── agent.py
├── free_models.py                             # Gemini and Ollama
├── market_view.py                             # report and dashboard pages
├── infographic.py                             # daily infographic: PDF, Word, PNG
├── investment_rules.py                        # weights, limits and market rules with sources
├── market_features.py                         # indicators, using past data only
├── disclosure_analyzer.py                     # sorts and scores company notices
├── company_data.py                            # EPS, NAV and shareholding from CSE
├── certs/                                     # a public certificate that CSE's server leaves out
├── fundamental_analyzer.py                    # company accounts
├── stock_scoring_engine.py                    # scores, signals, Top 10, history
├── backtesting_engine.py                      # test on past sessions
├── prediction_engine.py                       # forecast models and their checks
├── share_infographic.py                       # one page for each Top 10 share: PDF, PNG
├── investment_dashboard.py                    # dashboard pages and PDF, Excel, CSV reports
├── tests/                                     # python -m pytest tests
├── run_daily.py                               # daily run on a Windows PC
├── dashboard.py
├── requirements.txt
├── packages.txt                               # system packages for Streamlit Cloud
└── .env.example
```

## Data sources

As of November 2026, `dsebd.org` redirects to the new site, `dse.com.bd`. The old `latest_share_price_scroll_l.php` URL there now returns HTTP 410. The new price table is drawn in the browser by JavaScript, so it cannot be scraped as HTML. The scraper therefore uses these sources, in this order:

| Data | Primary | Fallback |
|---|---|---|
| Prices | `https://www.dse.com.bd/api/live/snapshot` (JSON) | `https://old.dsebd.org/latest_share_price_scroll_l.php` (HTML table parsed with BeautifulSoup) |
| News / disclosures | `https://www.dse.com.bd/api/live/news/browse?cursor=…` (JSON, paginated) | `https://www.dse.com.bd/news` (Next.js payload parsed with BeautifulSoup) |

Both price sources were checked against each other on 26 Nov 2026. All 395 main-board securities matched exactly on LTP, HIGH, LOW, CLOSEP, YCP, CHANGE, TRADE, VALUE_MN and VOLUME.

Regulatory updates come from `sec.gov.bd` (press releases, rules, draft rules, approvals, and offer lists) and `dse.com.bd` (press releases and regulation amendments). BSEC press releases are scanned in Bangla: on Windows, `regulatory.py` picks out names and terms written in English, and `data/regulatory_notes.csv` can hold an English summary for a document (columns `URL` and `NOTE`). BSEC does not publish IPO applications that are still under review.

How the data is handled:

- Numbers are cleaned: commas are removed, and `--` or `-` becomes `0.0`.
- `CHANGE` is `LTP − YCP`, which is the DSE convention. A security that did not trade (LTP = 0) gets a change of 0.
- `PCT_CHANGE` is `CHANGE / YCP × 100`. When YCP is 0, it is set to 0.0.
- Every row gets a `DATE` column with the trading date in **Asia/Dhaka (UTC+6)**, even when the job runs on a UTC machine.
- Writes are atomic (temp file + rename). Re-running on the same day replaces that day's rows and never duplicates them.
- On a **closed day** (Friday, Saturday, a holiday, or a source that still shows the previous session) the scraper logs `MARKET CLOSED: …` and exits with code 0. It leaves the CSVs untouched.
- `python scraper.py --force` stores whatever session DSE is showing, under that session's own date. This is useful for backfilling after a missed run.

## Model note

The spec asked for `claude-sonnet-4-20250514`. **Anthropic retired that model on 15 June 2026**, so calls to it now fail. The agent defaults to the current Sonnet, **`claude-sonnet-5-5`**. You can change it with the `ANTHROPIC_MODEL` environment variable, or with a GitHub repository variable of the same name.

**`temperature=0.2` is not sent.** Current models, and the API version the current `anthropic` SDK (2.x) uses, reject any `temperature`, `top_p` or `top_k` value with a 400 error. Accuracy comes from the system prompt instead: every figure must come from the pre-computed JSON or from tool outputs. You can also set `ANTHROPIC_EFFORT` (`low` … `max`) to trade depth against cost.

The agent also enables Anthropic's server-side **refusal fallback** (`fallbacks="default"`). If a safety classifier ever declines a request, the API re-runs it on a fallback model instead of failing the daily run. Set `ANTHROPIC_FALLBACKS=off` to turn this off.

## Free model options

Claude is the default when `ANTHROPIC_API_KEY` is set. Without it, the agent can use a free model. `AI_PROVIDER` in `.env` picks one explicitly (`auto`, `anthropic`, `gemini` or `ollama`). The daily GitHub Actions run uses Gemini.

| Option | What you need | Notes |
|---|---|---|
| Google Gemini free tier | A free key from <https://aistudio.google.com/apikey> as `GEMINI_API_KEY` | Uses `gemini-helium`, then `gemini-3.5-flash-lite` if the quota runs out. Google may use free-tier content to improve its products; the agent only sends public DSE data. |
| Ollama | [Ollama](https://ollama.com/download) installed, `ollama pull qwen3:4b`, and `AI_PROVIDER=ollama` | Runs on your own computer with no key. Slow without a graphics card, and small models make more mistakes. |

On a Windows PC with Smart App Control on, install with `requirements-windows.txt` instead of `requirements.txt`.

## 1. Local setup

```bash
git clone https://github.com/nazrulislam3626/DSE-AI-Agent.git
cd DSE-AI-Agent
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then put your key in .env
# ANTHROPIC_API_KEY=sk-ant-...

python scraper.py                    # on a closed day: python scraper.py --force
python agent.py                      # writes data/latest_brief.md + data/brief_<date>.md
streamlit run dashboard.py           # http://localhost:8501
```

`agent.py` options:

- `--date YYYY-MM-DD` analyses a stored date other than the latest.
- `--force` regenerates a brief that already exists.

Without an API key, the agent still writes a brief with the metrics only, and exits with code 1.

### Infographic

```bash
python infographic.py                                          # latest session, both versions, all three formats
python infographic.py --date 2026-12-29 --pages 1 --formats pdf png
```

Add `--period weekly` (or `half_month`, `monthly`, `quarterly`, `half_yearly`, `all`) for a longer period. The daily run makes the daily version.

It covers the index, turnover, breadth, movers, sectors, company news, BSEC and DSE updates, and what to watch. There are two versions:

- **1 page:** two rows of KPIs, two charts, the top fives, and the three main news items, updates and watch points. Files end in `_1page`.
- **2 pages:** the full report, with six news items and six regulatory updates.

There are three ways to get it:

- **Dashboard:** the **Infographic** tab on the **Market overview** page shows it for the selected date and period. Choose 1 page or 2 pages in the **Version** list; the download buttons follow that choice.
- **Windows PC:** `run_daily.py` saves the files in `dashboard_output/` after each daily run.
- **GitHub Actions:** open a run and download `dse-infographic` under **Artifacts** (kept for 90 days). You need to be signed in to GitHub.

The files are not committed to git. No AI key or paid service is needed. The pages are drawn by a browser already on the computer (Edge on Windows, Chrome or Chromium elsewhere); set `BROWSER_PATH` if it is not found. The Word file has editable text and tables, with the charts as pictures. After updating an existing installation, run the `pip install -r …` command again, because Word export needs `python-docx`.

### Indicators

- **RSI-14** uses Wilder smoothing on the closing price. It needs at least 15 stored sessions, so until the CSV has three weeks of history the tool reports "insufficient history" rather than guessing.
- **Volume ratio** is the latest volume divided by the average volume of the previous `days` sessions.
- **Breadth** counts traded securities by the sign of `CHANGE`.

## 2. GitHub Actions (automated daily run)

1. Push this folder to a GitHub repository. The workflow must be at `.github/workflows/daily_dse_pipeline.yml` in the repository root.
2. Get a free Gemini key at <https://aistudio.google.com/apikey> and add it under **Settings → Secrets and variables → Actions → New repository secret**, with name `GEMINI_API_KEY` and your key as the value.
3. To use Claude instead, change `AI_PROVIDER` to `anthropic` in the workflow and pass it an `ANTHROPIC_API_KEY` secret.
4. Check **Settings → Actions → General → Workflow permissions**. If your organization restricts it, choose **Read and write permissions**. The workflow already declares `contents: write`.
5. Test it: **Actions → Daily DSE AI Pipeline → Run workflow**. Tick **force** on a non-trading day.

The schedule `0 9 * * 0-4` runs at 09:00 UTC (15:00 in Dhaka), Sunday to Thursday, about an hour after the 14:00 close. GitHub often starts scheduled runs hours late. A late run, even after midnight, stores the latest finished session under its own date. In public repositories, GitHub also turns off scheduled workflows after 60 days without repository activity. If that happens, re-enable the workflow from the Actions tab.

## 3. Deploy the dashboard to Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app**, pick your repository and branch, and set the main file to `dashboard.py`.
3. Deploy. The dashboard reads the CSVs and briefs from the repo, so each daily commit from the workflow shows up automatically when the app restarts or reruns.

The dashboard doesn't need the API key. Only `agent.py` uses it.

## Disclaimer

The data comes from the Dhaka Stock Exchange's public website. The AI commentary is written from that data and is **not investment advice**. This is a personal project built on public data; it is not affiliated with, or endorsed by, the Dhaka Stock Exchange or the Bangladesh Securities and Exchange Commission, and the views are the author's own.
