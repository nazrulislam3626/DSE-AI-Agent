"""
run_daily.py - Runs the whole daily process on this computer.

    python run_daily.py              # prices and news, regulatory updates, AI report, infographic, stock list and report
    python run_daily.py --dashboard  # keep the dashboard running

Windows Task Scheduler runs both (tasks "DSE Daily Report" and "DSE Dashboard").
Output goes to logs/daily.log and logs/dashboard.log.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, time as dtime
from pathlib import Path

import pytz
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
PYTHON = Path(sys.executable).with_name("python.exe")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DASHBOARD_URL = "http://127.0.0.1:8501/_stcore/health"


def is_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5):
            return True
    except OSError:
        return False


def run(log, *args: str) -> int:
    env = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run([str(PYTHON), *args], cwd=BASE_DIR, env=env, stdout=log,
                          stderr=subprocess.STDOUT, creationflags=NO_WINDOW).returncode


def ensure_ollama(log) -> None:
    """Start the local model server if the agent is set to use it and it is not running."""
    load_dotenv(BASE_DIR / ".env")
    import agent
    if agent.choose_provider()[0] != "ollama" or is_up("http://127.0.0.1:11434/api/version"):
        return
    exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if exe.exists():
        subprocess.Popen([str(exe), "serve"], stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        for _ in range(30):
            if is_up("http://127.0.0.1:11434/api/version"):
                return
            time.sleep(1)


def daily() -> int:
    now = datetime.now(pytz.timezone("Asia/Dhaka"))
    with open(LOG_DIR / "daily.log", "a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n===== {now:%Y-%m-%d %H:%M} Dhaka time =====\n")
        # A late catch-up run must not store half-finished prices while the market is trading.
        if now.weekday() not in (4, 5) and dtime(9, 0) <= now.time() < dtime(14, 45):
            log.write("Market hours: skipped, today's data is not final yet.\n")
            return 0
        # --force stores the latest finished session under its own date, so a run missed
        # while the computer was off is caught up, and holidays only refresh the last session.
        code = run(log, "scraper.py", "--force")
        run(log, "company_data.py")  # EPS, NAV and shareholding from CSE; a failure keeps the stored figures
        run(log, "regulatory.py")  # keeps its own record of any source it could not read
        if code == 0:
            ensure_ollama(log)
            code = run(log, "agent.py")
            # Also when the AI failed: the brief then holds the figures, and so does the infographic.
            code = run(log, "infographic.py") or code
            # The stock list is recorded before the market opens again, then the report and the tests of the method.
            code = run(log, "stock_scoring_engine.py") or code
            run(log, "backtesting_engine.py")
            run(log, "prediction_engine.py")
            code = run(log, "investment_dashboard.py") or code
        log.write(f"Finished with code {code}\n")
        return code


def dashboard() -> int:
    if is_up(DASHBOARD_URL):
        return 0
    with open(LOG_DIR / "dashboard.log", "w", encoding="utf-8", buffering=1) as log:
        return run(log, "-m", "streamlit", "run", "dashboard.py", "--server.address", "127.0.0.1",
                   "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false")


if __name__ == "__main__":
    LOG_DIR.mkdir(exist_ok=True)
    sys.exit(dashboard() if "--dashboard" in sys.argv[1:] else daily())
