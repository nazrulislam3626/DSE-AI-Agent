"""
regulatory.py - Regulatory updates from BSEC (sec.gov.bd) and DSE (dse.com.bd).

  data/regulatory_updates.csv   press releases, rules, orders, directives, drafts, approvals
  data/public_offers.csv        BSEC's IPO, QIO, repeat offer and rights issue lists
  data/regulatory_status.json   when each source was last read, and any failure
  data/regulatory_notes.csv     optional English notes, one per document URL (kept by hand)

BSEC press releases are scanned pictures in Bangla. On Windows, the text recognition built
into the system picks out the company names and terms written in English (IPO, QIO, and so
on). It cannot read the decision itself, so the pages show names and link to the document.

BSEC does not publish pending IPO applications; its submission platform needs a login.

Usage:
    python regulatory.py
"""

from __future__ import annotations

import io
import json
import logging
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urljoin

import pandas as pd
from bs4 import BeautifulSoup

from scraper import DATA_DIR, NEW_SITE, build_session, dhaka_now, fetch

BSEC = "https://sec.gov.bd"
UPDATES_CSV = DATA_DIR / "regulatory_updates.csv"
OFFERS_CSV = DATA_DIR / "public_offers.csv"
STATUS_JSON = DATA_DIR / "regulatory_status.json"
NOTES_CSV = DATA_DIR / "regulatory_notes.csv"
UPDATE_COLS = ["DATE", "SOURCE", "KIND", "TITLE", "DETAILS", "URL", "FIRST_SEEN", "SCAN"]
OFFER_COLS = ["DATE", "TYPE", "COMPANY", "OPEN", "CLOSE", "AMOUNT_CRORE", "URL"]
SCAN_DAYS = 120   # read scans of releases this recent
MAX_SCANS = 40    # per run
log = logging.getLogger("regulatory")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _text(node) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ")).strip()


def _date(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d-%b-%Y", "%d %B, %Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


def _url(base: str, href: str) -> str:
    return quote(urljoin(base + "/", href.strip()), safe=":/?&=%#")


def _soup(session, url: str) -> BeautifulSoup:
    return BeautifulSoup(fetch(session, url).text, "html.parser")


def _rows(soup: BeautifulSoup) -> list[tuple[list[str], list[str]]]:
    """Every table row as (cell texts, link targets)."""
    out = []
    for tr in soup.find_all("tr"):
        cells = [_text(td) for td in tr.find_all("td")]
        if cells:
            out.append((cells, [a["href"] for a in tr.find_all("a", href=True)]))
    return out


def _item(date: str, source: str, kind: str, title: str, url: str, details: str = "") -> dict:
    return {"DATE": date, "SOURCE": source, "KIND": kind, "TITLE": title, "DETAILS": details, "URL": url}


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def bsec_press(session) -> list[dict]:
    return [_item(_date(c[0]), "BSEC", "Press release", c[1], _url(BSEC, links[0]))
            for c, links in _rows(_soup(session, f"{BSEC}/press-release")) if len(c) >= 2 and links and _date(c[0])]


def rule_kind(title: str, url: str) -> str:
    text = f"{title} {url.rsplit('/', 1)[-1]}".lower()
    for word, kind in (("directive", "Directive"), ("notification", "Notification"), ("gazette", "Notification"),
                       ("amendment", "Rule amendment"), ("order", "Order"), ("rules", "Rule"), ("বিধিমালা", "Rule")):
        if word in text:
            return kind
    return "Rule or order"


def bsec_rules(session) -> list[dict]:
    out = []
    for c, links in _rows(_soup(session, f"{BSEC}/act-rules-and-regulations")):
        if len(c) >= 2 and links and _date(c[0]):
            url = _url(BSEC, links[0])
            out.append(_item(_date(c[0]), "BSEC", rule_kind(c[1], url), c[1], url))
    return out


def bsec_drafts(session) -> list[dict]:
    out = []
    for c, links in _rows(_soup(session, f"{BSEC}/draft-rules-and-regulation")):
        stamp = re.search(r"draft_rule_(\d{8})", links[0]) if links else None
        if len(c) >= 3 and stamp:  # the page gives only the comment deadline; the file name has the upload date
            out.append(_item(datetime.strptime(stamp.group(1), "%Y%m%d").strftime("%Y-%m-%d"), "BSEC", "Draft rule",
                             c[0], _url(BSEC, links[0]), f"Comments due by {c[2]}" if c[2] else ""))
    return out


def bsec_approvals(session) -> list[dict]:
    return [_item(_date(c[1]), "BSEC", "Commission approval", c[2], _url(BSEC, links[0]))
            for c, links in _rows(_soup(session, f"{BSEC}/approvals-by-the-commission"))
            if len(c) >= 3 and links and _date(c[1])]


def dse_press(session) -> list[dict]:
    raw = fetch(session, f"{NEW_SITE}/publications").text.replace('\\"', '"')
    out = []
    for title, href in re.findall(r'"title":"(Press Release on [^"]+)","description":"[^"]*","href":"([^"]+)"', raw):
        if date := _date(title.removeprefix("Press Release on ")):
            out.append(_item(date, "DSE", "Press release", title, _url(NEW_SITE, href)))
    return out


def dse_rules(session) -> list[dict]:
    out = []
    for a in _soup(session, NEW_SITE).find_all("a", href=re.compile("pageDocuments")):
        if m := re.match(r"(.+?\(Amended on ([A-Z][a-z]+ \d{1,2}, \d{4})\))", _text(a)):
            out.append(_item(_date(m.group(2)), "DSE", "Rule amendment", m.group(1), _url(NEW_SITE, a["href"])))
    return out


UPDATE_SOURCES = {
    "BSEC press releases": bsec_press, "BSEC rules, orders and directives": bsec_rules,
    "BSEC draft rules": bsec_drafts, "BSEC approvals": bsec_approvals,
    "DSE press releases": dse_press, "DSE regulation amendments": dse_rules,
}
OFFER_PAGES = {
    "fixed-price-method": "IPO, fixed price", "book-building-method": "IPO, book building",
    "rpo": "Repeat public offer", "rights-issue": "Rights issue",
}


def bsec_offers(session, page: str, kind: str) -> list[dict]:
    out = []
    for c, links in _rows(_soup(session, f"{BSEC}/{page}")):
        if len(c) < 7 or not _date(c[2]):
            continue
        name = re.sub(r"^Qualified Investors? Offer\s*\(QIO\) of\s*\(?(.+?)\)?$", r"\1", c[1])
        amount = re.sub(r"[^\d.]", "", c[6])
        out.append({"DATE": _date(c[2]), "TYPE": "QIO" if name != c[1] else kind, "COMPANY": name,
                    "OPEN": _date(c[3]), "CLOSE": _date(c[4]),
                    "AMOUNT_CRORE": f"{float(amount) / 1e7:.2f}" if amount else "",
                    "URL": _url(BSEC, links[-1]) if links else ""})
    return out


# --------------------------------------------------------------------------- #
# Scanned press releases
# --------------------------------------------------------------------------- #
OCR_PS1 = r"""
param([string]$Dir)
[Console]::OutputEncoding=[Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime]
$null=[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$m=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Wait-Op($op,$t){$k=$m.MakeGenericMethod($t).Invoke($null,@($op));$k.Wait();$k.Result}
$e=[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US'))
if(-not $e){exit 3}
Get-ChildItem $Dir -Filter *.png|Sort-Object Name|%{
 $s=Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($_.FullName)) ([Windows.Storage.StorageFile])
 $st=Wait-Op ($s.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
 $d=Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder])
 $b=Wait-Op ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
 (Wait-Op ($e.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])).Lines|%{$_.Text}
 $st.Dispose()
}
"""


def read_scan(pdf: bytes) -> str:
    """English words in a PDF: its own text if it has any, otherwise Windows text recognition."""
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    pages = PdfReader(io.BytesIO(pdf)).pages
    text = "\n".join(p.extract_text() or "" for p in pages)
    if len(text.strip()) > 80 or sys.platform != "win32":
        return text
    with tempfile.TemporaryDirectory() as tmp:
        for n, page in enumerate(pages):
            images = list(page.images)
            if images:
                image = max(images, key=lambda i: len(i.data)).image.convert("L")
                for size in ((1700, 2200), (1300, 1700)):  # each size catches words the other misses
                    copy = image.copy()
                    copy.thumbnail(size)
                    copy.save(Path(tmp) / f"{n:02d}_{size[0]}.png")
        script = Path(tmp) / "ocr.ps1"
        script.write_text(OCR_PS1, encoding="utf-8-sig")
        done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Dir", tmp],
                              capture_output=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
    if done.returncode:
        raise RuntimeError(f"text recognition ended with code {done.returncode}")
    return done.stdout.decode("utf-8", errors="replace")


TERMS = (("IPO", r"\bIPO\b|Initial Public Offer"), ("QIO", r"\bQIO\b|Qualified Investors? Offer"),
         ("rights issue", r"\bRights? (?:Issue|Share|Offer)"), ("direct listing", r"Direct Listing"),
         ("bond", r"\b(?:Bond|Sukuk|Debenture)s?\b"), ("mutual fund", r"Mutual Fund"))


OFFER_TERMS = ("IPO", "QIO", "rights issue", "direct listing")
GENERIC = {"Securities", "Brokerage", "Packaging", "Investment", "Issue", "Co", "Company"}  # start of a name cut in half


def scan_details(text: str) -> str:
    """'Mentions IPO, QIO. Companies named: ...' from the English words in a scan."""
    flat = re.sub(r"\s+", " ", text)
    terms = [name for name, pattern in TERMS if re.search(pattern, flat, re.I)]
    if not terms:
        return ""
    names: list[str] = []
    for m in re.finditer(r"((?:[A-Z][\w&.'-]*|and|of|\d{1,3})(?: (?:[A-Z][\w&.'-]*|and|of|\d{1,3}))*?) (PLC|Limited|Ltd)\b", text):
        name = re.sub(r"^(?:(?:and|of|[A-Z]|\d) )+", "", m.group(1)) + " " + m.group(2)
        if len(name.split()) > 1 and name.split()[0].strip(".") not in GENERIC and "Stock Exchange" not in name and name not in names:
            names.append(name)
    names = [n for n in names if not any(o != n and o.endswith(n) for o in names)]  # drop halves of a longer name
    out = [f"Mentions {', '.join(terms)}."]
    if names and terms[0] in OFFER_TERMS:
        out.append(f"Companies named: {', '.join(names[:8])}.")
    return " ".join(out)


def read_new_scans(session, df: pd.DataFrame) -> None:
    since = (dhaka_now() - timedelta(days=SCAN_DAYS)).strftime("%Y-%m-%d")
    todo = df[(df["KIND"] == "Press release") & (df["DATE"] >= since) & (df["SCAN"] == "")]
    for i, row in todo.sort_values("DATE", ascending=False).head(MAX_SCANS).iterrows():
        try:
            df.loc[i, "DETAILS"] = scan_details(read_scan(fetch(session, row["URL"]).content))
            df.loc[i, "SCAN"] = "read"
        except Exception as exc:  # noqa: BLE001 - the title and link are still useful
            log.warning("Could not read %s: %s", row["URL"], exc)


# --------------------------------------------------------------------------- #
# Update and load
# --------------------------------------------------------------------------- #
def _read(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def update(session=None) -> dict:
    session = session or build_session()
    now = dhaka_now().strftime("%Y-%m-%d %H:%M")
    status = json.loads(STATUS_JSON.read_text(encoding="utf-8")) if STATUS_JSON.exists() else {}
    first_run = not UPDATES_CSV.exists()

    def attempt(name: str, call) -> list[dict]:
        entry = status.setdefault(name, {})
        try:
            rows = call()
            if not rows:
                raise RuntimeError("the page had no rows; its layout may have changed")
            entry.update(ok=True, last_read=now, rows=len(rows), error="")
            return rows
        except Exception as exc:  # noqa: BLE001 - keep what is stored and go on with the other sources
            entry.update(ok=False, error=str(exc)[:200])
            log.warning("%s: %s", name, exc)
            return []

    found = pd.DataFrame([r for name, f in UPDATE_SOURCES.items() for r in attempt(name, lambda f=f: f(session))])
    old = _read(UPDATES_CSV, UPDATE_COLS)
    if len(found):
        found = found.drop_duplicates("URL")
        # Several BSEC files are replaced under the same name, so a document is its link plus its date.
        seen = {(u, d): (s, x, t) for u, d, s, x, t in zip(old["URL"], old["DATE"], old["FIRST_SEEN"], old["SCAN"], old["DETAILS"])}
        keys = list(zip(found["URL"], found["DATE"]))
        found["FIRST_SEEN"] = [seen[k][0] if k in seen else ("" if first_run else now[:10]) for k in keys]
        found["SCAN"] = [seen[k][1] if k in seen else "" for k in keys]
        found["DETAILS"] = [seen[k][2] if k in seen and seen[k][1] else d for k, d in zip(keys, found["DETAILS"])]
        kept = old[[k not in set(keys) for k in zip(old["URL"], old["DATE"])]]
        df = pd.concat([found[UPDATE_COLS], kept], ignore_index=True)
        read_new_scans(session, df)
        _write(df.sort_values(["DATE", "SOURCE", "TITLE"], ascending=[False, True, True]), UPDATES_CSV)

    offers = _read(OFFERS_CSV, OFFER_COLS)
    for page, kind in OFFER_PAGES.items():
        rows = attempt(f"BSEC {kind} list", lambda: bsec_offers(session, page, kind))
        if rows:
            offers = pd.concat([pd.DataFrame(rows), offers], ignore_index=True)
    offers = offers.drop_duplicates(["COMPANY", "DATE"])
    if len(offers):
        _write(offers[OFFER_COLS].sort_values("DATE", ascending=False), OFFERS_CSV)
    STATUS_JSON.write_text(json.dumps(status, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("Regulatory: %d updates and %d offers stored; %d of %d sources read.",
             len(_read(UPDATES_CSV, UPDATE_COLS)), len(offers), sum(s["ok"] for s in status.values()), len(status))
    return status


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stored updates (with any English note in NOTE), offers, and source status."""
    updates, offers = _read(UPDATES_CSV, UPDATE_COLS), _read(OFFERS_CSV, OFFER_COLS)
    notes = _read(NOTES_CSV, ["URL", "NOTE"])
    updates["NOTE"] = updates["URL"].map(dict(zip(notes["URL"], notes["NOTE"]))).fillna("")
    status = json.loads(STATUS_JSON.read_text(encoding="utf-8")) if STATUS_JSON.exists() else {}
    return updates, offers, status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | regulatory | %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", force=True)
    result = update()
    sys.exit(0 if any(s["ok"] for s in result.values()) else 1)
