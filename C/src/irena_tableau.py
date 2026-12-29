"""IRENA Tableau Public dashboard extractor.

IRENA publishes its statistics through embedded Tableau Public dashboards that
are not directly downloadable. This module implements the vizql session
protocol used by public.tableau.com:

  1. open the viz page in a real browser (Playwright) so the session boots;
  2. capture the ``bootstrapSession`` request to recover the session id;
  3. POST ``commands/tabdoc/get-summary-data`` per worksheet to pull the
     full tabular data behind each chart.

The returned JSON is parsed into tidy ``pandas`` data frames.
"""

from __future__ import annotations

import json
import pathlib
import re
import time
from typing import Dict, Iterable, List, Optional

import pandas as pd

VIZQL_ROOT = "https://public.tableau.com/vizql"

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Session handling
# ---------------------------------------------------------------------------

class TableauSession:
    """A live Playwright browser context holding an authenticated vizql session."""

    def __init__(self, playwright, headless: bool = True):
        self._browser = playwright.chromium.launch(headless=headless)
        self._context = self._browser.new_context(
            user_agent=BROWSER_UA, locale="en-US",
        )
        self.page = self._context.new_page()
        self._requests: List[str] = []
        self.page.on("request", self._on_request)

    def _on_request(self, req):
        self._requests.append(req.url)

    def close(self):
        self._browser.close()

    # -- public API ---------------------------------------------------------

    def open_viz(self, viz_url: str, wait_s: float = 15.0) -> Dict[str, str]:
        """Open a viz and return session metadata extracted from network traffic."""
        self._requests.clear()
        self.page.goto(viz_url, wait_until="domcontentloaded", timeout=90_000)
        page.wait_for_timeout(int(wait_s * 1000))
        return self._session_info()

    def _session_info(self) -> Dict[str, str]:
        boot = [u for u in self._requests if "bootstrapSession/sessions/" in u]
        if not boot:
            raise RuntimeError("no bootstrapSession request captured; session did not start")
        url = boot[0]
        m = re.search(r"bootstrapSession/sessions/([0-9A-Fa-f\-:]+)", url)
        sid = m.group(1) if m else ""
        m2 = re.search(r"/vizql/(w/[^/]+/v/[^/]+)/", url)
        path = m2.group(1) if m2 else ""
        return {"session_id": sid, "vizql_path": path, "bootstrap_url": url}

    def post_command(self, vizql_path: str, session_id: str, command: str,
                     fields: Dict[str, str]):
        """POST a tabdoc command with multipart form fields (shares cookies)."""
        url = f"{VIZQL_ROOT}/{vizql_path}/sessions/{session_id}/commands/tabdoc/{command}"
        resp = self._context.request.post(
            url, timeout=120_000,
            multipart={k: {"content-type": "text/plain", "body": v}
                       for k, v in fields.items()},
        )
        body = resp.text()
        try:
            return resp.status, json.loads(body)
        except Exception:
            return resp.status, {"_raw": body[:2000]}


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------

def parse_vizql_records(raw: str) -> List[dict]:
    """Parse the ``<char-length>;<json>`` vizql record stream."""
    records: List[dict] = []
    s = raw
    i, n = 0, len(s)
    while i < n:
        j = s.find(";", i)
        if j < 0:
            break
        head = s[i:j]
        if not head.isdigit():
            i = j + 1
            continue
        chunk = s[j + 1:j + 1 + int(head)]
        try:
            records.append(json.loads(chunk))
        except Exception:
            pass
        i = j + 1 + int(head)
    return records


def sheets_of_bootstrap(records: Iterable[dict]) -> List[str]:
    """Worksheet names belonging to the dashboard, from the bootstrap records."""
    names: List[str] = []
    for rec in records:
        wbpm = (rec.get("worldUpdate", {})
                .get("applicationPresModel", {})
                .get("workbookPresModel", {}))
        for info in wbpm.get("sheetsInfo", []):
            if isinstance(info, dict) and info.get("sheet"):
                names.append(info["sheet"])
    return names


def dashboard_name_of_bootstrap(records: Iterable[dict]) -> Optional[str]:
    for rec in records:
        wbpm = (rec.get("worldUpdate", {})
                .get("applicationPresModel", {})
                .get("workbookPresModel", {}))
        for info in wbpm.get("sheetsInfo", []):
            if isinstance(info, dict) and info.get("isDashboard"):
                return info.get("sheet")
    return None


def summary_response_to_frame(resp_json: dict) -> pd.DataFrame:
    """Convert a get-summary-data response into a tidy data frame."""
    # The response stores columns under different keys across versions.
    cols = None
    for key in ("vDataColumns", "dataColumns", "columns"):
        if isinstance(resp_json, dict) and key in resp_json:
            cols = resp_json[key]
            break
    if cols is None and isinstance(resp_json, dict):
        # nested: {"presModelHolder": {...}} or {"data": {...}}
        for sub in resp_json.values():
            if isinstance(sub, dict):
                for key in ("vDataColumns", "dataColumns", "columns"):
                    if key in sub:
                        cols = sub[key]
                        break
            if cols is not None:
                break
    if cols is None:
        return pd.DataFrame()

    headers, values = [], []
    for c in cols:
        if isinstance(c, dict):
            label = (c.get("fieldCaption") or c.get("fieldName")
                     or c.get("header") or c.get("name") or "")
            headers.append(str(label))
            values.append(c.get("dataValues", []))
        else:
            headers.append(str(c))
            values.append([])
    if not values:
        return pd.DataFrame()
    n = max(len(v) for v in values)
    data = {h: list(v) + [None] * (n - len(v)) for h, v in zip(headers, values)}
    return pd.DataFrame(data)


def fetch_dashboard(pw, viz_url: str, out_dir: pathlib.Path,
                    wait_s: float = 15.0) -> Dict[str, pd.DataFrame]:
    """Fetch every worksheet of one IRENA Tableau dashboard.

    Stores raw JSON next to the parsed frames for provenance.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = TableauSession(pw)
    try:
        meta = sess.open_viz(viz_url, wait_s=wait_s)
        # parse bootstrap body captured earlier from network? fallback: use the
        # captured request URLs only; worksheet list comes from a bootstrap dump.
        # We capture the bootstrap response through a response handler:
        raise RuntimeError("use fetch_dashboard_full instead")
    finally:
        sess.close()


def fetch_dashboard_full(playwright, viz_url: str, out_dir: pathlib.Path,
                         wait_s: float = 15.0,
                         worksheet_hint: Optional[List[str]] = None,
                         max_rows: int = 100_000) -> Dict[str, pd.DataFrame]:
    """Full fetch: capture bootstrap JSON + issue get-summary-data per worksheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    boot_body: dict = {}

    browser = playwright.chromium.launch(headless=True)
    ctx = browser.new_context(user_agent=BROWSER_UA, locale="en-US")
    page = ctx.new_page()

    def on_response(resp):
        if "bootstrapSession" in resp.url:
            try:
                boot_body["raw"] = resp.body()
            except Exception:
                pass

    page.on("response", on_response)
    page.goto(viz_url, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(int(wait_s * 1000))

    raw = boot_body.get("raw", b"")
    print(f"  bootstrap body bytes: {len(raw)}")
    records = parse_vizql_records(raw.decode("utf-8", "replace")) if raw else []
    print(f"  bootstrap records: {len(records)}")
    dashboard = dashboard_name_of_bootstrap(records)
    sheets = worksheet_hint or [
        s for s in sheets_of_bootstrap(records)
        if s and s != dashboard and not s.startswith(("Icon_", "Text_"))
    ]
    meta = {}
    for rec in records:
        if isinstance(rec, dict) and rec.get("newSessionId"):
            meta["session_id"] = rec["newSessionId"]
            break
    m2 = re.search(r"/views/([^/]+)/([^/?\s]+)", viz_url)
    meta["vizql_path"] = f"w/{m2.group(1)}/v/{m2.group(2)}" if m2 else ""
    (out_dir / "_bootstrap.json").write_text(
        json.dumps({"viz_url": viz_url, "dashboard": dashboard,
                    "sheets": sheets, **meta}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    if raw:
        (out_dir / "_bootstrap.bin").write_bytes(raw)

    frames: Dict[str, pd.DataFrame] = {}
    if meta.get("session_id") and meta.get("vizql_path"):
        for sheet in sheets:
            status, payload = _post_summary(
                ctx, meta["vizql_path"], meta["session_id"], sheet,
                dashboard or sheet, max_rows)
            (out_dir / f"summary_{_safe(sheet)}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            if isinstance(payload, dict):
                frame = summary_response_to_frame(payload)
                frames[sheet] = frame
                print(f"  [{sheet}] status={status} shape={frame.shape}")
            else:
                print(f"  [{sheet}] status={status} non-json")
    browser.close()
    return frames


def _post_summary(ctx, vizql_path, session_id, worksheet, dashboard, max_rows):
    url = (f"{VIZQL_ROOT}/{vizql_path}/sessions/{session_id}"
           f"/commands/tabdoc/get-summary-data")
    visual = json.dumps({"worksheet": worksheet, "dashboard": dashboard,
                         "flipboardZoneId": 0, "storyPointId": 0})
    resp = ctx.request.post(
        url, timeout=120_000,
        multipart={
            "maxRows": str(max_rows),
            "visualIdPresModel": visual,
        },
    )
    try:
        return resp.status, resp.json()
    except Exception:
        return resp.status, {"_raw": resp.text()[:2000]}


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


if __name__ == "__main__":
    import sys

    from playwright.sync_api import sync_playwright

    url = sys.argv[1]
    out = pathlib.Path(sys.argv[2])
    with sync_playwright() as pw:
        fetch_dashboard_full(pw, url, out)



