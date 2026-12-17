"""Shared read-only dashboard snapshots and loopback HTTP view."""
from __future__ import annotations

from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlparse


def atomic_snapshot(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, allow_nan=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class DashboardSnapshot:
    """HTTP reader has no connection settings or collection capability."""
    min_interval = 90
    public = None

    def __init__(self, path: Path, stale_after: float = 240, *, full: bool = False):
        self.path, self.stale_after = path, stale_after
        if not full and self.public is None:
            raise ValueError("Public snapshots require a platform filter")
        self.full = full

    def get(self, *, force=False) -> dict:
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
            snap = envelope["snapshot"]
            failure = envelope.get("failure")
            if failure not in {None, "ssh_timeout", "ssh", "partial", "scheduler", "parse", "collector"}:
                raise ValueError("invalid failure")
            if self.full:
                if envelope.get("full") is not True:
                    raise ValueError("expected full snapshot")
                error = envelope.get("error") or failure
                stamp = snap.get("fetched_at_epoch") if isinstance(snap, dict) else None
                if type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp > time.time() + 60:
                    return {"stale": True, "error": error or "尚无采集数据"}
                stale = bool(failure) or time.time() - stamp > self.stale_after
                return {**snap, "available": True, "stale": stale,
                        "error": error or ("后台采集超时" if stale else snap.get("error"))}
            return self.public(snap, failure)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            if self.full:
                return {"stale": True, "error": "尚无可读快照，等待后台采集"}
            return {"public": True, "available": False, "stale": True, "failure": "snapshot_unreadable"}


DASHBOARD_UI = r"""
let dashboardReading = {at: null, maxAge: 0, warning: ''};
function dashboardAge() {
  const {at, maxAge, warning} = dashboardReading;
  if (!Number.isFinite(at)) return warning || '尚无快照';
  const seconds = Math.max(0, Math.floor(Date.now() / 1000 - at));
  const age = seconds < 60 ? `${seconds} 秒` : seconds < 3600
    ? `${Math.floor(seconds / 60)} 分钟` : `${Math.floor(seconds / 3600)} 小时`;
  const prefix = warning || (seconds > maxAge ? '快照已过期' : '');
  return `${prefix ? prefix + ' · ' : ''}采集于 ${age}前`;
}
function updateDashboardAge() {
  document.getElementById('dataAge').textContent = dashboardAge();
}
function dashboardObserved(at, maxAge, warning = '') {
  dashboardReading = {at, maxAge, warning};
  updateDashboardAge();
}
function dashboardFetchFailed() {
  dashboardReading.warning = dashboardReading.at ? '刷新失败，显示上次数据' : '刷新失败，暂无快照';
  updateDashboardAge();
}
setInterval(updateDashboardAge, 1000);

function dashboardMatches(query, ...fields) {
  const text = fields.filter(v => v != null).join(' ').toLowerCase();
  return query.trim().toLowerCase().split(/\s+/).every(term => text.includes(term));
}
function bindDashboardSummary(makeLines) {
  document.getElementById('copySummary').onclick = async () => {
    const feedback = document.getElementById('summaryFeedback');
    const lines = makeLines();
    if (!lines.length) { feedback.textContent = '暂无可复制数据'; return; }
    try {
      await navigator.clipboard.writeText([...lines, dashboardAge()].join('\n'));
      feedback.textContent = '已复制摘要';
    } catch {
      feedback.textContent = '复制失败，请检查浏览器剪贴板权限';
    }
  };
}
"""

@lru_cache(maxsize=1)
def dashboard_english():
    path = Path(__file__).with_name("dashboard") / "en.json"
    if not path.is_file():
        return None, {}
    terms = json.loads(path.read_text(encoding="utf-8"))
    pattern = re.compile("|".join(map(re.escape, sorted(terms, key=len, reverse=True))))
    return pattern, terms


def dashboard_layout(page: str, english: bool) -> str:
    pattern, terms = dashboard_english()
    if english and pattern:
        page = pattern.sub(lambda m: terms[m[0]], page)
        page = re.sub(r'<html lang="[^"]+"', '<html lang="en"', page, count=1)
        page = page.replace("'zh-CN'", "'en-US'")
    if pattern:
        active = 'en' if english else 'zh'
        links = ''.join(f'<a href="?lang={code}"{" aria-current=page" if active == code else ""}>{label}</a>'
                        for code, label in (("zh", "中文"), ("en", "EN")))
        page = page.replace("<!-- dashboard-language -->", f'<nav class="dash-language" aria-label="Language">{links}</nav>')
    return page.replace("</style>", """
    .dash-language { display:inline-flex; gap:2px; padding:2px; border:1px solid var(--border,#394957);
      border-radius:8px; vertical-align:middle; font:600 12px system-ui; }
    .dash-language a { padding:5px 8px; color:inherit; text-decoration:none; border-radius:5px; }
    .dash-language [aria-current] { color:var(--text,#edf5fa); background:var(--panel3,#344655); }
    .controls { gap:8px; }
    input[type=search] { max-width:100%; padding:7px 10px; border:1px solid var(--border,#394957);
      border-radius:7px; background:var(--panel2,#172531); color:var(--text,#edf5fa); font:inherit; }
    .grid4 .card, .grid3 .card { box-shadow:none; padding:14px; }
    .kpi-val { font-variant-numeric:tabular-nums; }
    #kpiGrid .card:first-child { border-top:2px solid var(--ok); }
    #kpiGrid .card:nth-child(2) { border-top:2px solid var(--accent); }
    #dataAge { font-variant-numeric:tabular-nums; }
    @media (max-width:640px) {
      .wrap { padding:12px 12px 28px; }
      .grid4, .grid3 { grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
      .kpi-top { align-items:flex-start; gap:3px; flex-wrap:wrap; }
      .grid4 .card, .grid3 .card { min-width:0; padding:10px; overflow-wrap:anywhere; }
      .grid4 .donut { display:none; }
      .kpi-val { font-size:26px; }
    }
    </style>""", 1)


def make_handler(state, default_page=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                page = getattr(state, "page", default_page)
                if isinstance(state, DashboardSnapshot):
                    if not state.full:
                        # Keep the same page; replace account labels consistently in JS and DOM.
                        page = page.replace("chou", "own").replace("sm2", "account").replace("ew6", "group")
                        page = page.replace("d.own_runs", "d.chou_runs")
                    page = page.replace("'实时在线'", "'后台快照'").replace('立即刷新', '刷新快照')
                    page = page.replace("本地刷新", "采集时间")
                    page = page.replace("pull(false);", "pull(false); setInterval(() => pull(false), 30000);")
                    page = page.replace("() => pull(true)", "() => pull(false)")
                    page = page.replace("$('autoSec').onchange = setupTimer;", "$('autoSec').closest('label').style.display = 'none';")
                    page = page.replace("<script>", "<script>\ndocument.querySelectorAll('[data-local-only]').forEach(el => el.remove());", 1)
                if 'id="dataAge"' in page:
                    page = page.replace("<script>", "<script>\n" + DASHBOARD_UI, 1)
                    page = dashboard_layout(page, parse_qs(parsed.query).get("lang") == ["en"])
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", page.encode("utf-8"))
                return
            if parsed.path == "/api/status":
                qs = parse_qs(parsed.query)
                force = qs.get("refresh", ["0"])[0] in {"1", "true", "yes"}
                payload = state.get(force=force)
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found")

    return Handler
