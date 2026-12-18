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


DASHBOARD_CSS = r"""
  :root {
    --bg:#090e17; --bg-grad:radial-gradient(1100px 420px at 15% -10%, rgba(56,189,248,.11), transparent 60%), radial-gradient(900px 380px at 85% -12%, rgba(34,197,94,.08), transparent 60%);
    --panel:#111827; --panel2:#182235; --panel3:#0c1320; --border:#24324a;
    --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e;
    --warn:#f59e0b; --bad:#ef4444; --chip:#1e293b; --shadow:0 8px 24px rgba(0,0,0,.28);
  }
  html[data-theme="light"] {
    --bg:#f3f6fb; --bg-grad:radial-gradient(1000px 400px at 15% -10%, rgba(2,132,199,.08), transparent 60%), radial-gradient(800px 360px at 85% -12%, rgba(22,163,74,.06), transparent 60%);
    --panel:#ffffff; --panel2:#f8fafc; --panel3:#f1f5f9; --border:#e2e8f0;
    --text:#0f172a; --muted:#64748b; --accent:#0284c7; --ok:#16a34a;
    --warn:#d97706; --bad:#dc2626; --chip:#f1f5f9; --shadow:0 6px 18px rgba(15,23,42,.06);
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); background-image:var(--bg-grad); color:var(--text); line-height:1.5; min-height:100vh; }
  .wrap { max-width:1360px; margin:0 auto; padding:20px 22px 48px; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px; padding-bottom:16px; border-bottom:1px solid var(--border); margin-bottom:16px; }
  .logo-dot { width:10px; height:10px; border-radius:50%; background:var(--accent); box-shadow:0 0 10px var(--accent); display:inline-block; }
  .pill { font-size:12px; padding:2px 10px; border-radius:999px; font-weight:600; background:var(--chip); border:1px solid var(--border); color:var(--muted); display:inline-flex; align-items:center; gap:5px; white-space:nowrap; }
  .pill.ok { color:#4ade80; border-color:rgba(34,197,94,.38); background:rgba(34,197,94,.12); }
  .pill.info { color:#38bdf8; border-color:rgba(56,189,248,.4); background:rgba(56,189,248,.12); }
  .pill.warn { color:#fbbf24; border-color:rgba(245,158,11,.42); background:rgba(245,158,11,.12); }
  .pill.bad { color:#f87171; border-color:rgba(239,68,68,.42); background:rgba(239,68,68,.12); }
  html[data-theme="light"] .pill.ok { color:#15803d; }
  html[data-theme="light"] .pill.info { color:#0369a1; }
  html[data-theme="light"] .pill.warn { color:#b45309; }
  html[data-theme="light"] .pill.bad { color:#b91c1c; }
  .pulse { width:7px; height:7px; border-radius:50%; background:currentColor; animation:pulse 1.8s infinite; }
  @keyframes pulse { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:.4; transform:scale(.8); } }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:9px; font-size:13px; color:var(--muted); }
  button.primary { background:linear-gradient(135deg,#0284c7,#0ea5e9); color:#fff; border-color:#0ea5e9; font-weight:600; }
  button.primary:disabled { opacity:.55; cursor:not-allowed; }
  .banner-err { background:rgba(239,68,68,.12); border:1px solid rgba(239,68,68,.42); color:var(--bad); padding:10px 14px; border-radius:10px; margin-bottom:14px; display:none; font-size:13px; }
  .hero { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; background:var(--panel); border:1px solid var(--border); border-left:4px solid var(--ok); border-radius:12px; padding:12px 16px; margin-bottom:16px; box-shadow:var(--shadow); font-size:13.5px; }
  .hero.tight { border-left-color:var(--warn); }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px 18px; box-shadow:var(--shadow); }
  .kpi-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
  .kpi-sub { font-size:12px; color:var(--muted); }
  .bar { height:8px; background:var(--panel3); border-radius:999px; overflow:hidden; margin-top:9px; border:1px solid var(--border); display:flex; }
  .bar-seg-a { height:100%; background:linear-gradient(90deg,#0284c7,#38bdf8); transition:width .35s; }
  .bar-seg-b { height:100%; background:#f59e0b; transition:width .35s; }
  .bar-ok { height:100%; background:linear-gradient(90deg,#38bdf8,#22c55e); transition:width .35s; }
  .sec-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin:20px 0 10px; }
  .sec-head h2 { margin:0; font-size:16px; font-weight:700; }
  .run-card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:18px; margin-bottom:14px; box-shadow:var(--shadow); }
  .run-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; padding-bottom:12px; border-bottom:1px solid var(--border); margin-bottom:14px; }
  .run-meta { display:flex; flex-wrap:wrap; align-items:center; gap:10px; font-size:12.5px; color:var(--muted); margin-top:4px; }
  .step:hover { transform:translateY(-1px); border-color:var(--accent); }
  .step.COMPLETE { border-color:rgba(34,197,94,.42); background:rgba(34,197,94,.08); }
  .step.RUNNING { border-color:rgba(56,189,248,.65); background:rgba(56,189,248,.11); }
  @media (max-width:940px) { .spot { grid-template-columns:1fr; } }
  .spot-metrics { display:grid; grid-template-columns:repeat(3,minmax(108px,1fr)); gap:9px; margin-top:12px; }
  @media (max-width:640px) { .spot-metrics { grid-template-columns:repeat(2,minmax(110px,1fr)); } }
  .mini-stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:8px 10px; }
  .mini-stat .k { font-size:11px; color:var(--muted); }
  .mini-stat .v { font-size:16px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }
  .mini-stat .s { font-size:11px; color:var(--muted); margin-top:2px; font-variant-numeric:tabular-nums; }
  .chart-box { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; position:relative; display:flex; flex-direction:column; justify-content:space-between; }
  .chart-head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; font-size:12px; color:var(--muted); margin-bottom:4px; }
  .legend { display:inline-flex; gap:10px; align-items:center; font-size:11px; }
  .lg-dot { width:8px; height:8px; border-radius:50%; display:inline-block; margin-right:4px; }
  .tooltip { position:absolute; pointer-events:none; background:var(--panel3); color:var(--text); border:1px solid var(--accent); border-radius:8px; padding:6px 9px; font-size:11.5px; box-shadow:var(--shadow); display:none; z-index:10; white-space:nowrap; }
  .tabs { display:flex; flex-wrap:wrap; gap:6px; border-bottom:1px solid var(--border); margin:20px 0 12px; padding-bottom:8px; }
  .tab-btn { background:transparent; border:1px solid transparent; color:var(--muted); padding:7px 14px; border-radius:9px; font-weight:600; font-size:13px; }
  .tab-btn.active { background:var(--panel); border-color:var(--border); color:var(--accent); box-shadow:var(--shadow); }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
  th, td { text-align:left; padding:10px 12px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; font-size:12px; background:var(--panel2); }
  .mono { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }
  summary { cursor:pointer; color:var(--muted); font-size:12.5px; }
  .toast { position:fixed; right:20px; bottom:20px; background:var(--panel2); color:var(--text); border:1px solid var(--accent); padding:9px 14px; border-radius:10px; font-size:13px; box-shadow:var(--shadow); opacity:0; transform:translateY(8px); transition:opacity .2s, transform .2s; pointer-events:none; z-index:50; }
  .toast.show { opacity:1; transform:translateY(0); }
  .skel { background:linear-gradient(90deg,var(--panel) 25%,var(--panel2) 50%,var(--panel) 75%); background-size:200% 100%; animation:shim 1.4s infinite; border-radius:12px; height:112px; border:1px solid var(--border); }
  @keyframes shim { 0% { background-position:200% 0; } 100% { background-position:-200% 0; } }
"""

DASHBOARD_UI = r"""
const $ = id => document.getElementById(id);
function showToast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2600);
}
function initDashboardChrome(key) {
  const applyTheme = theme => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(key + '_theme', theme);
    $('themeBtn').textContent = theme === 'light' ? '🌙 深色' : '☀️ 浅色';
  };
  applyTheme(localStorage.getItem(key + '_theme') || 'dark');
  $('themeBtn').onclick = () => applyTheme(document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light');
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('.tab-btn, .tab-pane').forEach(e => e.classList.remove('active'));
      btn.classList.add('active');
      $('tab-' + btn.dataset.tab).classList.add('active');
    };
  });
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function fmtNum(v) { return v == null ? '-' : Number(v).toLocaleString(); }
function fmtMae(v) { return typeof v === 'number' ? (v * 1000).toFixed(2) + ' meV' : '-'; }
function fmtDur(sec) {
  if (sec == null || sec < 0) return '-';
  const s = Math.round(sec), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2,'0')}m` : `${m}m ${String(r).padStart(2,'0')}s`;
}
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
                    page = page.replace("<style>", "<style>\n" + DASHBOARD_CSS, 1)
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
