"""Interactive HTML/CSS/JS sandbox pages for live computer-use evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.eval_sandbox.templates import HOVER_HTML, SEARCH_HTML, SNIPER_HTML


@dataclass(frozen=True, slots=True)
class EvalTaskSpec:
    """Definition of one live browser sandbox task."""

    name: str
    title: str
    prompt: str
    required_steps: tuple[str, ...]


TASK_ORDER: tuple[str, ...] = ("search", "sniper", "hover_menu")

EVAL_TASKS: dict[str, EvalTaskSpec] = {
    "search": EvalTaskSpec(
        name="search",
        title="Eval 1: Search & Focus",
        prompt=(
            'Click the search input at the top of the page, type "path of exile 2", '
            "and press Enter to submit. Emit done! as soon as the green PASSED banner appears."
        ),
        required_steps=("focused", "submitted"),
    ),
    "sniper": EvalTaskSpec(
        name="sniper",
        title="Eval 2: Small Icons & Bottom Y",
        prompt=(
            "Complete 3 steps in order on this page: "
            '1) click the small top-right "Translate" icon button, '
            '2) click the "Neon" button near the bottom-right and then click "No thanks" '
            "in the popup dialog, "
            "3) click the small gear icon in the bottom-left corner. "
            "Emit done! when the green PASSED banner appears."
        ),
        required_steps=("translate", "neon", "no_thanks", "settings"),
    ),
    "hover_menu": EvalTaskSpec(
        name="hover_menu",
        title="Eval 3: Hover & Context Menu",
        prompt=(
            "Complete 2 steps on this page: "
            '1) move the mouse over "Hover here for menu" to reveal the "Activate" button '
            'and click "Activate", '
            '2) right-click inside "Right-click here for context menu" and click '
            '"Translate to Russian" in the context menu. '
            "Emit done! when the green PASSED banner appears."
        ),
        required_steps=("hover_activate", "ctx_translate"),
    ),
}

_BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: #0f1117; color: #e8eaed;
  font-family: system-ui, -apple-system, sans-serif;
  height: 100vh; overflow: hidden; user-select: none;
}
.topbar {
  height: 56px; display: flex; align-items: center; justify-content: space-between;
  padding: 0 20px; background: #161922; border-bottom: 1px solid #2b3040;
}
.brand { font-size: 15px; font-weight: 600; color: #9aa0a6; }
#done-banner {
  display: none; position: fixed; top: 68px; left: 50%; transform: translateX(-50%);
  padding: 10px 28px; border-radius: 10px; background: #1b5e20; color: #e8f5e9;
  font-size: 18px; font-weight: 700; border: 2px solid #4caf50; z-index: 900;
}
#done-banner.show { display: block; }
.status-chip {
  position: fixed; top: 68px; right: 20px; background: #1c202c;
  border: 1px solid #30374a; border-radius: 8px; padding: 8px 12px;
  font-size: 13px; color: #b0b8c9;
}
.hint { text-align: center; margin-top: 18vh; color: #9aa0a6; font-size: 16px; }
"""

_SHARED_JS = """
const TASK = document.body.dataset.task;
function sendEvent(payload) {
  fetch('/api/event', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ task: TASK, ...payload }),
    keepalive: true,
  }).catch(() => {});
}
function recordClick(ev, targetEl, hit) {
  let dx_px = null, dy_px = null, dx_norm = null, dy_norm = null, target_id = null;
  if (targetEl) {
    const r = targetEl.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    dx_px = Math.round((ev.clientX - cx) * 10) / 10;
    dy_px = Math.round((ev.clientY - cy) * 10) / 10;
    dx_norm = Math.round(((ev.clientX - cx) / Math.max(1, window.innerWidth)) * 10000) / 10;
    dy_norm = Math.round(((ev.clientY - cy) / Math.max(1, window.innerHeight)) * 10000) / 10;
    target_id = targetEl.id || null;
  }
  sendEvent({
    kind: 'click', hit, dx_px, dy_px, dx_norm, dy_norm,
    target_id, has_focus: document.hasFocus(), button: ev.button,
  });
}
function markDone() {
  document.getElementById('done-banner').classList.add('show');
  sendEvent({ kind: 'complete' });
}
window.addEventListener('blur', () => sendEvent({ kind: 'blur' }));
setInterval(async () => {
  try {
    const r = await fetch('/api/next?current=' + encodeURIComponent(TASK));
    const d = await r.json();
    if (d && d.switch && d.task) {
      window.location.href = '/task/' + encodeURIComponent(d.task);
    }
  } catch (_e) {}
}, 250);
requestAnimationFrame(() => sendEvent({ kind: 'ready' }));
"""

_BODIES: dict[str, str] = {
    "search": SEARCH_HTML,
    "sniper": SNIPER_HTML,
    "hover_menu": HOVER_HTML,
}


def render_task_page(name: str) -> str:
    """Return full HTML document for sandbox task `name`."""
    if name not in _BODIES:
        raise KeyError(f"unknown eval task: {name!r}")
    title = EVAL_TASKS[name].title
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{title}</title><style>{_BASE_CSS}</style></head>"
        f"<body data-task='{name}'>"
        "<div id='done-banner'>PASSED</div>"
        "<div id='status-chip' class='status-chip'>ready</div>"
        f"{_BODIES[name]}"
        f"<script>{_SHARED_JS}</script>"
        "</body></html>"
    )
