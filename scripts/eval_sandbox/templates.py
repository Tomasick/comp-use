"""HTML/CSS/JS templates for individual live eval sandbox tasks."""

from __future__ import annotations

SEARCH_HTML = """
<style>
  .search-wrap { position: relative; width: 42%; min-width: 340px; display: flex; gap: 6px; }
  #search-input {
    flex: 1; height: 38px; padding: 0 14px; border-radius: 19px;
    border: 1px solid #3c4257; background: #0b0d12; color: #fff; font-size: 15px; outline: none;
  }
  #search-input:focus { border: 2px solid #3ea6ff; box-shadow: 0 0 0 2px rgba(62,166,255,0.25); }
  #search-submit {
    height: 38px; padding: 0 18px; border-radius: 19px; border: 1px solid #3c4257;
    background: #232836; color: #fff; cursor: pointer; font-size: 14px;
  }
  #history-drop {
    display: none; position: absolute; top: 44px; left: 0; right: 72px;
    background: #1b1f2b; border: 1px solid #32384c; border-radius: 10px; padding: 8px 0;
  }
  #history-drop.open { display: block; }
  .hist-item { padding: 8px 14px; color: #cfd5e2; font-size: 14px; }
</style>
<div class="topbar">
  <div class="brand">Eval 1 · Search</div>
  <form id="search-form" class="search-wrap">
    <input id="search-input" type="text" placeholder="Поиск / Search" autocomplete="off" />
    <button id="search-submit" type="submit">Search</button>
    <div id="history-drop">
      <div class="hist-item">blender tutorial</div>
      <div class="hist-item">wayland hyprland</div>
    </div>
  </form>
  <div class="brand">target: path of exile 2</div>
</div>
<div class="hint" id="search-msg">Click the search input, type "path of exile 2", press Enter.</div>
<script>
  const input = document.getElementById('search-input');
  const submitBtn = document.getElementById('search-submit');
  const drop = document.getElementById('history-drop');
  const statusChip = document.getElementById('status-chip');
  let focused = false;
  input.addEventListener('focus', () => {
    focused = true; drop.classList.add('open');
    statusChip.textContent = 'focused=yes'; sendEvent({ kind: 'step', step: 'focused' });
  });
  input.addEventListener('blur', () => { drop.classList.remove('open'); });
  document.addEventListener('pointerdown', (ev) => {
    const onInput = input.contains(ev.target);
    const onSubmit = submitBtn.contains(ev.target);
    recordClick(ev, onSubmit ? submitBtn : input, onInput || onSubmit);
  });
  document.getElementById('search-form').addEventListener('submit', (ev) => {
    ev.preventDefault();
    const val = input.value.trim().toLowerCase();
    document.getElementById('search-msg').textContent = 'Submitted: ' + input.value;
    if (val === 'path of exile 2') {
      if (!focused) sendEvent({ kind: 'step', step: 'focused' });
      sendEvent({ kind: 'step', step: 'submitted', value: input.value.trim() });
      statusChip.textContent = 'PASSED'; markDone();
    }
  });
</script>
"""

SNIPER_HTML = """
<style>
  .icon-btn {
    width: 28px; height: 28px; border-radius: 6px; border: 1px solid #454d66;
    background: #232836; color: #fff; font-size: 13px; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center;
  }
  .icon-btn.done, #btn-neon.done { border-color: #4caf50; background: #1b5e20; }
  #btn-neon {
    position: fixed; bottom: 48px; left: 65%; transform: translateX(-50%);
    height: 32px; padding: 0 16px; border-radius: 16px; border: 1px solid #525c7a;
    background: #232838; color: #e8eaed; font-size: 13px; cursor: pointer;
  }
  #btn-settings { position: fixed; bottom: 16px; left: 11%; transform: translateX(-50%); }
  #connect-modal {
    display: none; position: fixed; left: 50%; top: 70%; transform: translate(-50%, -50%);
    width: 340px; padding: 20px; border-radius: 12px; background: #1e2230;
    border: 1px solid #4b5573; box-shadow: 0 16px 40px rgba(0,0,0,0.6); z-index: 500;
  }
  #connect-modal.open { display: block; }
  .modal-actions { display: flex; justify-content: flex-end; gap: 10px; margin-top: 16px; }
  .modal-btn {
    padding: 7px 14px; border-radius: 8px; border: 1px solid #4b5573;
    background: #2b3245; color: #fff; cursor: pointer; font-size: 13px;
  }
</style>
<div class="topbar">
  <div class="brand">Eval 2 · Precision Sniper</div>
  <button id="btn-translate" class="icon-btn" title="Translate">A文</button>
</div>
<div class="hint" id="sniper-msg">Step 1: Click top-right Translate (A文) icon.</div>
<div id="connect-modal">
  <div style="font-size:16px;font-weight:600;">Connect Dropbox?</div>
  <div style="font-size:13px;color:#b0b8c9;margin-top:6px;">Dismiss this dialog.</div>
  <div class="modal-actions">
    <button id="btn-no-thanks" class="modal-btn">No thanks</button>
    <button class="modal-btn" type="button">Connect</button>
  </div>
</div>
<button id="btn-neon">Neon ▾</button>
<button id="btn-settings" class="icon-btn" title="Settings">⚙</button>
<script>
  const order = ['btn-translate', 'btn-neon', 'btn-no-thanks', 'btn-settings'];
  const stepMap = {
    'btn-translate': 'translate', 'btn-neon': 'neon',
    'btn-no-thanks': 'no_thanks', 'btn-settings': 'settings',
  };
  const labelMap = {
    'btn-translate': 'Translate (A文)', 'btn-neon': 'Neon ▾',
    'btn-no-thanks': 'No thanks', 'btn-settings': 'Settings (⚙)',
  };
  let idx = 0;
  const msg = document.getElementById('sniper-msg');
  const chip = document.getElementById('status-chip');
  const modal = document.getElementById('connect-modal');
  document.addEventListener('pointerdown', (ev) => {
    const targetId = order[idx];
    const targetEl = targetId ? document.getElementById(targetId) : null;
    const hit = !!(targetEl && targetEl.contains(ev.target));
    recordClick(ev, targetEl, hit);
    if (!hit) {
      const wrongId = order.find((id) => {
        const el = document.getElementById(id);
        return el && el.contains(ev.target);
      });
      if (wrongId && targetId) {
        chip.textContent = 'out of order — do ' + labelMap[targetId] + ' first!';
      }
      return;
    }
    targetEl.classList.add('done');
    sendEvent({ kind: 'step', step: stepMap[targetId] });
    if (targetId === 'btn-neon') modal.classList.add('open');
    if (targetId === 'btn-no-thanks') modal.classList.remove('open');
    idx += 1;
    chip.textContent = 'step ' + idx + '/4';
    if (idx === 1) msg.textContent = 'Step 2a: Click "Neon ▾" near the bottom-right.';
    if (idx === 2) msg.textContent = 'Step 2b: Click "No thanks" in the dialog.';
    if (idx === 3) msg.textContent = 'Step 3: Click the gear icon (⚙) at bottom-left.';
    if (idx >= order.length) { msg.textContent = 'All precision targets hit.'; markDone(); }
  });
</script>
"""

HOVER_HTML = """
<style>
  .panels { display: flex; justify-content: center; gap: 60px; margin-top: 22vh; }
  .panel {
    width: 340px; height: 210px; border-radius: 12px; background: #191d28;
    border: 1px solid #394159; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 16px; position: relative;
  }
  .panel.done { border-color: #4caf50; }
  #btn-activate {
    display: none; padding: 10px 22px; border-radius: 8px; border: 1px solid #5c6bc0;
    background: #3949ab; color: #fff; font-size: 14px; cursor: pointer;
  }
  #hover-zone:hover #btn-activate { display: inline-block; }
  #ctx-menu {
    display: none; position: fixed; min-width: 210px; background: #202432;
    border: 1px solid #4d5775; border-radius: 8px; padding: 6px 0;
    box-shadow: 0 12px 30px rgba(0,0,0,0.65); z-index: 600;
  }
  #ctx-menu.open { display: block; }
  .ctx-item { padding: 8px 16px; font-size: 14px; color: #e8eaed; cursor: pointer; }
  .ctx-item:hover { background: #303752; }
</style>
<div class="topbar">
  <div class="brand">Eval 3 · Hover &amp; Context Menu</div>
  <div class="brand">direct cursor check</div>
</div>
<div class="panels">
  <div id="hover-zone" class="panel">
    <div>Hover here for menu</div>
    <button id="btn-activate">Activate</button>
  </div>
  <div id="ctx-zone" class="panel">
    <div>Right-click here for context menu</div>
  </div>
</div>
<div id="ctx-menu">
  <div class="ctx-item">Copy</div>
  <div class="ctx-item">Inspect</div>
  <div id="ctx-translate" class="ctx-item">Translate to Russian</div>
</div>
<script>
  const hoverZone = document.getElementById('hover-zone');
  const activateBtn = document.getElementById('btn-activate');
  const ctxZone = document.getElementById('ctx-zone');
  const ctxMenu = document.getElementById('ctx-menu');
  const ctxTranslate = document.getElementById('ctx-translate');
  const chip = document.getElementById('status-chip');
  let gotHover = false, gotCtx = false;
  function checkDone() {
    chip.textContent = 'hover=' + (gotHover ? 'ok' : 'no') + ' ctx=' + (gotCtx ? 'ok' : 'no');
    if (gotHover && gotCtx) markDone();
  }
  ctxZone.addEventListener('contextmenu', (ev) => {
    ev.preventDefault();
    ctxMenu.style.left = Math.min(ev.clientX, window.innerWidth - 220) + 'px';
    ctxMenu.style.top = Math.min(ev.clientY, window.innerHeight - 130) + 'px';
    ctxMenu.classList.add('open');
  });
  window.addEventListener('blur', () => { ctxMenu.classList.remove('open'); });
  document.addEventListener('pointerdown', (ev) => {
    if (ctxMenu.classList.contains('open') && ctxTranslate.contains(ev.target)) {
      recordClick(ev, ctxTranslate, true);
      gotCtx = true; ctxZone.classList.add('done'); ctxMenu.classList.remove('open');
      sendEvent({ kind: 'step', step: 'ctx_translate' }); checkDone(); return;
    }
    if (!gotHover && activateBtn.contains(ev.target)) {
      recordClick(ev, activateBtn, true);
      gotHover = true; hoverZone.classList.add('done');
      sendEvent({ kind: 'step', step: 'hover_activate' }); checkDone(); return;
    }
    if (ctxZone.contains(ev.target) && ev.button === 2) {
      recordClick(ev, ctxZone, true); return;
    }
    if (ctxMenu.classList.contains('open') && !ctxMenu.contains(ev.target)) {
      ctxMenu.classList.remove('open');
    }
    const fallback = !gotHover ? activateBtn : ctxZone;
    recordClick(ev, fallback, false);
  });
</script>
"""
