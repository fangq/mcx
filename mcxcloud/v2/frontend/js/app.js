// @ts-check
import { $, $$, downloadLink, encodeStateToUrl, decodeStateFromUrl } from './util.js';
import { fetchSchema } from './api.js';
import { state, subscribe } from './state.js';
import { initEditor, setEditorValue } from './editor.js';
import { initPreview, drawPreview, drawSerial } from './preview.js';
import { initRun } from './run.js';
import { initLibrary } from './library.js';
import { initLlm } from './llm.js';

let previewReady = false;
// drawSerial when the input doc last changed (null = unchanged since load). Opening Preview
// redraws only if nothing was drawn since then: a doc loaded from the LLM tab, the JSON tab
// or the Create form used to leave the PREVIOUS scene on screen (the tab drew only once, on
// first open). A draw since the change -- the output render, or library.js drawing the entry
// it just loaded -- is left alone.
let docChangedAt = null;

/**
 * Drop fields that only mean something to the mesh engines from the schema this
 * MCX-only frontend renders.
 *
 * The schema is fetched from the API at runtime, and that backend is shared with the
 * mesh-enabled deployment — so it advertises Session.Engine, the MMC/Redbird solver
 * selector. Rendering it here would offer a "Solver" dropdown that does nothing useful:
 * this UI cannot build a tetrahedral-mesh domain, and detectEngine only reads Engine when
 * the doc actually carries one. Strip it rather than confuse people with a dead control.
 *
 * Deliberately narrow: mutating a copy, and only removing keys we know are mesh-only, so a
 * schema change on the backend can add fields here without this quietly swallowing them.
 * @param {any} schema @returns {any}
 */
function stripMeshOnly(schema) {
  const s = JSON.parse(JSON.stringify(schema));
  const ses = s?.properties?.Session?.properties;
  if (ses) delete ses.Engine;
  return s;
}

/** @param {string} name */
function showTab(name) {
  $$('#tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
  $$('.tab').forEach((s) => s.classList.toggle('active', s.id === 'tab-' + name));
  document.body.classList.toggle('preview-full', name === 'preview'); // let Preview use the full window width
  if (name === 'preview') window.dispatchEvent(new Event('resize'));   // canvas reflows to the new width
  if (name === 'preview' && !previewReady) {
    initPreview(); // canvas has real dimensions only once visible
    previewReady = true;
    if (state.doc) drawPreview(state.doc);
  } else if (name === 'preview' && state.doc && docChangedAt !== null && docChangedAt === drawSerial) {
    drawPreview(state.doc); // the input changed and nothing was drawn since
  }
}

function wireTabs() {
  // one delegated handler for the top nav, the home-page tiles, and the logo — anything
  // carrying data-tab (closest() so clicks on inner <svg>/<span> still resolve)
  document.body.addEventListener('click', (e) => {
    const el = /** @type {HTMLElement} */ (e.target).closest('[data-tab]');
    if (el && el.dataset.tab) showTab(el.dataset.tab);
  });
}

function wireJsonTab() {
  // reflect editor state into the JSON textarea + validity badge
  subscribe((key) => {
    if (key === 'doc') docChangedAt = drawSerial; // Preview redraws on next open (see showTab)
    if (key === 'doc' || key === 'valid') {
      /** @type {HTMLTextAreaElement} */ ($('#json-text')).value = state.doc ? JSON.stringify(state.doc, null, 2) : '';
      const badge = $('#json-valid');
      badge.textContent = state.valid ? 'valid' : 'invalid';
      badge.className = 'badge ' + (state.valid ? 'ok' : 'bad');
      if (state.doc) downloadLink($('#json-download'), JSON.stringify(state.doc, null, 2), 'mcxinput.json');
    }
  });
  $('#json-update').addEventListener('click', () => {
    try {
      setEditorValue(JSON.parse(/** @type {HTMLTextAreaElement} */ ($('#json-text')).value));
    } catch (err) {
      alert('invalid JSON: ' + (/** @type {Error} */ (err)).message);
    }
  });
}

function wirePreviewButtons() {
  $('#draw-input').addEventListener('click', () => { if (state.doc) { showTab('preview'); drawPreview(state.doc); } });
  $('#draw-output').addEventListener('click', () => { if (state.output) { showTab('preview'); drawPreview(state.output); } });
}

function wireAutoOutput() {
  // when a job's output arrives, show it in Preview and download the .jnii automatically
  // (no need to click "Draw Output" or the download link)
  subscribe((key) => {
    if (key !== 'output' || !state.output) return;
    showTab('preview');
    drawPreview(state.output);
    // download links are populated (Run tab + Preview panel); the user clicks to save —
    // do NOT auto-download.
  });
}

function wireThemes() {
  const apply = (t) => {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('mcx.theme', t); } catch { /* ignore */ }
    $$('#themes .theme-btn').forEach((b) => b.classList.toggle('active', b.dataset.theme === t));
  };
  $$('#themes .theme-btn').forEach((b) => b.addEventListener('click', () => apply(/** @type {string} */ (b.dataset.theme))));
  let saved = 'ocean';
  try { saved = localStorage.getItem('mcx.theme') || 'ocean'; } catch { /* ignore */ }
  apply(saved);
}

function wireActions() {
  // Reset: reload with the default example (drops any ?data= state)
  $('#btn-reset').addEventListener('click', () => { window.location.href = window.location.pathname; });
  // Link: copy a shareable URL that carries the current input (gzip+base64 via pako)
  $('#btn-link').addEventListener('click', async () => {
    if (!state.doc) { alert('Load or create a simulation first.'); return; }
    const url = window.location.origin + window.location.pathname + '?tab=preview&data=' + encodeURIComponent(encodeStateToUrl(state.doc));
    try { await navigator.clipboard.writeText(url); alert('Shareable link copied to clipboard.'); }
    catch { window.prompt('Copy this shareable link:', url); }
  });
}

// On load, honor ?data= (a shared input) and ?tab= (open a tab).
function parseUrl() {
  const p = new URLSearchParams(window.location.search);
  const d = p.get('data');
  let doc = null;
  if (d) {
    try { doc = decodeStateFromUrl(d); setEditorValue(doc); }
    catch (err) { console.error('could not decode ?data= link:', err); }
  }
  const t = p.get('tab');
  if (t) showTab(t);
  // Render the shared domain right away. showTab's auto-draw relies on state.doc, which the
  // editor only populates via its async change event — so draw the decoded doc directly.
  if (doc && t === 'preview') drawPreview(doc);
}

// Draggable splitter between the render canvas (left) and controls (right).
function wirePreviewSplitter() {
  const bar = $('#preview-splitter');
  const layout = /** @type {HTMLElement | null} */ (document.querySelector('.preview-layout'));
  if (!bar || !layout) return;
  let dragging = false;
  const move = (clientX) => {
    const rect = layout.getBoundingClientRect();
    const pct = Math.max(25, Math.min(85, ((clientX - rect.left) / rect.width) * 100));
    layout.style.setProperty('--split', pct.toFixed(1) + '%');
    window.dispatchEvent(new Event('resize')); // three.js reflows the canvas to the new width
  };
  bar.addEventListener('pointerdown', (e) => {
    dragging = true; bar.classList.add('dragging');
    /** @type {Element} */ (bar).setPointerCapture(/** @type {PointerEvent} */ (e).pointerId);
    e.preventDefault();
  });
  bar.addEventListener('pointermove', (e) => { if (dragging) move(/** @type {PointerEvent} */ (e).clientX); });
  const end = (e) => {
    if (!dragging) return;
    dragging = false; bar.classList.remove('dragging');
    try { /** @type {Element} */ (bar).releasePointerCapture(/** @type {PointerEvent} */ (e).pointerId); } catch { /* ignore */ }
    window.dispatchEvent(new Event('resize'));
  };
  bar.addEventListener('pointerup', end);
  bar.addEventListener('pointercancel', end);
}

async function boot() {
  wireTabs();
  wireJsonTab();
  wirePreviewButtons();
  wirePreviewSplitter();
  wireActions();
  wireThemes();
  wireAutoOutput();
  initRun();
  initLibrary(showTab);
  initLlm(showTab); // async: probes the API and hides the tab if it has no LLM

  try {
    const schema = stripMeshOnly(await fetchSchema());
    state.schema = schema;
    initEditor($('#editor-form'), schema, (doc, valid) => {
      state.doc = doc;
      state.valid = valid;
    });
    parseUrl(); // load ?data=/?tab= now that the editor can accept a value
  } catch (err) {
    $('#editor-form').textContent = 'failed to load schema from the API: ' + (/** @type {Error} */ (err)).message;
  }
}

boot();
