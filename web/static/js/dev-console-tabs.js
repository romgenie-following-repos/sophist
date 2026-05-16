// Tab content modules for the dev console.
// Each `init*Tab()` is called once at boot and wires up its pane.
//
// The WebSocket subscription pattern: app.js's handleEvent calls
// `routeDevConsoleEvent(topic, data)` for every event. Tabs that need
// live data register a handler with `addEventHandler(topic, fn)`.

const eventHandlers = new Map();  // topic → array of handlers

export function routeDevConsoleEvent(topic, data) {
  const handlers = eventHandlers.get(topic);
  if (!handlers) return;
  for (const fn of handlers) {
    try { fn(data); } catch (e) { console.error("dev-console handler error", topic, e); }
  }
}

function addEventHandler(topic, fn) {
  let arr = eventHandlers.get(topic);
  if (!arr) { arr = []; eventHandlers.set(topic, arr); }
  arr.push(fn);
}

// --- 5b: Config ---

export async function initConfigTab() {
  const pane = document.querySelector('.devconsole-pane[data-pane="config"]');
  if (!pane) return;

  // Render on first activation. Refresh button lets the user pull updates
  // without reloading the page.
  pane.innerHTML = `
    <div class="devconsole-toolbar">
      <button class="devconsole-btn" id="config-refresh">refresh</button>
    </div>
    <pre class="devconsole-yaml" id="config-yaml">loading…</pre>
  `;

  const yamlEl = pane.querySelector("#config-yaml");
  const refreshBtn = pane.querySelector("#config-refresh");

  async function load() {
    yamlEl.textContent = "loading…";
    try {
      const r = await fetch("/api/config");
      if (!r.ok) {
        yamlEl.textContent = `error: HTTP ${r.status}`;
        return;
      }
      const data = await r.json();
      yamlEl.textContent = renderYaml(data, 0);
    } catch (err) {
      yamlEl.textContent = "error: " + err.message;
    }
  }

  refreshBtn.addEventListener("click", load);
  load();
}

// --- 5f: Pipeline ---

let pipelineRowsEl = null;

const STAGE_ORDER = ["diarize", "transcribe", "llm"];
const STAGE_LABELS = {
  diarize: "Diarize",
  transcribe: "Transcribe",
  llm: "LLM",
};

export async function initPipelineTab() {
  const pane = document.querySelector('.devconsole-pane[data-pane="pipeline"]');
  if (!pane) return;

  pane.innerHTML = `
    <div class="devconsole-toolbar">
      <span class="devconsole-hint">Health bars = wall-clock utilization over the last 30s. >85% means that stage is the bottleneck.</span>
    </div>
    <div class="devconsole-stages" id="pipeline-rows"></div>
  `;
  pipelineRowsEl = pane.querySelector("#pipeline-rows");

  try {
    const r = await fetch("/api/metrics");
    const data = await r.json();
    renderPipeline(data.stages || {});
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }

  addEventHandler("pipeline.stage_metrics", (data) => {
    renderPipeline(data.stages || {});
  });
}

function renderPipeline(stages) {
  if (!pipelineRowsEl) return;
  // Show ordered stages first, then any extras.
  const seen = new Set();
  const out = [];
  for (const key of STAGE_ORDER) {
    out.push(stageRow(key, stages[key] || {}, !!stages[key]));
    seen.add(key);
  }
  for (const key of Object.keys(stages)) {
    if (!seen.has(key)) out.push(stageRow(key, stages[key], true));
  }
  pipelineRowsEl.innerHTML = out.join("");
}

function stageRow(key, stats, present) {
  const label = STAGE_LABELS[key] || key;
  const util = present ? (stats.utilization || 0) : 0;
  const bar = renderBar(util, 10);
  const pct = (util * 100).toFixed(0).padStart(3);
  const avg = present ? (stats.avg_s != null ? `${(stats.avg_s * 1000).toFixed(0)}ms` : "—") : "—";
  const perMin = present ? `${stats.per_minute || 0}/min` : "0/min";
  const info = stats.info || {};
  const infoStr = Object.entries(info)
    .map(([k, v]) => `${k}=${v}`)
    .join(" · ");
  const flagged = util > 0.85 ? "high" : (present && stats.count === 0 ? "idle" : "");
  return `
    <div class="stage-row stage-${flagged}">
      <div class="stage-name">${label}</div>
      <div class="stage-bar">${bar} <span class="stage-pct">${pct}%</span></div>
      <div class="stage-stats">avg ${avg} · ${perMin}</div>
      <div class="stage-info">${escapeHtml(infoStr)}</div>
    </div>
  `;
}

// --- 5e: LLM ---

const MAX_LLM_ROWS = 100;

let llmRowsEl = null;
let llmCalls = new Map();  // utterance_id → row data
let llmOrder = [];          // utterance_ids in display order (newest first)

export async function initLLMTab() {
  const pane = document.querySelector('.devconsole-pane[data-pane="llm"]');
  if (!pane) return;

  pane.innerHTML = `
    <div class="devconsole-toolbar">
      <button class="devconsole-btn" id="llm-refresh">refresh</button>
      <span class="devconsole-hint">Newest first. Click 'prompt' to inspect the full system + user message.</span>
    </div>
    <div class="devconsole-llm-list" id="llm-rows"></div>
  `;

  llmRowsEl = pane.querySelector("#llm-rows");
  pane.querySelector("#llm-refresh").addEventListener("click", load);

  await load();

  addEventHandler("llm.call_started", (data) => {
    upsert(data.utterance_id, {
      utterance_id: data.utterance_id,
      speaker: data.speaker,
      text: data.text,
      candidates: data.candidates,
      tokens_in: data.tokens_in,
      status: "pending",
      started_at: Date.now() / 1000,
    });
  });

  addEventHandler("llm.call_finished", (data) => {
    const row = llmCalls.get(data.utterance_id);
    if (row) {
      row.status = data.status;
      row.duration_s = data.duration_s;
      row.tokens_out = data.tokens_out;
      row.error = data.error;
    }
    renderLLM();
  });

  addEventHandler("llm.call_skipped", (data) => {
    upsert(data.utterance_id, {
      utterance_id: data.utterance_id,
      speaker: data.speaker,
      text: data.text,
      candidates: [],
      status: "skipped",
      skip_reason: data.reason,
      budget_used: data.budget_used,
      budget_max: data.budget_max,
      started_at: Date.now() / 1000,
    });
  });
}

async function load() {
  try {
    const r = await fetch("/api/llm/calls?limit=50");
    const data = await r.json();
    llmCalls = new Map();
    llmOrder = [];
    for (const row of data.calls || []) {
      llmCalls.set(row.utterance_id, row);
      llmOrder.push(row.utterance_id);
    }
    renderLLM();
  } catch (err) {
    console.error("Failed to load LLM calls:", err);
  }
}

function upsert(uid, row) {
  if (!llmCalls.has(uid)) {
    llmOrder.unshift(uid);
    if (llmOrder.length > MAX_LLM_ROWS) {
      const dropped = llmOrder.pop();
      llmCalls.delete(dropped);
    }
  }
  llmCalls.set(uid, { ...(llmCalls.get(uid) || {}), ...row });
  renderLLM();
}

function renderLLM() {
  if (!llmRowsEl) return;
  if (llmOrder.length === 0) {
    llmRowsEl.innerHTML = `<p class="devconsole-empty">no LLM calls yet</p>`;
    return;
  }
  llmRowsEl.innerHTML = "";
  for (const uid of llmOrder) {
    const row = llmCalls.get(uid);
    if (!row) continue;
    const div = document.createElement("div");
    div.className = `devconsole-llm-row status-${row.status || "pending"}`;
    const ts = row.started_at ? new Date(row.started_at * 1000).toLocaleTimeString("en-US", { hour12: false }) : "";
    const dur = row.duration_s != null ? `${row.duration_s.toFixed(2)}s` : "—";
    const tokens = row.tokens_out != null ? `${row.tokens_out} tok` : "";
    const cand = (row.candidates && row.candidates.length > 0) ? `[${row.candidates.join(", ")}]` : "[no regex hits]";

    let statusLine;
    if (row.status === "skipped") {
      statusLine = `<span class="llm-status">SKIPPED · ${row.skip_reason} · budget ${row.budget_used}/${row.budget_max}</span>`;
    } else if (row.status === "error") {
      statusLine = `<span class="llm-status">ERROR · ${escapeHtml(row.error || "unknown")} · ${dur}</span>`;
    } else if (row.status === "pending") {
      statusLine = `<span class="llm-status">PENDING…</span>`;
    } else {
      statusLine = `<span class="llm-status">${tokens} · ${dur} <button class="devconsole-btn-inline" data-action="view-prompt" data-uid="${uid}">prompt</button></span>`;
    }

    div.innerHTML = `
      <div class="llm-row-header">
        <span class="llm-ts">${ts}</span>
        <span class="llm-speaker">${escapeHtml(row.speaker || "?")}:</span>
        <span class="llm-text">${escapeHtml(row.text || "")}</span>
      </div>
      <div class="llm-row-meta">
        <span class="llm-candidates">${escapeHtml(cand)}</span>
        ${statusLine}
      </div>
    `;
    llmRowsEl.appendChild(div);
  }

  llmRowsEl.querySelectorAll("[data-action='view-prompt']").forEach((btn) => {
    btn.addEventListener("click", () => showPromptModal(btn.dataset.uid));
  });
}

async function showPromptModal(uid) {
  try {
    const r = await fetch(`/api/llm/calls/${uid}`);
    if (!r.ok) {
      alert("Couldn't load prompt: HTTP " + r.status);
      return;
    }
    const data = await r.json();
    openPromptModal(data);
  } catch (err) {
    alert("Couldn't load prompt: " + err.message);
  }
}

function openPromptModal(data) {
  let modal = document.getElementById("llm-prompt-modal");
  if (!modal) {
    modal = document.createElement("div");
    modal.id = "llm-prompt-modal";
    modal.className = "modal";
    modal.innerHTML = `
      <div class="modal-content modal-wide">
        <header class="modal-header">
          <h2>LLM call</h2>
          <button class="modal-close" data-close="1">✕</button>
        </header>
        <div id="llm-prompt-body"></div>
      </div>
    `;
    document.body.appendChild(modal);
    modal.addEventListener("click", (e) => {
      if (e.target === modal || e.target.dataset.close) modal.hidden = true;
    });
  }
  const body = modal.querySelector("#llm-prompt-body");
  body.innerHTML = `
    <p class="modal-help">utterance_id: <code>${escapeHtml(data.utterance_id)}</code></p>
    <h3>System prompt</h3>
    <pre class="devconsole-yaml">${escapeHtml(data.system_prompt || "(not captured)")}</pre>
    <h3>User prompt</h3>
    <pre class="devconsole-yaml">${escapeHtml(data.user_prompt || "(not captured)")}</pre>
    <h3>Raw response</h3>
    <pre class="devconsole-yaml">${escapeHtml(data.response_raw || "(not captured)")}</pre>
  `;
  modal.hidden = false;
}

// --- 5d: Speakers ---

let speakersRowsEl = null;
let latestSpeakerRows = [];
let speakersRenderTimer = null;

export async function initSpeakersTab() {
  const pane = document.querySelector('.devconsole-pane[data-pane="speakers"]');
  if (!pane) return;

  pane.innerHTML = `
    <div class="devconsole-toolbar">
      <span class="devconsole-hint">Confidence = cosine to centroid (below 0.65 → flagged). Utts / Falls / Heat / Tone come from frontend-tracked per-speaker stats (formerly the scoreboard panel).</span>
    </div>
    <table class="devconsole-table devconsole-table-speakers">
      <thead>
        <tr>
          <th></th>
          <th>Label</th>
          <th>Display name</th>
          <th>Conf</th>
          <th>Utts</th>
          <th>Falls</th>
          <th>Heat</th>
          <th>Tone</th>
        </tr>
      </thead>
      <tbody id="speakers-rows"><tr><td colspan="8" class="devconsole-empty">no speakers yet</td></tr></tbody>
    </table>
  `;

  speakersRowsEl = pane.querySelector("#speakers-rows");

  // Initial snapshot.
  try {
    const r = await fetch("/api/speakers");
    const data = await r.json();
    latestSpeakerRows = data.speakers || [];
    renderSpeakers(latestSpeakerRows);
  } catch (err) {
    console.error("Failed to load speakers:", err);
  }

  // Backend snapshot — updates confidence + segments.
  addEventHandler("speaker.confidence_update", (data) => {
    latestSpeakerRows = data.speakers || [];
    scheduleSpeakersRender();
  });
  // Frontend stats — utterance count + analysis stats need re-render too.
  addEventHandler("transcript.utterance", scheduleSpeakersRender);
  addEventHandler("analysis.result", scheduleSpeakersRender);
}

function scheduleSpeakersRender() {
  // Throttle to ~4Hz so a busy session doesn't thrash the DOM.
  if (speakersRenderTimer) return;
  speakersRenderTimer = setTimeout(() => {
    speakersRenderTimer = null;
    renderSpeakers(latestSpeakerRows);
  }, 250);
}

function renderSpeakers(rows) {
  if (!speakersRowsEl) return;
  if (rows.length === 0) {
    speakersRowsEl.innerHTML = `<tr><td colspan="8" class="devconsole-empty">no speakers yet</td></tr>`;
    return;
  }
  const stats = window.sophistSpeakerStats || new Map();
  const dominantTone = window.sophistDominantTone || (() => null);
  const makeAvatar = window.sophistMakeSpeakerAvatar;

  speakersRowsEl.innerHTML = "";
  for (const row of rows) {
    const tr = document.createElement("tr");
    const sim = typeof row.similarity === "number" ? row.similarity : 1.0;
    const flagged = sim < 0.65;
    const bar = renderBar(sim, 10);
    const s = stats.get(row.stable_label) || {};
    const utts = s.utterances || 0;
    const falls = s.fallacies || 0;
    const heat = s.heatCount > 0 ? (s.heatSum / s.heatCount).toFixed(1) : "—";
    const tone = dominantTone(s.toneCounts || {}) || "—";

    // The Conf column merges the bar + warn flag; the numeric similarity
    // lives in the cell's title attribute so it's accessible on hover
    // without taking horizontal space. Segs is dropped — it duplicates Utts
    // (both count speaker events, just from different vantage points).
    tr.innerHTML = `
      <td class="speaker-avatar-cell"></td>
      <td class="speaker-label">${row.stable_label}</td>
      <td><input class="devconsole-input speaker-name" data-label="${row.stable_label}" value="${escapeHtml(row.display_name || "")}" placeholder="rename…" /></td>
      <td class="speaker-bar" title="cosine similarity to centroid: ${sim.toFixed(3)}${flagged ? " (flagged: below 0.65)" : ""}">${bar}${flagged ? " ⚠" : ""}</td>
      <td>${utts}</td>
      <td>${falls}</td>
      <td>${heat}</td>
      <td class="speaker-tone">${escapeHtml(String(tone))}</td>
    `;

    if (makeAvatar) {
      const avatarCell = tr.querySelector(".speaker-avatar-cell");
      avatarCell.appendChild(makeAvatar(row.stable_label, row.display_name || ""));
    }

    const input = tr.querySelector(".speaker-name");
    input.addEventListener("change", () => renameSpeaker(input.dataset.label, input.value));
    speakersRowsEl.appendChild(tr);
  }
}

async function renameSpeaker(label, newName) {
  if (!newName.trim()) return;
  try {
    await fetch("/api/speakers/rename", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ speaker_label: label, display_name: newName.trim() }),
    });
  } catch (err) {
    console.error("rename failed", err);
  }
}

function renderBar(value, cells) {
  const filled = Math.max(0, Math.min(cells, Math.round(value * cells)));
  return "●".repeat(filled) + "○".repeat(cells - filled);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// --- 5c: Logs ---

const MAX_LOG_ROWS = 1000;
const LEVEL_RANK = { debug: 0, info: 1, warning: 2, error: 3, critical: 4 };

let logRowsEl = null;
let logFilter = "";
let logMinLevel = "debug";
let logPaused = false;
let logEntries = [];  // newest at the end, capped at MAX_LOG_ROWS

export async function initLogsTab() {
  const pane = document.querySelector('.devconsole-pane[data-pane="logs"]');
  if (!pane) return;

  pane.innerHTML = `
    <div class="devconsole-toolbar">
      <select class="devconsole-btn" id="log-level">
        <option value="debug">debug+</option>
        <option value="info" selected>info+</option>
        <option value="warning">warn+</option>
        <option value="error">error+</option>
      </select>
      <input class="devconsole-input" id="log-filter" type="text" placeholder="filter…" />
      <button class="devconsole-btn" id="log-pause">pause</button>
      <button class="devconsole-btn" id="log-clear">clear</button>
      <span class="devconsole-hint" id="log-count">0 entries</span>
    </div>
    <div class="devconsole-log" id="log-rows"></div>
  `;

  logMinLevel = "info";
  logRowsEl = pane.querySelector("#log-rows");
  const filterEl = pane.querySelector("#log-filter");
  const levelEl = pane.querySelector("#log-level");
  const pauseEl = pane.querySelector("#log-pause");
  const clearEl = pane.querySelector("#log-clear");

  filterEl.addEventListener("input", () => {
    logFilter = filterEl.value.toLowerCase();
    renderLogs();
  });
  levelEl.addEventListener("change", () => {
    logMinLevel = levelEl.value;
    renderLogs();
  });
  pauseEl.addEventListener("click", () => {
    logPaused = !logPaused;
    pauseEl.textContent = logPaused ? "resume" : "pause";
  });
  clearEl.addEventListener("click", () => {
    logEntries = [];
    renderLogs();
  });

  // Load initial snapshot.
  try {
    const r = await fetch("/api/logs?limit=500");
    const data = await r.json();
    logEntries = data.entries || [];
    renderLogs();
  } catch (err) {
    console.error("Failed to load logs:", err);
  }

  addEventHandler("log.entry", (entry) => {
    if (logPaused) return;
    logEntries.push(entry);
    if (logEntries.length > MAX_LOG_ROWS) logEntries.shift();
    renderLogs();
  });
}

function renderLogs() {
  if (!logRowsEl) return;
  const minRank = LEVEL_RANK[logMinLevel] ?? 0;
  const filter = logFilter;
  const frag = document.createDocumentFragment();
  let shown = 0;
  for (const e of logEntries) {
    if ((LEVEL_RANK[e.level] ?? 0) < minRank) continue;
    const rendered = formatLogRow(e);
    if (filter && !rendered.toLowerCase().includes(filter)) continue;
    const div = document.createElement("div");
    div.className = `devconsole-log-row level-${e.level}`;
    div.textContent = rendered;
    frag.appendChild(div);
    shown += 1;
  }
  logRowsEl.innerHTML = "";
  logRowsEl.appendChild(frag);
  // Keep scrolled to bottom unless the user scrolled up.
  const isNearBottom = logRowsEl.scrollHeight - logRowsEl.scrollTop - logRowsEl.clientHeight < 80;
  if (isNearBottom) logRowsEl.scrollTop = logRowsEl.scrollHeight;

  const countEl = document.querySelector("#log-count");
  if (countEl) countEl.textContent = `${shown} of ${logEntries.length} entries`;
}

function formatLogRow(e) {
  const ts = new Date(e.ts * 1000).toLocaleTimeString("en-US", { hour12: false }) +
             "." + String(Math.floor((e.ts % 1) * 1000)).padStart(3, "0");
  const level = (e.level || "info").toUpperCase().padEnd(5);
  const event = e.event || "";
  const extras = e.extra ? Object.entries(e.extra)
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(" ") : "";
  return `${ts} ${level} ${event} ${extras}`.trimEnd();
}

function renderYaml(obj, depth) {
  // Tiny YAML-ish serializer — enough to read a Pydantic-dumped dict.
  // Not full YAML: skips edge cases like multi-line strings.
  const pad = "  ".repeat(depth);
  if (obj === null || obj === undefined) return "null";
  if (typeof obj !== "object") {
    if (typeof obj === "string") {
      // Quote strings that look numeric, contain a colon, or are empty —
      // anything else can be bare for readability.
      if (obj === "" || /^[\d\-+]/.test(obj) || obj.includes(":")) {
        return JSON.stringify(obj);
      }
      return obj;
    }
    return String(obj);
  }
  if (Array.isArray(obj)) {
    if (obj.length === 0) return "[]";
    return obj.map(v => `\n${pad}- ${renderYaml(v, depth + 1)}`).join("");
  }
  const lines = [];
  for (const [k, v] of Object.entries(obj)) {
    if (v !== null && typeof v === "object" && Object.keys(v).length > 0) {
      lines.push(`${pad}${k}:\n${renderYaml(v, depth + 1)}`);
    } else {
      lines.push(`${pad}${k}: ${renderYaml(v, depth + 1)}`);
    }
  }
  return lines.join("\n");
}
