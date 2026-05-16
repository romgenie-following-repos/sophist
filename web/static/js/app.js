// Sophist web UI. Vanilla JS, no build step.

import { initDevConsole, routeDevConsoleEvent } from "./dev-console.js";

const $ = (sel) => document.querySelector(sel);
const stream = $("#stream");
const statusDot = $("#status-dot");
const statusText = $("#status-text");

const cards = new Map();
const knownSpeakers = new Map();
// Per-speaker running stats. Updated by transcript.utterance (utterance
// count, last seen) and analysis.result (fallacy count, heat sum,
// dominant tone tracking). Consumed by the dev console's Speakers tab
// (which reads `window.sophistSpeakerStats` — see exposure at the
// bottom of this file).
const speakerStats = new Map(); // label -> { utterances, fallacies, heatSum, heatCount, toneCounts, lastTs }

// --- Chime: soft synthesized pluck for high-severity events. ---
// Off by default; toggled by the Chime switch in the top bar. Persisted in
// localStorage so the user's preference survives reloads.
let chimeEnabled = false;
let audioCtx = null;

function playBsChime() {
  if (!chimeEnabled) return;
  try {
    if (audioCtx === null) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const ctx = audioCtx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    // Two-tone descending pluck: 660Hz → 440Hz, ~120ms total.
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, now);
    osc.frequency.exponentialRampToValueAtTime(440, now + 0.12);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.18, now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);
    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.2);
  } catch (e) {
    console.warn("Chime failed:", e);
  }
}

const chimeToggleEl = $("#chime-toggle");
if (chimeToggleEl) {
  chimeEnabled = localStorage.getItem("sophist.chime") === "1";
  chimeToggleEl.checked = chimeEnabled;
  chimeToggleEl.addEventListener("change", () => {
    chimeEnabled = chimeToggleEl.checked;
    localStorage.setItem("sophist.chime", chimeEnabled ? "1" : "0");
  });
}

// --- Speaker avatars ---
// Replace "Speaker_L"-style text labels with colored circles + an initial.
// Color is hashed deterministically from the stable label so the same
// speaker keeps the same color across the session even after renames.
const AVATAR_PALETTE = [
  "#c9a76d", "#6ba3d6", "#8ec07c", "#b48ead",
  "#e8c876", "#7eb7d1", "#d491a3", "#a3b4ae",
  "#9b8ed1", "#d0b48e",
];

function hashLabel(label) {
  let h = 0;
  for (let i = 0; i < label.length; i++) {
    h = (h * 31 + label.charCodeAt(i)) >>> 0;
  }
  return h;
}

function speakerColor(stableLabel) {
  return AVATAR_PALETTE[hashLabel(stableLabel) % AVATAR_PALETTE.length];
}

function speakerInitial(stableLabel, displayName) {
  // Prefer the user-given name's initial; falls back to the stable label suffix.
  if (displayName && displayName !== stableLabel) {
    return (displayName.trim().charAt(0) || "?").toUpperCase();
  }
  const m = /^Speaker_(.+)$/.exec(stableLabel);
  if (m) return m[1].length <= 2 ? m[1].toUpperCase() : m[1].slice(0, 2);
  return (stableLabel.charAt(0) || "?").toUpperCase();
}

function makeSpeakerAvatar(stableLabel, displayName) {
  const av = document.createElement("span");
  av.className = "speaker-avatar";
  av.dataset.label = stableLabel;
  av.style.background = speakerColor(stableLabel);
  const text = speakerInitial(stableLabel, displayName);
  av.textContent = text;
  // Drives CSS font-shrink for 2-char labels (e.g. Speaker_26 → "26").
  av.dataset.len = String(text.length);
  av.title = displayName && displayName !== stableLabel
    ? `${displayName} (${stableLabel})`
    : stableLabel;
  return av;
}

let selectedLoopbackIndex = null;
let selectedMicIndex = null;  // null = mic disabled
let selectedLoopbackName = "";
let selectedMicName = "";
let capturing = false;

function setStatus(state, text) {
  statusDot.classList.remove("live", "paused", "error");
  if (state) statusDot.classList.add(state);
  statusText.textContent = text;
}

// --- WebSocket ---

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/events`);

  ws.addEventListener("open", () => setStatus("live", "Connected"));
  ws.addEventListener("close", () => {
    setStatus("error", "Disconnected — retrying…");
    setTimeout(connect, 1500);
  });
  ws.addEventListener("error", () => setStatus("error", "Connection error"));
  ws.addEventListener("message", (e) => {
    try {
      const msg = JSON.parse(e.data);
      handleEvent(msg.topic, msg.data);
    } catch (err) {
      console.error("Bad event:", err);
    }
  });
}

function handleEvent(topic, data) {
  // Forward every event to the dev console so its tabs can subscribe.
  routeDevConsoleEvent(topic, data);

  switch (topic) {
    case "transcript.utterance":
      addUtterance(data);
      trackSpeaker(data.speaker_label, data.display_name);
      bumpUtterance(data.speaker_label, Date.parse(data.timestamp) || Date.now());
      break;
    case "analysis.result": {
      annotateUtterance(data);
      // Tally this analysis under the speaker who said it.
      const c = cards.get(data.utterance_id);
      if (c) bumpAnalysis(c.dataset.speakerLabel, data);
      break;
    }
    case "llm.call_skipped": {
      // Clear the 'analyzing' shimmer — no analysis is coming.
      const c = cards.get(data.utterance_id);
      if (c) c.classList.remove("analyzing");
      break;
    }
    case "conversation.synthesis":
      renderSynthesis(data);
      break;
    case "turn.aggregated": {
      // The aggregator just flushed a turn. Clear "analyzing…" shimmer
      // on every utterance in the turn EXCEPT the last one (which stays
      // shimmering until its analysis.result lands). If the turn was
      // skipped (analyzed=false), clear the last one too.
      const ids = data.utterance_ids || [];
      const lastIdx = ids.length - 1;
      for (let i = 0; i < ids.length; i++) {
        const isLast = i === lastIdx;
        if (data.analyzed && isLast) continue;  // analysis still coming
        const c = cards.get(ids[i]);
        if (c) c.classList.remove("analyzing");
      }
      break;
    }
    case "speaker.renamed":
      updateSpeakerDisplay(data.speaker_label, data.display_name);
      break;
    case "persona.changed":
      updatePersonaIndicator(data);
      break;
    case "capture.state":
      handleCaptureState(data);
      break;
    default:
      break;
  }
}

function renderSynthesis(data) {
  const card = document.getElementById("synthesis-card");
  if (!card) return;
  card.hidden = false;
  document.getElementById("synthesis-narrative").textContent = data.narrative || "";

  const stateEl = document.getElementById("synthesis-state");
  const state = (data.persona_state || "n/a").toLowerCase();
  stateEl.textContent = state === "n/a" ? "" : `persona: ${state}`;
  stateEl.className = `synthesis-state state-${state}`;

  const timeEl = document.getElementById("synthesis-time");
  if (data.generated_at) {
    try {
      timeEl.textContent = new Date(data.generated_at).toLocaleTimeString();
    } catch { timeEl.textContent = ""; }
  }

  const moveBlock = document.getElementById("synthesis-move");
  const moveText = document.getElementById("synthesis-move-text");
  if (data.next_move) {
    moveBlock.hidden = false;
    moveText.textContent = data.next_move;
  } else {
    moveBlock.hidden = true;
    moveText.textContent = "";
  }
}

const synthesisCopyBtn = document.getElementById("synthesis-move-copy");
if (synthesisCopyBtn) {
  synthesisCopyBtn.addEventListener("click", () => {
    const t = document.getElementById("synthesis-move-text").textContent;
    if (!t) return;
    navigator.clipboard?.writeText(t);
    synthesisCopyBtn.textContent = "✓";
    setTimeout(() => { synthesisCopyBtn.textContent = "⧉"; }, 1200);
  });
}

function updatePersonaIndicator(data) {
  const el = document.getElementById("persona-indicator");
  if (!el) return;
  const text = (data && data.text) ? data.text.trim() : "";
  const strict = !!(data && data.strict_mode);
  if (!text) {
    el.textContent = "neutral";
    el.classList.remove("active", "strict");
  } else {
    // Use the first ~25 chars as a label; if it looks like a preset name use that.
    el.textContent = (strict ? "STRICT: " : "") + (text.length > 25 ? text.slice(0, 25) + "…" : text);
    el.classList.add("active");
    el.classList.toggle("strict", strict);
  }
}

// --- Card rendering ---

function ensureEmptyClear() {
  const empty = stream.querySelector(".empty-state");
  if (empty) empty.remove();
}

// How long to wait before treating a new utterance from the same speaker
// as a separate turn (rather than a continuation of the previous one).
const MERGE_WINDOW_MS = 8000;

function addUtterance(u) {
  ensureEmptyClear();

  const ts = u.timestamp ? new Date(u.timestamp).toLocaleTimeString() : "";
  const display = u.display_name || u.speaker_label || "Unknown";
  const newTime = u.timestamp ? new Date(u.timestamp).getTime() : Date.now();

  // Try to merge with the most recent card from the same speaker AND same
  // source. Two streams (mic + loopback) can emit utterances near-simultaneously
  // for the same person if echo-seeding is still warming up; we don't want to
  // collapse them into one card because the merge rewrites text in place and
  // the orderings would interleave badly.
  const incomingSource = u.source || "loopback";
  const lastCard = stream.lastElementChild;
  if (lastCard && lastCard.classList && lastCard.classList.contains("utterance")) {
    const lastSpeaker = lastCard.dataset.speakerLabel;
    const lastSource = lastCard.dataset.source || "loopback";
    const lastTime = parseInt(lastCard.dataset.lastTime || "0", 10);
    if (lastSpeaker === u.speaker_label && lastSource === incomingSource && newTime - lastTime < MERGE_WINDOW_MS) {
      // Dedupe: skip if the new text is identical (overlapping segment hallucination).
      const textEl = lastCard.querySelector(".utterance-text");
      const existing = textEl.textContent.trim();
      const incoming = u.text.trim();
      if (!existing.endsWith(incoming)) {
        textEl.textContent = (existing.endsWith("...") || existing.endsWith("…"))
          ? existing.slice(0, -3).trimEnd() + " " + incoming
          : existing + " " + incoming;
      }
      lastCard.dataset.lastTime = String(newTime);
      cards.set(u.id, lastCard);
      lastCard.scrollIntoView({ behavior: "smooth", block: "end" });
      return;
    }
  }

  const card = document.createElement("article");
  card.className = "utterance analyzing";  // 'analyzing' shimmer cleared once analysis.result arrives
  card.dataset.id = u.id;
  card.dataset.speakerLabel = u.speaker_label;
  card.dataset.source = incomingSource;
  card.dataset.lastTime = String(newTime);

  card.innerHTML = `
    <button class="card-analyze" title="Analyze this utterance">⚡</button>
    <div class="utterance-header">
      <span class="speaker-avatar-slot"></span>
      <span class="utterance-ts"></span>
    </div>
    <div class="indicators"></div>
    <p class="utterance-text"></p>
    <div class="tags"></div>
    <div class="annotations"></div>
  `;
  // Store the data we need to POST /api/analyze on the dataset so the
  // click handler has everything without re-querying.
  card.dataset.displayName = display;
  card.dataset.timestamp = u.timestamp || new Date().toISOString();
  card.querySelector(".card-analyze").addEventListener("click", () => manualAnalyze(card));
  const avatarSlot = card.querySelector(".speaker-avatar-slot");
  avatarSlot.appendChild(makeSpeakerAvatar(u.speaker_label, display));
  card.querySelector(".utterance-ts").textContent = ts;
  card.querySelector(".utterance-text").textContent = u.text;

  stream.appendChild(card);
  cards.set(u.id, card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
}

// Card-mood priority — first matching predicate wins. The "alarm" tier is
// reserved for utterances that should pull the eye immediately: fabrication
// confidence OR maximum heat. Below that, ordinary tension, sarcasm,
// curiosity, warmth. Cards with no metadata get no mood class (neutral).
const MOOD_RULES = [
  ["mood-alarm",   (m) => m.bs_meter === "high" || m.heat === 3],
  ["mood-warn",    (m) => m.bs_meter === "medium" || m.heat === 2
                       || m.tone === "aggressive" || m.tone === "frustrated"],
  ["mood-sneer",   (m) => m.tone === "sarcastic" || m.tone === "dismissive"],
  ["mood-curious", (m) => m.tone === "curious" || m.claim_type === "question"
                       || m.stance === "asking"],
  ["mood-warm",    (m) => m.tone === "joking" || m.tone === "earnest"
                       || m.stance === "agreeing"],
];

function applyMood(card, m, fallacyCount = 0) {
  // Clear any previous mood class (re-annotations replace it).
  const hadAlarm = card.classList.contains("mood-alarm");
  for (const [cls] of MOOD_RULES) card.classList.remove(cls);
  for (const [cls, pred] of MOOD_RULES) {
    if (pred(m)) {
      card.classList.add(cls);
      // Chime only on a fresh alarm (not on re-annotation).
      if (cls === "mood-alarm" && !hadAlarm) playBsChime();
      return;
    }
  }
  // Floor: a card with any flagged fallacy gets at least the warn tier,
  // even if the metadata says agreeing/earnest. A "false equivalence"
  // shouldn't read as green just because the speaker sounds friendly.
  if (fallacyCount > 0) {
    card.classList.add("mood-warn");
  }
}

// Polygraph (behavioral lying tells) is a separate channel from mood —
// they target different signals (deception vs. emotional tenor) and
// different visual properties (background tint vs. left border), so
// keep them as siblings rather than folding into MOOD_RULES.
function applyPolygraph(card, m) {
  card.classList.remove("polygraph-1", "polygraph-2", "polygraph-3");
  if (typeof m.polygraph === "number" && m.polygraph >= 1) {
    card.classList.add(`polygraph-${m.polygraph}`);
  }
}

function annotateUtterance(result) {
  const card = cards.get(result.utterance_id);
  if (!card) return;

  // Clear the 'analyzing' shimmer — analysis arrived.
  card.classList.remove("analyzing");
  // Mark the card so the manual ⚡ button hides via CSS (we got analysis).
  card.classList.add("has-analysis");

  const fallacyCount = (result.fallacies || []).length;
  if (result.metadata) {
    renderMetadata(card, result.metadata);
    applyMood(card, result.metadata, fallacyCount);
    applyPolygraph(card, result.metadata);
  } else if (fallacyCount > 0) {
    // No metadata but we got a fallacy — still mark the card as concerning.
    applyMood(card, {}, fallacyCount);
  }

  const tags = card.querySelector(".tags");
  const annots = card.querySelector(".annotations");

  for (const f of result.fallacies || []) {
    const tag = document.createElement("span");
    const isFactCheck = f.fallacy_id === "fact_claim";
    tag.className = isFactCheck ? "tag fact-check" : "tag tag-clickable";
    tag.title = `${f.fallacy_name}: ${f.explanation}\n\nClick to generate a follow-up question.`;
    tag.textContent = isFactCheck
      ? f.fallacy_name
      : `⚠ ${f.fallacy_name.toLowerCase()}`;
    if (!isFactCheck) {
      tag.addEventListener("click", () => generateFollowup(card, tag, f));
    }
    tags.appendChild(tag);
  }

  if (result.counter && result.counter.text) addAnnotation(annots, "counter", "↪", "Counter", result.counter.text);
  if (result.talking_point && result.talking_point.text) addAnnotation(annots, "talking", "💡", "Talking point", result.talking_point.text);
  if (result.concession && result.concession.text) addAnnotation(annots, "concession", "≡", "Concede", result.concession.text);
}

// Static per-value hover text. Generic enough to read at-a-glance — the
// indicators are not for analysis, they're for orientation.
const METADATA_TOOLTIPS = {
  tone: {
    neutral: "Tone: even-keeled, no clear charge",
    assertive: "Tone: direct, stating a position",
    defensive: "Tone: defending against a perceived attack",
    dismissive: "Tone: brushing the topic aside",
    sarcastic: "Tone: sarcasm or irony",
    curious: "Tone: genuinely asking or exploring",
    frustrated: "Tone: visible frustration",
    joking: "Tone: joking, light-hearted",
    earnest: "Tone: heartfelt, no performance",
    hedging: "Tone: hedging, avoiding commitment",
    aggressive: "Tone: aggressive, confrontational",
  },
  sincerity: {
    low: "Sincerity: low — likely performing or deflecting",
    medium: "Sincerity: medium",
    high: "Sincerity: high — sounds like what they actually believe",
  },
  confidence: {
    low: "Confidence: low — hesitant or unsure",
    medium: "Confidence: medium",
    high: "Confidence: high — sounds certain",
  },
  stance: {
    agreeing: "Stance: agreeing with the previous speaker",
    disagreeing: "Stance: pushing back",
    qualifying: "Stance: adding nuance to a prior point",
    pivoting: "Stance: changing the subject",
    asking: "Stance: asking a question",
    joking: "Stance: a joke, not a serious move",
    narrating: "Stance: telling a story / setting context",
  },
  heat: {
    0: "Heat: 0 — small talk, no charge",
    1: "Heat: 1 — engaged but calm",
    2: "Heat: 2 — emotional, raised stakes",
    3: "Heat: 3 — shouting / heated",
  },
  claim_type: {
    factual: "Claim type: factual (verifiable in principle)",
    opinion: "Claim type: opinion",
    anecdote: "Claim type: personal anecdote",
    question: "Claim type: question",
    joke: "Claim type: joke",
    meta: "Claim type: meta — about the conversation itself",
  },
};

const INDICATOR_ORDER = ["tone", "stance", "confidence", "sincerity", "heat", "claim_type", "bs_meter", "polygraph"];
const INDICATOR_LABEL = {
  tone: "tone",
  stance: "stance",
  confidence: "conf",
  sincerity: "sinc",
  heat: "heat",
  claim_type: "claim",
  bs_meter: "bs",
  polygraph: "🐟 fishy",
};

// Semantic color bucket per categorical value. Re-uses the card-frame
// palette (--talk green, --warn orange, --counter blue, --concession purple)
// so the indicators feel native to the rest of the UI.
const VALUE_BUCKET = {
  // tone
  neutral: "dim", assertive: "warn", defensive: "concession",
  dismissive: "concession", sarcastic: "concession", curious: "counter",
  frustrated: "warn", joking: "talk", earnest: "talk",
  hedging: "counter", aggressive: "warn",
  // stance (joking shared key with tone; same bucket — fine)
  agreeing: "talk", disagreeing: "warn", qualifying: "counter",
  pivoting: "concession", asking: "counter", narrating: "dim",
  // claim_type (joke shared key with tone:joking → talk)
  factual: "dim", opinion: "dim", anecdote: "concession",
  question: "counter", meta: "concession", joke: "talk",
};

// Ordinal fields get pips after the value. Level (low/medium/high) renders
// as 3 pips; heat (0-3) as 4 pips. bs_meter is also a level field but its
// own pill carries the warn color — pips inherit that.
const LEVEL_ORDINAL = { low: 1, medium: 2, high: 3 };
const LEVEL_BUCKET = { low: "dim", medium: "warn", high: "talk" };
// heat:0 = no charge, heat:3 = shouting. Color escalates toward warn.
const HEAT_BUCKET = ["dim", "dim", "warn", "warn"];

function _pips(filled, total) {
  // ▮ (U+25AE) filled / ▯ (U+25AF) empty. Reads unambiguously as a
  // signal-strength bar; circle glyphs (U+25CB/CF) render too thinly in
  // JetBrains Mono at 10px and look like a lowercase "o".
  return "▮".repeat(filled) + "▯".repeat(total - filled);
}

function renderMetadata(card, m) {
  const row = card.querySelector(".indicators");
  if (!row) return;
  row.innerHTML = "";

  for (const key of INDICATOR_ORDER) {
    const val = m[key];
    if (val === null || val === undefined) continue;

    // Polygraph: only surface the badge at levels 2-3. Levels 0-1 are
    // ambient signals — the background tint applies via applyPolygraph
    // but a "🐟 fishy: 0/3" chip on every utterance would be pure noise.
    if (key === "polygraph") {
      if (typeof val !== "number" || val < 2) continue;
      const span = document.createElement("span");
      span.className = `indicator polygraph polygraph-${val}`;
      const label = document.createElement("span");
      label.className = "indicator__label";
      label.textContent = `${INDICATOR_LABEL[key]}:`;
      const value = document.createElement("span");
      value.className = "indicator__value";
      value.textContent = `${val}/3`;
      span.appendChild(label);
      span.appendChild(value);
      span.title = m.polygraph_reason
        || `Behavioral tells: ${val}/3 — hedging, evasion, or contradiction`;
      row.appendChild(span);
      continue;
    }

    const span = document.createElement("span");
    span.className = "indicator";

    const label = document.createElement("span");
    label.className = "indicator__label";
    label.textContent = `${INDICATOR_LABEL[key]}:`;

    const value = document.createElement("span");
    value.className = "indicator__value";
    value.textContent = String(val);

    // Color bucket per field.
    let bucket = "dim";
    if (key === "bs_meter") {
      span.classList.add("warn");                 // pill carries the color
    } else if (key === "heat") {
      bucket = HEAT_BUCKET[val] || "dim";
    } else if (key === "confidence" || key === "sincerity") {
      bucket = LEVEL_BUCKET[val] || "dim";
    } else {
      bucket = VALUE_BUCKET[val] || "dim";
    }
    if (bucket !== "dim" && key !== "bs_meter") {
      value.classList.add(`indicator--${bucket}`);
    }

    span.appendChild(label);
    span.appendChild(value);

    // Ordinal pips for level/heat/bs_meter.
    let pipsText = null;
    if (key === "heat" && typeof val === "number") {
      pipsText = _pips(val, 3);                   // heat 0-3, total filled positions = 3
    } else if (key === "confidence" || key === "sincerity" || key === "bs_meter") {
      const ordinal = LEVEL_ORDINAL[val];
      if (ordinal != null) pipsText = _pips(ordinal, 3);
    }
    if (pipsText) {
      const pips = document.createElement("span");
      pips.className = "indicator__pips";
      pips.setAttribute("aria-hidden", "true");
      pips.textContent = pipsText;
      span.appendChild(pips);
    }

    // Tooltip: bs_meter uses the model's reason; others use the static dict.
    if (key === "bs_meter") {
      span.title = m.bs_meter_reason || `BS meter: ${val} — speaker may be fabricating or overconfident`;
    } else {
      const lookup = METADATA_TOOLTIPS[key];
      span.title = (lookup && lookup[val]) || `${key}: ${val}`;
    }

    row.appendChild(span);
  }
}

async function manualAnalyze(card) {
  // Don't fire if analysis is already in flight on this card.
  if (card.classList.contains("analyzing")) return;
  const btn = card.querySelector(".card-analyze");
  const textEl = card.querySelector(".utterance-text");
  if (!btn || !textEl) return;

  const text = textEl.textContent.trim();
  if (!text) return;

  // Show the shimmer and disable the button to prevent double-fires.
  card.classList.add("analyzing");
  btn.disabled = true;
  const originalIcon = btn.textContent;
  btn.textContent = "⏳";

  try {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        utterance_id: card.dataset.id,
        speaker_label: card.dataset.speakerLabel || "",
        display_name: card.dataset.displayName || "",
        text,
        timestamp: card.dataset.timestamp || "",
      }),
    });
    if (r.status === 503) {
      // Concurrency-capped — revert and let the user retry.
      card.classList.remove("analyzing");
      btn.disabled = false;
      btn.textContent = originalIcon;
      btn.title = "LLM at capacity, try again in a moment";
      return;
    }
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      throw new Error(data.detail || `HTTP ${r.status}`);
    }
    // Success — wait for analysis.result to land via WS; it'll clear
    // the shimmer and hide the button.
  } catch (err) {
    console.error("Manual analyze failed:", err);
    card.classList.remove("analyzing");
    btn.disabled = false;
    btn.textContent = originalIcon;
    btn.title = `Analyze failed: ${err.message}`;
  }
}

async function generateFollowup(card, tag, fallacy) {
  // Show a loading state on the tag itself.
  const originalText = tag.textContent;
  if (tag.dataset.loading === "1") return;  // ignore double-clicks
  tag.dataset.loading = "1";
  tag.textContent = `⏳ ${fallacy.fallacy_name.toLowerCase()}`;
  try {
    const r = await fetch("/api/followup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        fallacy_name: fallacy.fallacy_name,
        quote: fallacy.quote,
      }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    const annots = card.querySelector(".annotations");
    addAnnotation(annots, "followup", "⚡", "Try", data.question);
  } catch (err) {
    console.error("Follow-up failed:", err);
    tag.title = `${fallacy.fallacy_name}: follow-up generation failed (${err.message})`;
  } finally {
    tag.dataset.loading = "0";
    tag.textContent = originalText;
  }
}

function addAnnotation(container, klass, icon, name, text) {
  const div = document.createElement("div");
  div.className = `annotation ${klass}`;
  div.innerHTML = `<span class="arrow"></span><strong></strong> <span class="body"></span><button class="annotation-copy" title="Copy text">⧉</button>`;
  // Pass icon and name as separate args so multi-codepoint emoji (💡 is a
  // UTF-16 surrogate pair) can't be sliced in half by accident.
  div.querySelector(".arrow").textContent = icon;
  div.querySelector("strong").textContent = name + ":";
  div.querySelector(".body").textContent = " " + text;
  div.querySelector(".annotation-copy").addEventListener("click", (e) => {
    e.stopPropagation();
    navigator.clipboard?.writeText(text);
    const btn = e.currentTarget;
    btn.textContent = "✓";
    setTimeout(() => { btn.textContent = "⧉"; }, 1200);
  });
  container.appendChild(div);
}

// --- Speaker tracking ---

function trackSpeaker(label, displayName) {
  if (knownSpeakers.has(label)) return;
  knownSpeakers.set(label, displayName || label);
}

function statsFor(label) {
  let s = speakerStats.get(label);
  if (!s) {
    s = { utterances: 0, fallacies: 0, heatSum: 0, heatCount: 0, toneCounts: {}, lastTs: 0 };
    speakerStats.set(label, s);
  }
  return s;
}

function bumpUtterance(label, ts) {
  const s = statsFor(label);
  s.utterances += 1;
  s.lastTs = ts;
}

function bumpAnalysis(label, result) {
  const s = statsFor(label);
  s.fallacies += (result.fallacies || []).length;
  const m = result.metadata;
  if (m) {
    if (typeof m.heat === "number") {
      s.heatSum += m.heat;
      s.heatCount += 1;
    }
    if (m.tone) {
      s.toneCounts[m.tone] = (s.toneCounts[m.tone] || 0) + 1;
    }
  }
}

function dominantTone(toneCounts) {
  let best = null;
  let bestCount = 0;
  for (const [tone, count] of Object.entries(toneCounts)) {
    if (count > bestCount) {
      best = tone;
      bestCount = count;
    }
  }
  return best;
}

// Expose the per-speaker stats + helpers so the dev console's Speakers tab
// can render them without duplicating the tracking logic. The scoreboard
// floating panel has been removed; the dev console is now the single
// canonical view of who's talking and how.
window.sophistSpeakerStats = speakerStats;
window.sophistDominantTone = dominantTone;
window.sophistMakeSpeakerAvatar = makeSpeakerAvatar;

function updateSpeakerDisplay(label, displayName) {
  knownSpeakers.set(label, displayName);
  for (const card of cards.values()) {
    if (card.dataset.speakerLabel === label) {
      // Re-render the avatar so the initial picks up the new display name.
      const slot = card.querySelector(".speaker-avatar-slot");
      if (slot) {
        slot.innerHTML = "";
        slot.appendChild(makeSpeakerAvatar(label, displayName));
      }
    }
  }
}

// --- Device picker ---

function refreshAudioLabel() {
  const lo = selectedLoopbackName ? truncate(selectedLoopbackName, 18) : "—";
  const mic = selectedMicIndex === null ? "off" : truncate(selectedMicName || "mic", 14);
  $("#audio-label").textContent = `${lo} · 🎙 ${mic}`;
}

async function loadDevices() {
  try {
    const r = await fetch("/api/devices");
    const data = await r.json();
    const devices = data.devices || [];
    if (devices.length === 0) return;

    const loopback = devices.filter((d) => d.is_loopback);
    const mics = devices.filter((d) => !d.is_loopback);

    // Default selections, per group.
    const defaultLoopback = loopback.find((d) => d.is_default) || loopback[0];
    if (defaultLoopback) {
      selectedLoopbackIndex = defaultLoopback.index;
      selectedLoopbackName = defaultLoopback.name;
    }
    // Mic defaults to OFF — opt-in, not opt-out. Users who want mic capture
    // pick it explicitly so we never start recording someone unexpectedly.
    selectedMicIndex = null;
    selectedMicName = "";
    refreshAudioLabel();

    const btn = $("#btn-audio");
    let dropdown = btn.querySelector(".device-dropdown");
    if (dropdown) dropdown.remove();

    dropdown = document.createElement("div");
    dropdown.className = "device-dropdown";
    dropdown.hidden = true;

    const appendHeader = (text) => {
      const h = document.createElement("div");
      h.className = "device-group-header";
      h.textContent = text;
      dropdown.appendChild(h);
    };

    if (loopback.length) {
      appendHeader("System audio (other parties)");
      for (const d of loopback) {
        const item = document.createElement("div");
        item.className = "device-item";
        item.textContent = d.name + (d.is_default ? " (default)" : "");
        item.dataset.kind = "loopback";
        item.dataset.deviceIndex = String(d.index);
        item.addEventListener("click", (e) => {
          e.stopPropagation();
          selectedLoopbackIndex = d.index;
          selectedLoopbackName = d.name;
          markSelected(dropdown, "loopback", d.index);
          refreshAudioLabel();
          dropdown.hidden = true;
        });
        dropdown.appendChild(item);
      }
    }

    if (mics.length) {
      appendHeader("Microphone (your voice)");
      // Sentinel: explicit "no mic" choice. Default selected.
      const offItem = document.createElement("div");
      offItem.className = "device-item selected";
      offItem.textContent = "None — no mic capture";
      offItem.dataset.kind = "mic";
      offItem.dataset.deviceIndex = "off";
      offItem.addEventListener("click", (e) => {
        e.stopPropagation();
        selectedMicIndex = null;
        selectedMicName = "";
        markSelected(dropdown, "mic", "off");
        refreshAudioLabel();
        dropdown.hidden = true;
      });
      dropdown.appendChild(offItem);
      for (const d of mics) {
        const item = document.createElement("div");
        item.className = "device-item";
        item.textContent = d.name + (d.is_default ? " (default)" : "");
        item.dataset.kind = "mic";
        item.dataset.deviceIndex = String(d.index);
        item.addEventListener("click", (e) => {
          e.stopPropagation();
          selectedMicIndex = d.index;
          selectedMicName = d.name;
          markSelected(dropdown, "mic", d.index);
          refreshAudioLabel();
          dropdown.hidden = true;
        });
        dropdown.appendChild(item);
      }
    }

    // Pre-mark the default loopback item.
    if (defaultLoopback) {
      markSelected(dropdown, "loopback", defaultLoopback.index);
    }

    btn.appendChild(dropdown);

    btn.addEventListener("click", () => {
      dropdown.hidden = !dropdown.hidden;
    });
  } catch (err) {
    console.error("Failed to load devices:", err);
  }
}

function markSelected(dropdown, kind, index) {
  const wanted = String(index);
  for (const item of dropdown.querySelectorAll(`.device-item[data-kind="${kind}"]`)) {
    if (item.dataset.deviceIndex === wanted) {
      item.classList.add("selected");
    } else {
      item.classList.remove("selected");
    }
  }
}

function truncate(str, max) {
  return str.length > max ? str.slice(0, max - 1) + "…" : str;
}

// --- Capture start/stop ---

const pauseBtn = $("#btn-pause");
const pauseLabel = $("#pause-label");

pauseBtn.addEventListener("click", async () => {
  if (!capturing) {
    try {
      const r = await fetch("/api/capture/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          loopback_device_index: selectedLoopbackIndex,
          mic_device_index: selectedMicIndex,
        }),
      });
      if (!r.ok) {
        const data = await r.json().catch(() => ({}));
        alert(data.detail || "Failed to start capture.");
        return;
      }
      capturing = true;
      pauseLabel.textContent = "Stop";
      pauseBtn.querySelector(".icon").textContent = "⏹";
    } catch (err) {
      alert("Failed to start capture: " + err.message);
    }
  } else {
    await fetch("/api/capture/stop", { method: "POST" });
    capturing = false;
    pauseLabel.textContent = "Start";
    pauseBtn.querySelector(".icon").textContent = "▶";
  }
});

function handleCaptureState(data) {
  if (data.state === "listening") {
    capturing = true;
    pauseLabel.textContent = "Stop";
    pauseBtn.querySelector(".icon").textContent = "⏹";
    setStatus("live", "Listening");
  } else {
    capturing = false;
    pauseLabel.textContent = "Start";
    pauseBtn.querySelector(".icon").textContent = "▶";
    setStatus("paused", data.state);
  }
}

// --- Persona editor ---

const personaModal = $("#persona-modal");
const personaText = $("#persona-text");
const strictToggle = $("#strict-toggle");
const presetButtons = $("#preset-buttons");
const savedButtons = $("#saved-buttons");
const savedRow = $("#saved-row");

$("#btn-persona").addEventListener("click", openPersonaModal);
$("#persona-close").addEventListener("click", (e) => {
  e.stopPropagation();
  personaModal.hidden = true;
});
// Click on backdrop (outside modal-content) to close
personaModal.addEventListener("click", (e) => {
  if (e.target === personaModal) personaModal.hidden = true;
});
$("#persona-save").addEventListener("click", savePersona);
strictToggle.addEventListener("change", () => updatePersona({ strict_mode: strictToggle.checked }));

async function openPersonaModal() {
  personaModal.hidden = false;
  const r = await fetch("/api/persona");
  const data = await r.json();
  personaText.value = data.text || "";
  strictToggle.checked = !!data.strict_mode;

  presetButtons.innerHTML = "";
  for (const p of data.presets || []) {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.textContent = p.name;
    btn.title = p.description;
    btn.addEventListener("click", () => { personaText.value = p.text; });
    presetButtons.appendChild(btn);
  }

  if (data.history && data.history.length) {
    savedRow.hidden = false;
    savedButtons.innerHTML = "";
    for (const h of data.history) {
      const btn = document.createElement("button");
      btn.className = "saved-btn";
      btn.textContent = h.name;
      btn.addEventListener("click", () => { personaText.value = h.text; strictToggle.checked = h.strict_mode; });
      savedButtons.appendChild(btn);
    }
  } else {
    savedRow.hidden = true;
  }
}

async function updatePersona(body) {
  await fetch("/api/persona", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

async function savePersona() {
  const body = { text: personaText.value, strict_mode: strictToggle.checked };
  await updatePersona(body);
  updatePersonaIndicator(body);
  const saveName = $("#save-name").value.trim();
  if (saveName) {
    await fetch("/api/persona/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: saveName }),
    });
    $("#save-name").value = "";
  }
  personaModal.hidden = true;
}

// --- Boot ---

// Change pause button to "Start" initially
pauseLabel.textContent = "Start";
pauseBtn.querySelector(".icon").textContent = "▶";

async function loadInitialPersona() {
  try {
    const r = await fetch("/api/persona");
    const data = await r.json();
    updatePersonaIndicator(data);
  } catch (err) {
    console.error("Failed to load persona:", err);
  }
}

connect();
loadDevices();
loadInitialPersona();
initDevConsole();
