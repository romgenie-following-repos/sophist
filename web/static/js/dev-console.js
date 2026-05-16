// Dev console — slide-up diagnostic panel with 5 tabs.
// Spec: docs/dev-console.md.
//
// 5a (this file): panel shell, activation, tab switching, persistence.
// 5b-5f: each tab gets wired up in subsequent sub-fixes via dev-console-tabs.js.

import { initConfigTab, initLogsTab, initLLMTab, initPipelineTab, initSpeakersTab, routeDevConsoleEvent } from "./dev-console-tabs.js";

// Re-export for app.js to call from its WebSocket handler.
export { routeDevConsoleEvent };

const STORAGE_KEY = "sophist:devconsole:open";
const FRAGMENT_OPEN = "console=open";

let panel = null;
let pill = null;

function open() {
  if (!panel) return;
  panel.classList.add("open");
  panel.setAttribute("aria-hidden", "false");
  pill.classList.add("hidden-while-open");
  try { localStorage.setItem(STORAGE_KEY, "1"); } catch (_) {}
}

function close() {
  if (!panel) return;
  panel.classList.remove("open");
  panel.setAttribute("aria-hidden", "true");
  pill.classList.remove("hidden-while-open");
  try { localStorage.setItem(STORAGE_KEY, "0"); } catch (_) {}
}

function toggle() {
  if (!panel) return;
  if (panel.classList.contains("open")) close();
  else open();
}

function isOpen() {
  return !!panel && panel.classList.contains("open");
}

function switchTab(name) {
  if (!panel) return;
  for (const t of panel.querySelectorAll(".devconsole-tab")) {
    t.classList.toggle("active", t.dataset.tab === name);
  }
  for (const p of panel.querySelectorAll(".devconsole-pane")) {
    p.classList.toggle("active", p.dataset.pane === name);
  }
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || el.isContentEditable;
}

export function initDevConsole() {
  panel = document.getElementById("devconsole");
  pill = document.getElementById("devconsole-pill");
  if (!panel || !pill) {
    console.warn("Dev console DOM not found");
    return;
  }

  pill.addEventListener("click", toggle);
  document.getElementById("devconsole-close").addEventListener("click", close);

  for (const tab of panel.querySelectorAll(".devconsole-tab")) {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  }

  window.addEventListener("keydown", (e) => {
    // Ctrl+` or Cmd+` toggles (the dev-console.md spec asks for both).
    // Backtick is e.key === "`" on US keyboards.
    if (e.key === "`" && (e.ctrlKey || e.metaKey)) {
      if (isTypingTarget(e.target)) return;
      e.preventDefault();
      toggle();
      return;
    }
    if (e.key === "Escape" && isOpen()) {
      // Don't steal Esc from open modals.
      const openModal = document.querySelector(".modal:not([hidden])");
      if (openModal) return;
      close();
    }
  });

  // Initial state: URL fragment > localStorage > closed.
  if (location.hash.includes(FRAGMENT_OPEN)) {
    open();
  } else {
    let saved = null;
    try { saved = localStorage.getItem(STORAGE_KEY); } catch (_) {}
    if (saved === "1") open();
  }

  // Tab modules — each replaces its pane's placeholder content on init.
  initConfigTab();
  initLogsTab();
  initSpeakersTab();
  initLLMTab();
  initPipelineTab();
}

// Exported for the tab modules in 5b-5f to call into.
export const devConsole = {
  isOpen,
  open,
  close,
  switchTab,
};
