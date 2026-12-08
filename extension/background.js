/* VeriLens service worker.
 * All network traffic goes through here: content scripts run in the page's origin and would be
 * blocked by CORS / Private Network Access when calling a localhost backend. Extension service
 * workers with host_permissions are not.
 */

const DEFAULTS = {
  backendUrl: "http://127.0.0.1:8000",
  autoScan: true,
  socialBadges: true,
  highlight: true,
  disabledSites: ["mail.google.com", "docs.google.com", "drive.google.com", "github.com", "localhost", "127.0.0.1"],
};

const VERDICT_BADGE = {
  VERIFIED: { text: "✓", color: "#15803d" },
  LIKELY_TRUE: { text: "✓", color: "#4d7c0f" },
  UNVERIFIED: { text: "?", color: "#a16207" },
  MISLEADING: { text: "!", color: "#c2410c" },
  LIKELY_FALSE: { text: "!", color: "#b91c1c" },
  FALSE: { text: "✗", color: "#991b1b" },
  SATIRE: { text: "S", color: "#6d28d9" },
};

async function getSettings() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  return { ...DEFAULTS, ...s };
}

/* Backend requests go through an offscreen extension page: Chrome's Local Network Access protection can
 * stall service-worker fetches to 127.0.0.1 forever, while fetches from an extension page go through. */
let offscreenReady = null;
async function ensureOffscreen() {
  if (!chrome.offscreen) return false;
  if (!offscreenReady) {
    offscreenReady = (async () => {
      const has = chrome.offscreen.hasDocument ? await chrome.offscreen.hasDocument() : false;
      if (!has) {
        await chrome.offscreen.createDocument({
          url: "offscreen/offscreen.html",
          reasons: ["WORKERS"],
          justification: "Relay requests to the local VeriLens backend (blocked from the service worker by Local Network Access).",
        }).catch((e) => { if (!String(e).includes("single offscreen")) throw e; });
      }
      return true;
    })().catch((e) => { offscreenReady = null; console.warn("VeriLens: offscreen relay unavailable", e); return false; });
  }
  return offscreenReady;
}

async function api(path, body, timeoutMs = 25000) {
  const { backendUrl } = await getSettings();
  const url = backendUrl.replace(/\/$/, "") + path;
  const init = {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  };
  let res;
  if (await ensureOffscreen()) {
    const r = await chrome.runtime.sendMessage({ target: "verilens-offscreen", type: "FETCH", url, init, timeoutMs });
    if (!r) throw new Error("Backend not reachable — offscreen relay did not answer");
    if (!r.ok) {
      if (r.aborted) throw new Error("Backend timed out");
      throw new Error(r.error.includes("Failed to fetch") ? "Backend not reachable — is the VeriLens server running?" : r.error);
    }
    res = { ok: r.status >= 200 && r.status < 300, status: r.status, text: async () => r.body, json: async () => JSON.parse(r.body) };
  } else {
    // fallback: direct fetch from the service worker
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    const local = /^http:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/.test(url);
    try {
      res = await fetch(url, { ...init, signal: ctrl.signal, ...(local ? { targetAddressSpace: "loopback" } : {}) });
    } catch (e) {
      if (e.name === "AbortError") throw new Error("Backend timed out");
      if (String(e).includes("Failed to fetch")) throw new Error("Backend not reachable — is the VeriLens server running?");
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`HTTP ${res.status}: ${detail.slice(0, 200)}`);
  }
  return await res.json();
}

/* ------------------------------------------------------------------ result store (per tab) */
async function hashKey(s) {
  const buf = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(s));
  return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function storeResult(tabId, record) {
  await chrome.storage.session.set({ [`tab:${tabId}`]: { ...record, updatedAt: Date.now() } });
  const b = VERDICT_BADGE[record?.result?.verdict];
  if (tabId >= 0) {
    if (b && record.status !== "error") {
      chrome.action.setBadgeText({ tabId, text: b.text });
      chrome.action.setBadgeBackgroundColor({ tabId, color: b.color });
    } else if (record.status === "loading") {
      chrome.action.setBadgeText({ tabId, text: "…" });
      chrome.action.setBadgeBackgroundColor({ tabId, color: "#64748b" });
    } else {
      chrome.action.setBadgeText({ tabId, text: "" });
    }
  }
}

function notifyTab(tabId, msg) {
  if (tabId >= 0) chrome.tabs.sendMessage(tabId, msg).catch(() => {});
}

/* ------------------------------------------------------------------ core flows */
async function analyzePage(tabId, payload) {
  const cacheKey = "url:" + (await hashKey(payload.url + "|" + payload.text.slice(0, 2000)));
  const cached = (await chrome.storage.session.get(cacheKey))[cacheKey];
  if (cached && Date.now() - cached.at < 30 * 60 * 1000) {
    await storeResult(tabId, { status: "done", stage: "verified", input: payload, result: cached.result });
    notifyTab(tabId, { type: "VERILENS_RESULT", stage: "verified", result: cached.result });
    return cached.result;
  }
  await storeResult(tabId, { status: "loading", stage: "fast", input: payload });
  notifyTab(tabId, { type: "VERILENS_LOADING" });
  try {
    const fast = await api("/analyze", payload, 60000);
    await storeResult(tabId, { status: "loading", stage: "fast", input: payload, result: fast });
    notifyTab(tabId, { type: "VERILENS_RESULT", stage: "fast", result: fast });
    const full = await api("/verify", payload, 120000);
    await storeResult(tabId, { status: "done", stage: "verified", input: payload, result: full });
    notifyTab(tabId, { type: "VERILENS_RESULT", stage: "verified", result: full });
    await chrome.storage.session.set({ [cacheKey]: { at: Date.now(), result: full } });
    return full;
  } catch (e) {
    const prev = (await chrome.storage.session.get(`tab:${tabId}`))[`tab:${tabId}`];
    await storeResult(tabId, { status: "error", error: String(e.message || e), input: payload, result: prev?.result });
    notifyTab(tabId, { type: "VERILENS_ERROR", error: String(e.message || e) });
    throw e;
  }
}

async function verifyText(tabId, text, url = "", title = "") {
  return analyzePage(tabId, { text, title, url, explain: true });
}

/* ------------------------------------------------------------------ messaging */
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  const tabId = msg.tabId ?? sender.tab?.id ?? -1;
  (async () => {
    switch (msg.type) {
      case "ANALYZE_PAGE":
        return analyzePage(tabId, msg.payload);
      case "VERIFY_TEXT":
        return verifyText(tabId, msg.text, msg.url, msg.title);
      case "ANALYZE_BATCH":
        return api("/analyze/batch", { items: msg.items }, 60000);
      case "GET_RESULT":
        return (await chrome.storage.session.get(`tab:${tabId}`))[`tab:${tabId}`] || null;
      case "HEALTH":
        return api("/health", null, 4000);
      case "GET_SETTINGS":
        return getSettings();
      case "OPEN_PANEL":
        if (tabId >= 0) await chrome.sidePanel.open({ tabId });
        return true;
      default:
        return null;
    }
  })()
    .then((data) => sendResponse({ ok: true, data }))
    .catch((e) => sendResponse({ ok: false, error: String(e.message || e) }));
  return true; // async response
});

/* ------------------------------------------------------------------ context menu */
chrome.runtime.onInstalled.addListener(async () => {
  chrome.contextMenus.create({ id: "verilens-verify", title: "Verify with VeriLens", contexts: ["selection"] });
  chrome.contextMenus.create({ id: "verilens-page", title: "Check this page with VeriLens", contexts: ["page"] });
  const current = await chrome.storage.sync.get(null);
  await chrome.storage.sync.set({ ...DEFAULTS, ...current });
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: false }).catch(() => {});
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (!tab?.id) return;
  chrome.sidePanel.open({ tabId: tab.id }).catch(() => {}); // user gesture -> allowed
  if (info.menuItemId === "verilens-verify" && info.selectionText) {
    verifyText(tab.id, info.selectionText.slice(0, 20000), tab.url || "", "").catch(() => {});
  } else if (info.menuItemId === "verilens-page") {
    chrome.tabs.sendMessage(tab.id, { type: "VERILENS_RESCAN", force: true }).catch(() => {});
  }
});

chrome.tabs.onRemoved.addListener((tabId) => chrome.storage.session.remove(`tab:${tabId}`));
