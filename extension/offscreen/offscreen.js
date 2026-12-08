/* VeriLens network relay (offscreen document).
 *
 * Chrome's Local Network Access protection can hold fetches from an extension *service worker* to a
 * local backend (127.0.0.1) indefinitely, while the same request from an extension *page* goes through.
 * The service worker therefore sends every backend request here, and this page performs the fetch.
 */
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.target !== "verilens-offscreen" || msg.type !== "FETCH") return false; // not for us
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), msg.timeoutMs || 60000);
  const local = /^http:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/.test(msg.url);
  fetch(msg.url, { ...msg.init, signal: ctrl.signal, ...(local ? { targetAddressSpace: "loopback" } : {}) })
    .then(async (res) => sendResponse({ ok: true, status: res.status, body: await res.text() }))
    .catch((e) => sendResponse({ ok: false, aborted: e.name === "AbortError", error: String(e.message || e) }))
    .finally(() => clearTimeout(timer));
  return true; // async response
});
