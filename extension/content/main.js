/* Content-script entry point. Runs at document_idle (so no DOMContentLoaded wait — that event has
 * already fired by then, which is why the original extension never ran). */
(() => {
  if (window.__verilensLoaded) return;
  window.__verilensLoaded = true;

  const UI = window.VeriLensUI;
  let settings = null;
  let lastScanned = "";
  let scanning = false;

  function siteDisabled() {
    return (settings.disabledSites || []).some((d) => d && (location.hostname === d || location.hostname.endsWith("." + d)));
  }

  async function scan(force = false) {
    if (scanning) return;
    const url = location.href.split("#")[0];
    if (!force && url === lastScanned) return;
    const check = window.VeriLensExtract.looksLikeArticle();
    if (!force && !check.ok) return;
    const art = window.VeriLensExtract.extractArticle();
    if (art.text.split(/\s+/).length < (force ? 15 : 60)) { // short satire/news pieces are common
      if (force) UI.setState({ result: null, error: "Not enough article text found on this page — select text and right-click → Verify with VeriLens." });
      return;
    }
    scanning = true;
    lastScanned = url;
    UI.setState({ result: null, stage: null, loading: true, error: null });
    try {
      await chrome.runtime.sendMessage({ type: "ANALYZE_PAGE", payload: { text: art.text, title: art.title, url: art.url, explain: true } });
    } finally {
      scanning = false;
    }
  }

  chrome.runtime.onMessage.addListener((msg) => {
    switch (msg.type) {
      case "VERILENS_LOADING":
        UI.setState({ loading: true, error: null });
        break;
      case "VERILENS_RESULT":
        UI.setState({ result: msg.result, stage: msg.stage, loading: msg.stage !== "verified", error: null });
        if (settings?.highlight && msg.result?.highlights?.length) UI.highlightSentences(msg.result.highlights);
        break;
      case "VERILENS_ERROR":
        UI.setState({ loading: false, error: msg.error });
        break;
      case "VERILENS_RESCAN":
        scan(true);
        break;
    }
  });

  window.addEventListener("verilens:rescan", () => scan(true));

  (async () => {
    const res = await chrome.runtime.sendMessage({ type: "GET_SETTINGS" });
    settings = res?.data || { autoScan: true, socialBadges: true, highlight: true, disabledSites: [] };
    if (siteDisabled()) return;
    if (window.VeriLensSocial.isSocial()) {
      if (settings.socialBadges) window.VeriLensSocial.start();
      return;
    }
    if (settings.autoScan) {
      scan(false);
      // single-page apps change URL without reloading: rescan on navigation
      let href = location.href;
      setInterval(() => {
        if (location.href !== href) {
          href = location.href;
          UI.clearHighlights();
          setTimeout(() => scan(false), 1200);
        }
      }, 1000);
    }
  })();
})();
