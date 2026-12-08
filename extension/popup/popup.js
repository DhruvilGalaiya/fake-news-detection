const $ = (s) => document.querySelector(s);

function show(rec) {
  const box = $("#result");
  const r = rec?.result;
  if (!rec) {
    box.innerHTML = `<span class="muted">This page hasn't been checked. VeriLens scans news articles automatically — or press <b>Scan this page</b>.</span>`;
    return;
  }
  if (!r) {
    box.innerHTML = rec.status === "error" ? `<b>Error</b><p class="muted">${vlEsc(rec.error)}</p>`
      : `<div style="display:flex;gap:10px;align-items:center"><div class="spinner"></div> Analyzing…</div>`;
    return;
  }
  const v = VL_VERDICTS[r.verdict] || VL_VERDICTS.UNVERIFIED;
  box.className = "card v";
  box.style.setProperty("--c", v.color);
  const sup = (r.supporting_sources || []).slice(0, 3).join(", ");
  const ref = (r.refuting_sources || []).slice(0, 3).join(", ");
  box.innerHTML = `${vlGauge(r.credibility_score, v.color)}
    <div><div class="label">${v.icon} ${vlEsc(v.label)}</div>
      <p>${vlEsc((r.reasons || [])[0] || r.headline)}</p>
      ${sup ? `<div class="src">✓ Verified with <b>${vlEsc(sup)}</b></div>` : ""}
      ${ref ? `<div class="src">✗ Contradicted by <b>${vlEsc(ref)}</b></div>` : ""}
      ${rec.status === "loading" ? `<p class="muted">Checking live sources…</p>` : ""}</div>`;
}

(async () => {
  const tabId = await vlActiveTabId();
  const res = await chrome.runtime.sendMessage({ type: "GET_RESULT", tabId });
  show(res?.data);
  chrome.storage.session.onChanged.addListener((c) => { if (c[`tab:${tabId}`]) show(c[`tab:${tabId}`].newValue); });

  // Health check from this extension page, not the service worker: Chrome's Local Network Access
  // permission prompt can only be shown for a page, and until it is granted the worker's requests stall.
  const h = await vlDirectHealth();
  const ready = h?.ok && h.data.ready;
  $("#status").innerHTML = `<span class="dot ${ready ? "ok" : h?.ok ? "warm" : "bad"}"></span> ${ready ? "online" : h?.ok ? "warming up" : "backend offline"}`;

  const s = (await chrome.runtime.sendMessage({ type: "GET_SETTINGS" })).data;
  for (const k of ["autoScan", "socialBadges", "highlight"]) {
    $("#" + k).checked = !!s[k];
    $("#" + k).addEventListener("change", (e) => chrome.storage.sync.set({ [k]: e.target.checked }));
  }

  $("#scan").addEventListener("click", async () => {
    try {
      await chrome.tabs.sendMessage(tabId, { type: "VERILENS_RESCAN", force: true });
    } catch (_) {
      // content script not present (page opened before install / restricted page): inject it
      await chrome.scripting.executeScript({ target: { tabId }, files: ["vendor/Readability.js", "content/extract.js", "content/ui.js", "content/social.js", "content/main.js"] })
        .then(() => setTimeout(() => chrome.tabs.sendMessage(tabId, { type: "VERILENS_RESCAN", force: true }).catch(() => {}), 400))
        .catch(() => { $("#result").innerHTML = `<span class="muted">Chrome doesn't allow extensions on this page.</span>`; });
    }
  });
  $("#panel").addEventListener("click", async () => { await chrome.sidePanel.open({ tabId }); window.close(); });
  $("#options").addEventListener("click", (e) => { e.preventDefault(); chrome.runtime.openOptionsPage(); });
})();
