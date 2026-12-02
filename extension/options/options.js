const $ = (s) => document.querySelector(s);

(async () => {
  const s = (await chrome.runtime.sendMessage({ type: "GET_SETTINGS" })).data;
  $("#backendUrl").value = s.backendUrl;
  $("#autoScan").checked = s.autoScan;
  $("#socialBadges").checked = s.socialBadges;
  $("#highlight").checked = s.highlight;
  $("#disabledSites").value = (s.disabledSites || []).join("\n");
})();

$("#save").addEventListener("click", async () => {
  const backendUrl = $("#backendUrl").value.trim().replace(/\/$/, "") || "http://127.0.0.1:8000";
  const origin = new URL(backendUrl).origin + "/*";
  // custom hosts need an explicit permission grant (localhost and *.hf.space are pre-approved)
  const pre = /^(http:\/\/(127\.0\.0\.1|localhost)|https:\/\/[^/]+\.hf\.space)/.test(backendUrl);
  if (!pre) {
    const granted = await chrome.permissions.request({ origins: [origin] }).catch(() => false);
    if (!granted) { $("#saved").textContent = "Permission for that host was not granted."; return; }
  }
  await chrome.storage.sync.set({
    backendUrl,
    autoScan: $("#autoScan").checked,
    socialBadges: $("#socialBadges").checked,
    highlight: $("#highlight").checked,
    disabledSites: $("#disabledSites").value.split("\n").map((x) => x.trim()).filter(Boolean),
  });
  $("#saved").textContent = "Saved ✓";
  setTimeout(() => ($("#saved").textContent = ""), 2000);
});

$("#test").addEventListener("click", async () => {
  $("#testResult").textContent = "…";
  await chrome.storage.sync.set({ backendUrl: $("#backendUrl").value.trim().replace(/\/$/, "") });
  const r = await chrome.runtime.sendMessage({ type: "HEALTH" });
  $("#testResult").textContent = r?.ok ? (r.data.ready ? "Connected — models ready ✓" : "Connected — models warming up…") : `Failed: ${r?.error}`;
});
