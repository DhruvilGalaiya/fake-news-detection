/* Side panel: full credibility report for the active tab. Re-renders whenever the tab's result changes. */
const $ = (s) => document.querySelector(s);
let currentTab = -1;

function evidenceHtml(list) {
  const items = (list || []).filter((e) => e.stance !== "unrelated" || e.kind === "factcheck").slice(0, 8);
  const extra = (list || []).filter((e) => e.stance === "unrelated" && e.kind !== "factcheck").slice(0, Math.max(0, 6 - items.length));
  const all = [...items, ...extra];
  if (!all.length) return `<p class="muted">No relevant coverage found by the free search sources.</p>`;
  return all.map((e) => {
    const icon = e.stance === "supports" ? "✓" : e.stance === "refutes" ? "✗" : "•";
    const rating = e.rating ? ` · <span class="rating">Rated “${vlEsc(e.rating)}”</span>` : "";
    return `<div class="ev"><div class="stance ${e.stance}" title="${vlEsc(e.stance)}">${icon}</div><div>
      <span class="src">${vlEsc(e.source_name || e.domain)}</span> <span class="tag">${vlEsc(VL_TIER[e.tier] || e.tier)}</span>${rating}
      <a class="title" href="${vlEsc(e.url)}" target="_blank" rel="noopener noreferrer">${vlEsc(e.title)}</a>
      ${e.passage && e.passage !== e.title ? `<div class="snip">${vlEsc(e.passage.slice(0, 260))}</div>` : ""}
      <div class="muted" style="font-size:11px">relevance ${(e.relevance * 100).toFixed(0)}%${e.published ? " · " + vlEsc(String(e.published).slice(0, 16)) : ""}</div>
    </div></div>`;
  }).join("");
}

function signalsHtml(s, content) {
  if (!s) return "";
  const emo = s.emotion_scores || {};
  const topEmo = Object.entries(emo).sort((a, b) => b[1] - a[1]).slice(0, 3);
  const lean = s.political_lean;
  return `
    ${vlBar("AI-generated likelihood", s.ai_probability, "#7c3aed", s.ai_reliable ? "" : "(text too short)")}
    ${vlBar("Misinformation-style language (model)", content?.p_fake, "#dc2626")}
    ${vlBar("Clickbait / sensationalism", s.clickbait, "#ea580c")}
    ${vlBar("Manipulative language", s.manipulation, "#b45309")}
    ${vlBar("Emotional intensity", s.emotional_intensity, "#be185d")}
    ${s.subjectivity != null ? vlBar("Subjectivity (opinion)", s.subjectivity, "#0369a1") : ""}
    <div class="grid2" style="margin-top:8px">
      <div class="kv"><span>Sentiment</span><b>${vlEsc(s.sentiment || "–")}</b></div>
      <div class="kv"><span>Dominant emotion</span><b>${vlEsc(s.dominant_emotion || "–")}</b></div>
      ${topEmo.map(([k, v]) => `<div class="kv"><span>${vlEsc(k)}</span><span>${Math.round(v * 100)}%</span></div>`).join("")}
      ${lean ? `<div class="kv"><span>Political lean</span><b>${vlEsc(Object.entries(lean).sort((a, b) => b[1] - a[1])[0][0])}</b></div>` : ""}
      <div class="kv"><span>Readability</span><span>${s.readability != null ? Math.round(s.readability) : "–"}</span></div>
      <div class="kv"><span>Attribution / sentence</span><span>${s.attribution_rate != null ? s.attribution_rate.toFixed(2) : "–"}</span></div>
    </div>`;
}

function termsHtml(exp) {
  const t = exp?.transformer_tokens || exp?.tfidf_terms;
  if (!t) return "";
  const fake = (t.toward_fake || []).slice(0, 8).map(([w]) => `<span class="term fake">${vlEsc(w)}</span>`).join("");
  const real = (t.toward_real || []).slice(0, 8).map(([w]) => `<span class="term real">${vlEsc(w)}</span>`).join("");
  return `<details><summary>Why the model thinks so</summary>
    <p class="muted" style="margin:6px 0 4px">Words pushing toward misinformation</p><div class="terms">${fake || "–"}</div>
    <p class="muted" style="margin:8px 0 4px">Words pushing toward credible reporting</p><div class="terms">${real || "–"}</div></details>`;
}

function render(rec) {
  const root = $("#report");
  if (!rec) {
    root.innerHTML = $("#empty")?.outerHTML || "";
    return;
  }
  const r = rec.result;
  if (!r) {
    root.innerHTML = rec.status === "error"
      ? `<section class="card error"><b>Couldn't check this</b><p class="muted">${vlEsc(rec.error)}</p></section>`
      : `<section class="card loading"><div class="spinner"></div><div>Analyzing <b>${vlEsc(rec.input?.title || "text")}</b>…</div></section>`;
    return;
  }
  const v = VL_VERDICTS[r.verdict] || VL_VERDICTS.UNVERIFIED;
  const verifying = rec.status === "loading" && rec.stage === "fast";
  root.innerHTML = `
    <section class="card verdict" style="--c:${v.color}">
      ${vlGauge(r.credibility_score, v.color)}
      <div>
        <div class="label">${v.icon} ${vlEsc(v.label)}</div>
        <div class="headline">${vlEsc(r.headline)}</div>
        <div class="meta">
          <span class="tag">confidence ${(r.confidence * 100).toFixed(0)}%</span>
          <span class="tag">decided by ${vlEsc((r.decided_by || "").replace(/_/g, " "))}</span>
          ${r.source ? `<span class="tag">${vlEsc(r.source.name)} · ${vlEsc(VL_TIER[r.source.tier] || r.source.tier)}</span>` : ""}
          ${r.cached ? `<span class="tag">cached</span>` : ""}
        </div>
        ${verifying ? `<div class="loading" style="margin-top:8px"><div class="spinner"></div><span class="muted">Checking fact-checkers and trusted outlets…</span></div>` : ""}
      </div>
    </section>
    ${rec.status === "error" ? `<section class="card error"><b>Web verification failed</b><p class="muted">${vlEsc(rec.error)}</p></section>` : ""}
    <section class="card"><h3 class="section-title">Why</h3><ul class="reasons">${(r.reasons || []).map((x) => `<li>${vlEsc(x)}</li>`).join("")}</ul>
      ${r.llm?.rationale ? `<p class="muted" style="margin-top:6px">LLM review (${vlEsc(r.llm.provider)}): ${vlEsc(r.llm.rationale)}</p>` : ""}</section>
    ${(r.flags || []).length ? `<section class="card"><h3 class="section-title">Warnings</h3><div class="flags">${r.flags.map((f) => `<span class="flag ${f.severity === "warn" ? "warn" : ""}">${vlEsc(f.text)}</span>`).join("")}</div></section>` : ""}
    ${r.claims ? `<section class="card"><h3 class="section-title">Claims checked</h3><ul class="claims">${r.claims.map((c) => `<li>${vlEsc(c)}</li>`).join("")}</ul></section>` : ""}
    ${r.evidence ? `<section class="card"><h3 class="section-title">Evidence from the web</h3>${evidenceHtml(r.evidence)}</section>` : ""}
    <section class="card"><h3 class="section-title">Language & content signals</h3>${signalsHtml(r.signals, r.content)}</section>
    <section class="card"><h3 class="section-title">Model internals</h3>
      <div class="grid2">${Object.entries(r.content?.components || {}).map(([k, val]) => `<div class="kv"><span>${vlEsc(k.replace(/_p_fake/, "").replace(/_/g, " "))}</span><span>${Math.round(val * 100)}% fake</span></div>`).join("")}
      <div class="kv"><span>text type</span><span>${vlEsc(r.content?.text_type)}</span></div>
      <div class="kv"><span>latency</span><span>${r.latency_ms} ms</span></div></div>
      ${termsHtml(r.explanation)}</section>`;
}

async function refresh() {
  currentTab = await vlActiveTabId();
  const res = await chrome.runtime.sendMessage({ type: "GET_RESULT", tabId: currentTab });
  render(res?.data);
}

async function health() {
  const el = $("#status");
  try {
    const res = await chrome.runtime.sendMessage({ type: "HEALTH" });
    const ready = res?.ok && res.data.ready;
    el.innerHTML = `<span class="dot ${ready ? "ok" : res?.ok ? "warm" : "bad"}"></span> ${ready ? "online" : res?.ok ? "warming up" : "offline"}`;
    el.title = res?.ok ? "VeriLens backend reachable" : res?.error || "unreachable";
  } catch (_) {
    el.innerHTML = `<span class="dot bad"></span> offline`;
  }
}

$("#go").addEventListener("click", async () => {
  const text = $("#manual").value.trim();
  if (text.length < 10) return;
  $("#go").disabled = true;
  currentTab = await vlActiveTabId();
  chrome.runtime.sendMessage({ type: "VERIFY_TEXT", tabId: currentTab, text, url: "", title: "" }, () => { $("#go").disabled = false; });
});

$("#rescan").addEventListener("click", async () => {
  currentTab = await vlActiveTabId();
  chrome.tabs.sendMessage(currentTab, { type: "VERILENS_RESCAN", force: true }).catch(() => {});
});

chrome.storage.session.onChanged.addListener((changes) => {
  if (changes[`tab:${currentTab}`]) render(changes[`tab:${currentTab}`].newValue);
});
chrome.tabs.onActivated.addListener(refresh);
chrome.tabs.onUpdated.addListener((id, info) => { if (id === currentTab && info.status === "complete") refresh(); });

refresh();
health();
setInterval(health, 15000);
