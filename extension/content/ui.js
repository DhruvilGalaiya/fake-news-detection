/* In-page UI: floating verdict badge, sentence highlights, inline chips for social posts.
 * Everything renders inside a shadow root so the host page's CSS can't break it (and vice versa). */
(() => {
  const VERDICTS = {
    VERIFIED: { label: "Verified", color: "#15803d", bg: "#f0fdf4", icon: "✓" },
    LIKELY_TRUE: { label: "Likely true", color: "#3f6212", bg: "#f7fee7", icon: "✓" },
    UNVERIFIED: { label: "Unverified", color: "#a16207", bg: "#fefce8", icon: "?" },
    MISLEADING: { label: "Misleading", color: "#c2410c", bg: "#fff7ed", icon: "!" },
    LIKELY_FALSE: { label: "Likely false", color: "#b91c1c", bg: "#fef2f2", icon: "!" },
    FALSE: { label: "False", color: "#991b1b", bg: "#fef2f2", icon: "✗" },
    SATIRE: { label: "Satire", color: "#6d28d9", bg: "#f5f3ff", icon: "☺" },
  };

  const BADGE_CSS = `
    :host { all: initial; }
    .wrap { position: fixed; right: 18px; bottom: 18px; z-index: 2147483646; font: 13px/1.4 -apple-system, "Segoe UI", Roboto, system-ui, sans-serif; color: #0f172a; }
    .pill { display: flex; align-items: center; gap: 10px; background: #fff; border: 1px solid #e2e8f0; border-left: 4px solid var(--c);
            border-radius: 12px; padding: 8px 12px 8px 10px; box-shadow: 0 8px 24px rgba(15,23,42,.14); cursor: pointer; max-width: 340px;
            transition: transform .15s ease, box-shadow .15s ease; }
    .pill:hover { transform: translateY(-1px); box-shadow: 0 12px 28px rgba(15,23,42,.18); }
    .icon { width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; color: #fff; background: var(--c); font-weight: 700; flex: none; }
    .brand { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; color: #64748b; }
    .verdict { font-weight: 650; color: var(--c); }
    .score { margin-left: auto; font-variant-numeric: tabular-nums; font-weight: 700; color: #334155; padding-left: 6px; }
    .spin { width: 16px; height: 16px; border: 2px solid #cbd5e1; border-top-color: #334155; border-radius: 50%; animation: s .8s linear infinite; flex: none; }
    @keyframes s { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) { .spin { animation-duration: 2.4s; } .pill { transition: none; } }
    .card { margin-bottom: 8px; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 14px; width: 320px;
            box-shadow: 0 12px 32px rgba(15,23,42,.16); display: none; }
    .card.open { display: block; }
    .card h4 { margin: 0 0 6px; font-size: 14px; color: var(--c); }
    .card ul { margin: 6px 0; padding-left: 16px; }
    .card li { margin: 3px 0; }
    .flag { display: inline-block; margin: 2px 4px 2px 0; padding: 2px 7px; border-radius: 999px; background: #f1f5f9; font-size: 11px; color: #334155; }
    .flag.warn { background: #fff7ed; color: #9a3412; }
    .src { font-size: 12px; color: #475569; margin-top: 6px; }
    .row { display: flex; gap: 8px; margin-top: 10px; }
    button { all: unset; cursor: pointer; padding: 6px 10px; border-radius: 8px; background: #0f172a; color: #fff; font-size: 12px; font-weight: 600; }
    button.ghost { background: #f1f5f9; color: #0f172a; }
    .x { margin-left: 4px; color: #94a3b8; font-size: 14px; padding: 0 2px; }
    .stage { font-size: 11px; color: #64748b; }
  `;

  let host, root, state = { result: null, stage: null, loading: false, error: null };

  function ensureBadge() {
    if (host && document.documentElement.contains(host)) return;
    host = document.createElement("verilens-badge");
    root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${BADGE_CSS}</style><div class="wrap"><div class="card"></div><div class="pill"></div></div>`;
    document.documentElement.appendChild(host);
    root.querySelector(".pill").addEventListener("click", (e) => {
      if (e.target.classList.contains("x")) { host.remove(); return; }
      root.querySelector(".card").classList.toggle("open");
    });
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function render() {
    ensureBadge();
    const pill = root.querySelector(".pill");
    const card = root.querySelector(".card");
    const r = state.result;
    if (state.error && !r) {
      pill.style.setProperty("--c", "#64748b");
      pill.innerHTML = `<div class="icon">!</div><div><div class="brand">VeriLens</div><div>${esc(state.error)}</div></div><span class="x" title="Hide">×</span>`;
      card.innerHTML = "";
      return;
    }
    if (!r) {
      pill.style.setProperty("--c", "#334155");
      pill.innerHTML = `<div class="spin"></div><div><div class="brand">VeriLens</div><div>Analyzing this article…</div></div><span class="x" title="Hide">×</span>`;
      return;
    }
    const v = VERDICTS[r.verdict] || VERDICTS.UNVERIFIED;
    const verifying = state.stage === "fast" && state.loading;
    pill.style.setProperty("--c", v.color);
    card.style.setProperty("--c", v.color);
    pill.innerHTML = `
      ${verifying ? '<div class="spin"></div>' : `<div class="icon">${v.icon}</div>`}
      <div><div class="brand">VeriLens ${verifying ? "· checking sources…" : ""}</div>
      <div class="verdict">${esc(v.label)}</div></div>
      <div class="score" title="Credibility score (0-100)">${r.credibility_score}</div>
      <span class="x" title="Hide">×</span>`;
    const reasons = (r.reasons || []).slice(0, 4).map((x) => `<li>${esc(x)}</li>`).join("");
    const flags = (r.flags || []).map((f) => `<span class="flag ${f.severity === "warn" ? "warn" : ""}">${esc(f.text)}</span>`).join("");
    const sup = (r.supporting_sources || []).slice(0, 4).join(", ");
    const ref = (r.refuting_sources || []).slice(0, 4).join(", ");
    card.innerHTML = `
      <h4>${esc(r.headline)}</h4>
      <div class="stage">${state.stage === "verified" ? "Checked against fact-checkers & trusted outlets" : "Quick model analysis — web verification in progress"} · confidence ${(r.confidence * 100).toFixed(0)}%</div>
      <ul>${reasons}</ul>
      ${sup ? `<div class="src">✓ Verified with: <b>${esc(sup)}</b></div>` : ""}
      ${ref ? `<div class="src">✗ Contradicted by: <b>${esc(ref)}</b></div>` : ""}
      <div style="margin-top:6px">${flags}</div>
      <div class="row"><button class="full">Full report</button><button class="ghost again">Re-check</button></div>`;
    card.querySelector(".full").onclick = () => chrome.runtime.sendMessage({ type: "OPEN_PANEL" });
    card.querySelector(".again").onclick = () => window.dispatchEvent(new CustomEvent("verilens:rescan"));
  }

  function setState(patch) {
    state = { ...state, ...patch };
    render();
  }

  /* ---------------------------------------------------------------- highlights */
  function clearHighlights() {
    document.querySelectorAll("mark.verilens-hl").forEach((m) => {
      const t = document.createTextNode(m.textContent);
      m.replaceWith(t);
    });
  }

  function highlightSentences(items) {
    clearHighlights();
    const scope = document.querySelector("article") || document.querySelector("main") || document.body;
    for (const it of items || []) {
      const needle = it.text.slice(0, 60).trim();
      if (needle.length < 20) continue;
      const walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(needle);
        if (idx === -1) continue;
        const end = Math.min(node.nodeValue.length, idx + it.text.length);
        const range = document.createRange();
        range.setStart(node, idx);
        range.setEnd(node, end);
        const mark = document.createElement("mark");
        mark.className = "verilens-hl";
        mark.title = `VeriLens: ${it.reason} (${Math.round(it.score * 100)}%)`;
        mark.style.cssText = "background: rgba(251,146,60,.28); border-bottom: 2px solid #ea580c; color: inherit; padding: 0 1px; border-radius: 2px;";
        try { range.surroundContents(mark); } catch (_) { /* crosses element boundary - skip */ }
        break;
      }
    }
  }

  /* ---------------------------------------------------------------- social post chips */
  const CHIP_CSS = `
    :host { all: initial; }
    .chip { display: inline-flex; align-items: center; gap: 5px; margin: 4px 0; padding: 2px 8px 2px 6px; border-radius: 999px;
            font: 600 11px/1.6 -apple-system, "Segoe UI", Roboto, system-ui, sans-serif; color: var(--c); background: var(--bg);
            border: 1px solid color-mix(in srgb, var(--c) 30%, transparent); cursor: pointer; user-select: none; }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--c); }
    .chip:hover { filter: brightness(.97); }
  `;

  function makeChip(result, onClick) {
    const v = VERDICTS[result.verdict] || VERDICTS.UNVERIFIED;
    const el = document.createElement("verilens-chip");
    const sr = el.attachShadow({ mode: "open" });
    const flag = (result.flags || [])[0];
    sr.innerHTML = `<style>${CHIP_CSS}</style>
      <span class="chip" style="--c:${v.color};--bg:${v.bg}" title="VeriLens: ${esc(result.headline)}${flag ? " · " + esc(flag.text) : ""} — click to verify with live sources">
        <span class="dot"></span>VeriLens · ${esc(v.label)} · ${result.credibility_score}</span>`;
    sr.querySelector(".chip").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); onClick(); });
    return el;
  }

  window.VeriLensUI = { setState, render, highlightSentences, clearHighlights, makeChip, VERDICTS };
})();
