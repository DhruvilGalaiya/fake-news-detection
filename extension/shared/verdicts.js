/* Shared verdict palette + renderer helpers for popup and side panel. */
const VL_VERDICTS = {
  VERIFIED: { label: "Verified", color: "#15803d", icon: "✓" },
  LIKELY_TRUE: { label: "Likely true", color: "#4d7c0f", icon: "✓" },
  UNVERIFIED: { label: "Unverified", color: "#a16207", icon: "?" },
  MISLEADING: { label: "Misleading", color: "#c2410c", icon: "!" },
  LIKELY_FALSE: { label: "Likely false", color: "#b91c1c", icon: "!" },
  FALSE: { label: "False", color: "#991b1b", icon: "✗" },
  SATIRE: { label: "Satire", color: "#6d28d9", icon: "☺" },
};

const VL_TIER = {
  fact_checker: "Fact-checker", wire_service: "Wire service", high_credibility: "Trusted outlet",
  unknown: "Unrated source", satire: "Satire", low_credibility: "Low credibility",
};

function vlEsc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function vlGauge(score, color) {
  const r = 38, c = 2 * Math.PI * r, frac = Math.max(0, Math.min(100, score)) / 100;
  return `<svg viewBox="0 0 100 100" width="92" height="92" role="img" aria-label="Credibility ${score} of 100">
    <circle cx="50" cy="50" r="${r}" fill="none" stroke="currentColor" stroke-opacity=".12" stroke-width="9"/>
    <circle cx="50" cy="50" r="${r}" fill="none" stroke="${color}" stroke-width="9" stroke-linecap="round"
      stroke-dasharray="${c * frac} ${c}" transform="rotate(-90 50 50)"/>
    <text x="50" y="54" text-anchor="middle" font-size="24" font-weight="700" fill="currentColor">${score}</text>
    <text x="50" y="70" text-anchor="middle" font-size="9" fill="currentColor" opacity=".6">/ 100</text></svg>`;
}

function vlBar(label, value, color = "#334155", note = "") {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  const pct = Math.round(value * 100);
  return `<div class="bar"><div class="bar-head"><span>${vlEsc(label)}</span><span>${pct}%${note ? ` <span class="muted">${vlEsc(note)}</span>` : ""}</span></div>
    <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color}"></div></div></div>`;
}

async function vlActiveTabId() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab?.id ?? -1;
}
