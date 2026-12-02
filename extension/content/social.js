/* Inline credibility chips for social-media feeds (X/Twitter, Reddit, Facebook, LinkedIn, Bluesky, Threads).
 * Posts are only analysed when they scroll into view, batched, and cached by text hash. */
(() => {
  const SITES = [
    { test: /(^|\.)(x|twitter)\.com$/, post: 'article[data-testid="tweet"]', text: '[data-testid="tweetText"]' },
    { test: /(^|\.)reddit\.com$/, post: "shreddit-post, div.thing.link",
      text: '[slot="title"], a[id^="post-title"], [slot="text-body"], a.title', joinAll: true },
    { test: /(^|\.)facebook\.com$/, post: 'div[role="article"]', text: '[data-ad-preview="message"], div[data-ad-comet-preview="message"]' },
    { test: /(^|\.)linkedin\.com$/, post: "div.feed-shared-update-v2", text: ".update-components-text, .feed-shared-inline-show-more-text" },
    { test: /(^|\.)bsky\.app$/, post: '[data-testid^="feedItem-"], [data-testid^="postThreadItem-"]', text: '[data-testid="postText"]' },
    { test: /(^|\.)threads\.(net|com)$/, post: "div[data-pressable-container]", text: "span[dir='auto']", joinAll: true },
  ];

  const site = SITES.find((s) => s.test.test(location.hostname));
  const seen = new WeakSet();
  const queue = new Map(); // id -> {el, anchor, text}
  const cache = new Map(); // text hash -> result
  let flushTimer = null, counter = 0;

  function postText(el) {
    const nodes = site.joinAll ? [...el.querySelectorAll(site.text)] : [el.querySelector(site.text)].filter(Boolean);
    const text = nodes.map((n) => n.innerText || n.textContent || "").join(". ").replace(/\s+/g, " ").trim();
    return { text, anchor: nodes[nodes.length - 1] || el };
  }

  function hash(s) {
    let h = 0;
    for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
    return String(h);
  }

  function attach(item, result) {
    if (item.el.querySelector("verilens-chip")) return;
    const chip = window.VeriLensUI.makeChip(result, () => {
      chrome.runtime.sendMessage({ type: "OPEN_PANEL" });
      chrome.runtime.sendMessage({ type: "VERIFY_TEXT", text: item.text, url: location.href, title: "" });
    });
    item.anchor.insertAdjacentElement("afterend", chip);
  }

  async function flush() {
    flushTimer = null;
    const items = [...queue.entries()].slice(0, 30);
    items.forEach(([id]) => queue.delete(id));
    if (!items.length) return;
    const res = await chrome.runtime.sendMessage({
      type: "ANALYZE_BATCH", items: items.map(([id, it]) => ({ id, text: it.text.slice(0, 4000), url: location.href })),
    });
    if (!res?.ok) return;
    const byId = new Map(res.data.map((r) => [r.id, r]));
    for (const [id, it] of items) {
      const r = byId.get(id);
      if (!r) continue;
      cache.set(hash(it.text), r);
      attach(it, r);
    }
    if (queue.size) flushTimer = setTimeout(flush, 600);
  }

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      io.unobserve(e.target);
      const { text, anchor } = postText(e.target);
      if (text.length < 60 || text.split(" ").length < 10) continue; // too short to judge
      const item = { el: e.target, anchor, text };
      const hit = cache.get(hash(text));
      if (hit) { attach(item, hit); continue; }
      queue.set(`p${++counter}`, item);
      if (!flushTimer) flushTimer = setTimeout(flush, 800);
    }
  }, { rootMargin: "200px" });

  function scan() {
    document.querySelectorAll(site.post).forEach((el) => {
      if (seen.has(el)) return;
      seen.add(el);
      io.observe(el);
    });
  }

  function start() {
    if (!site) return false;
    scan();
    let pending = false;
    new MutationObserver(() => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; scan(); });
    }).observe(document.body, { childList: true, subtree: true });
    return true;
  }

  window.VeriLensSocial = { isSocial: () => Boolean(site), start };
})();
