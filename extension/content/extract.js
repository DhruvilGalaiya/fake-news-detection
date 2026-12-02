/* Article detection + extraction (Mozilla Readability on a cloned DOM). */
(() => {
  const NON_NEWS_HOSTS = [
    /(^|\.)google\.[a-z.]+$/, /(^|\.)youtube\.com$/, /(^|\.)github\.com$/, /(^|\.)stackoverflow\.com$/,
    /(^|\.)amazon\.[a-z.]+$/, /(^|\.)netflix\.com$/, /(^|\.)spotify\.com$/, /(^|\.)figma\.com$/,
    /(^|\.)notion\.so$/, /(^|\.)slack\.com$/, /(^|\.)zoom\.us$/, /(^|\.)office\.com$/, /(^|\.)live\.com$/,
    /(^|\.)chatgpt\.com$/, /(^|\.)claude\.ai$/, /(^|\.)wikipedia\.org$/,
  ];

  function jsonLdTypes() {
    const types = [];
    document.querySelectorAll('script[type="application/ld+json"]').forEach((s) => {
      try {
        const walk = (o) => {
          if (!o || typeof o !== "object") return;
          if (Array.isArray(o)) return o.forEach(walk);
          const t = o["@type"];
          if (t) types.push(...(Array.isArray(t) ? t : [t]));
          if (o["@graph"]) walk(o["@graph"]);
        };
        walk(JSON.parse(s.textContent));
      } catch (_) { /* ignore malformed JSON-LD */ }
    });
    return types.map(String);
  }

  function meta(name) {
    const el = document.querySelector(`meta[property="${name}"], meta[name="${name}"]`);
    return el ? el.getAttribute("content") || "" : "";
  }

  function looksLikeArticle() {
    const host = location.hostname;
    if (NON_NEWS_HOSTS.some((re) => re.test(host))) return { ok: false, why: "non-news site" };
    if (location.pathname === "/" || location.pathname.length < 6) return { ok: false, why: "homepage" };
    const types = jsonLdTypes();
    const ogType = meta("og:type").toLowerCase();
    const newsLd = types.some((t) => /NewsArticle|ReportageNewsArticle|AnalysisNewsArticle|Article|BlogPosting|OpinionNewsArticle/i.test(t));
    const articleEl = document.querySelector("article");
    const articleWords = articleEl ? articleEl.innerText.split(/\s+/).length : 0;
    const score = (newsLd ? 2 : 0) + (ogType === "article" ? 2 : 0) + (articleWords > 250 ? 1 : 0) +
      (meta("article:published_time") ? 1 : 0);
    return { ok: score >= 2, why: `score ${score}`, newsLd, ogType };
  }

  function clean(t) {
    return (t || "").replace(/ /g, " ").replace(/[ \t]+/g, " ").replace(/\n{3,}/g, "\n\n").trim();
  }

  function extractArticle() {
    let parsed = null;
    try {
      const clone = document.cloneNode(true);
      parsed = new Readability(clone, { charThreshold: 400 }).parse();
    } catch (e) {
      console.debug("[VeriLens] Readability failed", e);
    }
    const title = clean(meta("og:title") || parsed?.title || document.title).slice(0, 400);
    let text = clean(parsed?.textContent || "");
    if (text.split(/\s+/).length < 80) {
      const art = document.querySelector("article") || document.querySelector("main");
      text = clean(art ? art.innerText : "");
    }
    return {
      title,
      text: text.slice(0, 15000),
      url: location.href.split("#")[0],
      site: parsed?.siteName || meta("og:site_name") || location.hostname,
      byline: parsed?.byline || meta("author") || "",
      published: meta("article:published_time") || parsed?.publishedTime || "",
    };
  }

  window.VeriLensExtract = { looksLikeArticle, extractArticle };
})();
