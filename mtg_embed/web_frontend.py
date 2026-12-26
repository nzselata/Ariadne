"""HTML/CSS/JS for mtg_embed.web -- split out from web.py the way
mtg_az/orchestrator/frontend.py is split from app.py."""

from __future__ import annotations

HOME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MTG Card Embed Viewer</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1419;
      --panel: #1a222d;
      --panel2: #141b24;
      --border: #2d3a4a;
      --text: #e8eef4;
      --muted: #8fa3b8;
      --accent: #c9a227;
      --accent-dim: #8a7020;
      --good: #5ec992;
      --bad: #d97a7a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, sans-serif;
      background: radial-gradient(circle at top, #1b2430 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    main { max-width: 1180px; margin: 0 auto; padding: 1.5rem 1.25rem 3rem; }
    h1 { margin: 0 0 0.25rem; font-size: 1.7rem; }
    h2 { margin: 0 0 0.75rem; font-size: 1.05rem; }
    .subtitle { color: var(--muted); margin-bottom: 1.25rem; font-size: 0.92rem; }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.1rem;
      margin-bottom: 1.1rem;
    }
    .row { display: flex; gap: 0.75rem; flex-wrap: wrap; align-items: flex-end; }
    .row > div { flex: 1; min-width: 160px; }
    label { display: grid; gap: 0.3rem; font-size: 0.85rem; color: var(--muted); }
    input, textarea, select {
      width: 100%;
      background: #0d1218;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.55rem 0.65rem;
      font: inherit;
    }
    textarea { min-height: 90px; resize: vertical; }
    input[type="number"] { width: 100%; }
    input[type="checkbox"] { width: auto; margin-right: 0.4rem; }
    .checkline { display: flex; align-items: center; gap: 0.3rem; font-size: 0.85rem; color: var(--text); }
    button {
      background: linear-gradient(180deg, #d4ad2a, #a98518);
      color: #111;
      border: none;
      border-radius: 8px;
      padding: 0.6rem 1rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      font-weight: 500;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .status { color: var(--muted); font-size: 0.85rem; margin-top: 0.6rem; }
    .status.err { color: var(--bad); }
    .grid34 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.5rem; }
    .grid34 label { font-size: 0.72rem; }
    .grid34 input { padding: 0.4rem 0.5rem; }
    .idx { color: var(--accent); font-weight: 600; }
    .section-title { font-size: 0.82rem; color: var(--muted); margin: 0.9rem 0 0.4rem; text-transform: uppercase; letter-spacing: 0.04em; }
    details summary { cursor: pointer; color: var(--muted); font-size: 0.85rem; margin: 0.5rem 0; }
    .search-wrap { position: relative; }
    .search-results {
      position: absolute; top: 100%; left: 0; right: 0; z-index: 20;
      background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
      margin-top: 0.25rem; max-height: 320px; overflow-y: auto;
      box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .search-hit { padding: 0.5rem 0.7rem; cursor: pointer; border-bottom: 1px solid var(--border); }
    .search-hit:last-child { border-bottom: none; }
    .search-hit:hover, .search-hit.active { background: var(--accent-dim); }
    .search-hit .name { font-weight: 600; }
    .search-hit .match-tag {
      font-size: 0.68rem; color: var(--bg); background: var(--accent);
      border-radius: 999px; padding: 0.05rem 0.45rem; margin-left: 0.4rem;
    }
    .search-hit .snippet { color: var(--muted); font-size: 0.8rem; margin-top: 0.15rem; }
    .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 1.1rem; }
    @media (max-width: 900px) { .cols { grid-template-columns: 1fr; } .grid34 { grid-template-columns: repeat(3, 1fr); } }
    .metric-tile { border: 1px solid var(--border); border-radius: 10px; padding: 0.7rem 0.85rem; margin-bottom: 0.6rem; background: rgba(255,255,255,0.02); }
    .metric-tile .label { font-size: 0.85rem; color: var(--muted); }
    .metric-tile .value { font-size: 1.3rem; font-weight: 600; margin: 0.15rem 0; }
    .pctbar { height: 6px; border-radius: 4px; background: #0d1218; overflow: hidden; margin: 0.35rem 0; }
    .pctbar > div { height: 100%; background: linear-gradient(90deg, var(--accent-dim), var(--accent)); }
    .metric-tile .note { font-size: 0.75rem; color: var(--muted); }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 0.4rem 0.5rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 500; font-size: 0.78rem; }
    tr.neighbor-row { cursor: pointer; }
    tr.neighbor-row:hover { background: rgba(255,255,255,0.03); }
    .table-wrap { overflow-x: auto; }
    .slider-row { display: flex; align-items: center; gap: 0.75rem; }
    .slider-row input[type="range"] { flex: 1; }
    .slider-label { font-size: 0.82rem; color: var(--muted); min-width: 150px; }
  </style>
</head>
<body>
  <main>
    <h1>MTG Card Embed Viewer</h1>
    <p class="subtitle" id="subtitle">Loading...</p>

    <section class="panel">
      <div class="row">
        <div>
          <label>Encoder version
            <select id="version-select"></select>
          </label>
        </div>
        <div style="flex: 2;">
          <label>Version detail
            <div id="version-detail" class="status">-</div>
          </label>
        </div>
      </div>
    </section>

    <section class="panel">
      <h2>Find a card</h2>
      <div class="search-wrap">
        <input id="search-box" type="text" placeholder="Card name, or a phrase from its oracle text (e.g. &quot;counter target spell&quot;)" autocomplete="off">
        <div id="search-results" class="search-results" style="display:none;"></div>
      </div>
      <details style="margin-top: 0.6rem;">
        <summary>Not in the catalog? Derive from a raw pipe segment</summary>
        <div class="row" style="margin-top: 0.5rem;">
          <div><label>Name<input id="derive-name" type="text" placeholder="Custom Card"></label></div>
          <div style="flex: 2;"><label>Segment (e.g. "{1}{U}{U} | Instant | Counter target spell.")<input id="derive-segment" type="text"></label></div>
          <div><button type="button" class="secondary" id="derive-btn">Derive</button></div>
        </div>
      </details>
    </section>

    <div class="cols">
      <section class="panel">
        <h2>Card input</h2>
        <label>Oracle text <span style="font-weight:400;">(text only -- cost/type/P-T live in the dims below)</span>
          <textarea id="oracle-text" placeholder="Leave blank for a vanilla creature."></textarea>
        </label>

        <div class="section-title">Cost</div>
        <div class="grid34" style="grid-template-columns: repeat(2, 1fr);">
          <label><span class="idx">[0]</span> CMC<input id="f-cmc" type="number" step="1" value="0"></label>
          <label><span class="idx">[1]</span> Generic<input id="f-generic" type="number" step="1" value="0"></label>
        </div>

        <div class="section-title">Pips</div>
        <div class="grid34">
          <label><span class="idx">[2]</span> W<input id="f-pip-W" type="number" step="1" value="0"></label>
          <label><span class="idx">[3]</span> U<input id="f-pip-U" type="number" step="1" value="0"></label>
          <label><span class="idx">[4]</span> B<input id="f-pip-B" type="number" step="1" value="0"></label>
          <label><span class="idx">[5]</span> R<input id="f-pip-R" type="number" step="1" value="0"></label>
          <label><span class="idx">[6]</span> G<input id="f-pip-G" type="number" step="1" value="0"></label>
          <label><span class="idx">[7]</span> C<input id="f-pip-C" type="number" step="1" value="0"></label>
        </div>

        <div class="section-title">Produces (mana fixing)</div>
        <div class="grid34">
          <div class="checkline"><input id="f-prod-W" type="checkbox"><span class="idx">[8]</span> W</div>
          <div class="checkline"><input id="f-prod-U" type="checkbox"><span class="idx">[9]</span> U</div>
          <div class="checkline"><input id="f-prod-B" type="checkbox"><span class="idx">[10]</span> B</div>
          <div class="checkline"><input id="f-prod-R" type="checkbox"><span class="idx">[11]</span> R</div>
          <div class="checkline"><input id="f-prod-G" type="checkbox"><span class="idx">[12]</span> G</div>
          <div class="checkline"><input id="f-prod-C" type="checkbox"><span class="idx">[13]</span> C</div>
        </div>
        <div class="checkline" style="margin-top: 0.4rem;"><input id="f-prod-any" type="checkbox"><span class="idx">[14]</span> Produces any colour</div>

        <div class="section-title">Type</div>
        <div class="grid34">
          <div class="checkline"><input id="f-type-land" type="checkbox"><span class="idx">[15]</span> Land</div>
          <div class="checkline"><input id="f-type-creature" type="checkbox"><span class="idx">[16]</span> Creature</div>
          <div class="checkline"><input id="f-type-instant" type="checkbox"><span class="idx">[17]</span> Instant</div>
          <div class="checkline"><input id="f-type-sorcery" type="checkbox"><span class="idx">[18]</span> Sorcery</div>
          <div class="checkline"><input id="f-type-enchantment" type="checkbox"><span class="idx">[19]</span> Enchant.</div>
          <div class="checkline"><input id="f-type-artifact" type="checkbox"><span class="idx">[20]</span> Artifact</div>
          <div class="checkline"><input id="f-type-planeswalker" type="checkbox"><span class="idx">[21]</span> PW</div>
          <div class="checkline"><input id="f-is-basic" type="checkbox"><span class="idx">[22]</span> Basic land</div>
        </div>

        <div class="section-title">Body</div>
        <div class="grid34" style="grid-template-columns: repeat(2, 1fr);">
          <label><span class="idx">[23]</span> Power<input id="f-power" type="number" step="1" value="0"></label>
          <label><span class="idx">[24]</span> Toughness<input id="f-toughness" type="number" step="1" value="0"></label>
        </div>

        <details>
          <summary>Alt cost (split / MDFC / adventure back face) -- dims [25-33]</summary>
          <div class="checkline" style="margin: 0.4rem 0;"><input id="f-alt" type="checkbox"><span class="idx">[25]</span> Has alt cost</div>
          <div class="grid34" style="grid-template-columns: repeat(2, 1fr);">
            <label><span class="idx">[26]</span> CMC2<input id="f-cmc2" type="number" step="1" value="0"></label>
            <label><span class="idx">[27]</span> Generic2<input id="f-generic2" type="number" step="1" value="0"></label>
          </div>
          <div class="grid34">
            <label><span class="idx">[28]</span> W2<input id="f-pip2-W" type="number" step="1" value="0"></label>
            <label><span class="idx">[29]</span> U2<input id="f-pip2-U" type="number" step="1" value="0"></label>
            <label><span class="idx">[30]</span> B2<input id="f-pip2-B" type="number" step="1" value="0"></label>
            <label><span class="idx">[31]</span> R2<input id="f-pip2-R" type="number" step="1" value="0"></label>
            <label><span class="idx">[32]</span> G2<input id="f-pip2-G" type="number" step="1" value="0"></label>
            <label><span class="idx">[33]</span> C2<input id="f-pip2-C" type="number" step="1" value="0"></label>
          </div>
        </details>

        <details>
          <summary>Raw 34-vector (model units, comma-separated)</summary>
          <textarea id="raw-vector" style="min-height: 60px; font-family: monospace; font-size: 0.8rem;"></textarea>
          <button type="button" class="secondary" id="raw-apply-btn" style="margin-top: 0.4rem;">Apply raw vector to fields above</button>
        </details>

        <div class="row" style="margin-top: 1rem;">
          <div>
            <label>Neighbours<input id="top-k" type="number" min="1" max="50" value="10"></label>
          </div>
          <div style="flex: 2;">
            <div class="slider-label">Neighbour weight (text ↔ stats)</div>
            <div class="slider-row">
              <input id="feature-weight" type="range" min="0" max="1" step="0.05" value="0.25">
              <span id="feature-weight-val">0.25</span>
            </div>
          </div>
        </div>
        <button type="button" id="evaluate-btn" style="margin-top: 0.75rem;">Evaluate</button>
        <div class="status" id="eval-status"></div>
      </section>

      <section class="panel">
        <h2>Predicted metrics</h2>
        <div id="metrics"></div>

        <h2 style="margin-top: 1.2rem;">Nearest cards</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>#</th><th>Name</th><th>Score</th><th>Text</th><th>Stats</th></tr></thead>
            <tbody id="neighbors-body"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <script>
    const FIELD_IDS = [
      "f-cmc", "f-generic",
      "f-pip-W", "f-pip-U", "f-pip-B", "f-pip-R", "f-pip-G", "f-pip-C",
      "f-prod-W", "f-prod-U", "f-prod-B", "f-prod-R", "f-prod-G", "f-prod-C",
      "f-prod-any",
      "f-type-land", "f-type-creature", "f-type-instant", "f-type-sorcery",
      "f-type-enchantment", "f-type-artifact", "f-type-planeswalker",
      "f-is-basic",
      "f-power", "f-toughness",
      "f-alt", "f-cmc2", "f-generic2",
      "f-pip2-W", "f-pip2-U", "f-pip2-B", "f-pip2-R", "f-pip2-G", "f-pip2-C",
    ];
    const SCALE_TENTH = new Set(["f-cmc", "f-generic", "f-power", "f-toughness", "f-cmc2", "f-generic2"]);
    const CHECKBOX = new Set([
      "f-prod-W", "f-prod-U", "f-prod-B", "f-prod-R", "f-prod-G", "f-prod-C", "f-prod-any",
      "f-type-land", "f-type-creature", "f-type-instant", "f-type-sorcery",
      "f-type-enchantment", "f-type-artifact", "f-type-planeswalker", "f-is-basic", "f-alt",
    ]);

    function fieldsToModelVector() {
      return FIELD_IDS.map((id) => {
        const el = document.getElementById(id);
        if (CHECKBOX.has(id)) return el.checked ? 1.0 : 0.0;
        const raw = parseFloat(el.value || "0");
        return SCALE_TENTH.has(id) ? raw / 10.0 : raw;
      });
    }

    function modelVectorToFields(vec) {
      FIELD_IDS.forEach((id, i) => {
        const el = document.getElementById(id);
        const v = vec[i] ?? 0;
        if (CHECKBOX.has(id)) {
          el.checked = v > 0.5;
        } else {
          el.value = SCALE_TENTH.has(id) ? Math.round(v * 10 * 100) / 100 : Math.round(v * 100) / 100;
        }
      });
      document.getElementById("raw-vector").value = vec.map((v) => v.toFixed(4)).join(", ");
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
    }

    let versionsCache = [];

    async function loadVersions() {
      const res = await fetch("/api/versions");
      versionsCache = await res.json();
      const sel = document.getElementById("version-select");
      sel.innerHTML = versionsCache.map((v) => {
        const tags = [v.has_strength ? "strength" : null, v.has_matchup ? "matchup" : null].filter(Boolean).join("+");
        const stepTxt = v.step != null ? `step ${v.step}` : "";
        return `<option value="${escapeHtml(v.id)}">${escapeHtml(v.id)} (${stepTxt}${tags ? ", " + tags : ""})</option>`;
      }).join("");
      updateVersionDetail();
      sel.addEventListener("change", updateVersionDetail);
    }

    function updateVersionDetail() {
      const id = document.getElementById("version-select").value;
      const v = versionsCache.find((x) => x.id === id);
      const el = document.getElementById("version-detail");
      if (!v) { el.textContent = "-"; return; }
      let txt = v.warm ? "warm" : "cold (first evaluate will take a few seconds to build the catalog cache)";
      if (v.has_strength && v.val_detail) {
        const parts = Object.entries(v.val_detail).map(([k, pair]) => `${k} r=${pair[0].toFixed(3)}`);
        txt += ` | held-out-card val: ${parts.join(", ")}`;
      } else if (!v.has_strength) {
        txt += " | no strength head (pick score only)";
      }
      el.textContent = txt;
    }

    // --- search box ---
    let searchActiveIdx = -1;
    let searchDebounce = null;
    const searchBox = document.getElementById("search-box");
    const searchResults = document.getElementById("search-results");

    function renderSearchResults(hits) {
      searchActiveIdx = -1;
      if (!hits.length) { searchResults.style.display = "none"; searchResults.innerHTML = ""; return; }
      searchResults.innerHTML = hits.map((h, i) => `
        <div class="search-hit" data-idx="${i}" data-name="${escapeHtml(h.name)}">
          <span class="name">${escapeHtml(h.name)}</span><span class="match-tag">${h.match}</span>
          <div class="snippet">${escapeHtml(h.snippet)}</div>
        </div>
      `).join("");
      searchResults.style.display = "block";
      searchResults.querySelectorAll(".search-hit").forEach((el) => {
        el.addEventListener("click", () => selectCard(el.dataset.name));
      });
    }

    searchBox.addEventListener("input", () => {
      clearTimeout(searchDebounce);
      const q = searchBox.value.trim();
      if (!q) { renderSearchResults([]); return; }
      searchDebounce = setTimeout(async () => {
        const res = await fetch(`/api/cards?q=${encodeURIComponent(q)}&limit=20`);
        renderSearchResults(await res.json());
      }, 150);
    });

    searchBox.addEventListener("keydown", (e) => {
      const hits = searchResults.querySelectorAll(".search-hit");
      if (!hits.length) return;
      if (e.key === "ArrowDown") { e.preventDefault(); searchActiveIdx = Math.min(searchActiveIdx + 1, hits.length - 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); searchActiveIdx = Math.max(searchActiveIdx - 1, 0); }
      else if (e.key === "Enter") { e.preventDefault(); if (searchActiveIdx >= 0) selectCard(hits[searchActiveIdx].dataset.name); return; }
      else if (e.key === "Escape") { renderSearchResults([]); return; }
      else return;
      hits.forEach((h, i) => h.classList.toggle("active", i === searchActiveIdx));
    });

    document.addEventListener("click", (e) => {
      if (!searchResults.contains(e.target) && e.target !== searchBox) renderSearchResults([]);
    });

    async function selectCard(name) {
      const res = await fetch(`/api/card/${encodeURIComponent(name)}`);
      if (!res.ok) return;
      const card = await res.json();
      searchBox.value = card.name;
      renderSearchResults([]);
      document.getElementById("oracle-text").value = card.oracle_text;
      modelVectorToFields(card.features);
    }

    document.getElementById("derive-btn").addEventListener("click", async () => {
      const name = document.getElementById("derive-name").value.trim();
      const segment = document.getElementById("derive-segment").value.trim();
      if (!segment) return;
      const res = await fetch("/api/derive", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, segment }),
      });
      const body = await res.json();
      document.getElementById("oracle-text").value = body.oracle_text;
      modelVectorToFields(body.features);
    });

    document.getElementById("raw-apply-btn").addEventListener("click", () => {
      const raw = document.getElementById("raw-vector").value.split(",").map((s) => parseFloat(s.trim()));
      if (raw.length !== FIELD_IDS.length || raw.some((v) => Number.isNaN(v))) {
        alert(`Expected ${FIELD_IDS.length} comma-separated numbers.`);
        return;
      }
      modelVectorToFields(raw);
    });

    document.getElementById("feature-weight").addEventListener("input", (e) => {
      document.getElementById("feature-weight-val").textContent = parseFloat(e.target.value).toFixed(2);
    });

    function pctBar(pct) {
      return `<div class="pctbar"><div style="width:${Math.max(0, Math.min(100, pct))}%;"></div></div>`;
    }

    function renderMetrics(metrics) {
      document.getElementById("metrics").innerHTML = metrics.map((m) => `
        <div class="metric-tile">
          <div class="label">${escapeHtml(m.label)}</div>
          <div class="value">${m.value.toFixed(4)} <span style="font-size:0.75rem;color:var(--muted);">(${m.percentile.toFixed(1)} pct)</span></div>
          ${pctBar(m.percentile)}
          ${m.note ? `<div class="note">${escapeHtml(m.note)}</div>` : ""}
        </div>
      `).join("");
    }

    function renderNeighbors(neighbors) {
      document.getElementById("neighbors-body").innerHTML = neighbors.map((n) => `
        <tr class="neighbor-row" data-name="${escapeHtml(n.name)}">
          <td>${n.rank}</td><td>${escapeHtml(n.name)}</td>
          <td>${n.score.toFixed(3)}</td><td>${n.text_sim.toFixed(3)}</td><td>${n.feature_sim.toFixed(3)}</td>
        </tr>
      `).join("");
      document.querySelectorAll(".neighbor-row").forEach((el) => {
        el.addEventListener("click", () => selectCard(el.dataset.name));
      });
    }

    document.getElementById("evaluate-btn").addEventListener("click", async () => {
      const statusEl = document.getElementById("eval-status");
      const btn = document.getElementById("evaluate-btn");
      btn.disabled = true;
      statusEl.className = "status";
      statusEl.textContent = "Evaluating (a cold version may take a few seconds to embed the catalog)...";
      try {
        const payload = {
          version: document.getElementById("version-select").value,
          oracle_text: document.getElementById("oracle-text").value,
          features: fieldsToModelVector(),
          top_k: parseInt(document.getElementById("top-k").value || "10", 10),
          feature_weight: parseFloat(document.getElementById("feature-weight").value),
        };
        const res = await fetch("/api/evaluate", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || "Evaluate failed");
        }
        const body = await res.json();
        renderMetrics(body.metrics);
        renderNeighbors(body.neighbors);
        statusEl.textContent = `${body.token_count} token(s) encoded.`;
        updateVersionDetail();
        const sel = document.getElementById("version-select");
        const v = versionsCache.find((x) => x.id === sel.value);
        if (v) v.warm = true;
      } catch (err) {
        statusEl.className = "status err";
        statusEl.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    async function init() {
      await loadVersions();
      const health = await (await fetch("/api/health")).json();
      document.getElementById("subtitle").textContent =
        `${health.cards.toLocaleString()} cards, ${health.versions} encoder version(s) on ${health.device}.`;
    }
    init();
  </script>
</body>
</html>
"""
