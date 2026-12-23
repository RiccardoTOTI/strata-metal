(() => {
  "use strict";

  const ENGINE_ORDER = ["qwen4-t1", "qwen4-t3", "nemochonk", "muse"];
  let latestState = null;
  let selectedEngine = null;
  let activeTab = "chat";
  let chatAbort = null;
  let evtSource = null;

  const $ = (id) => document.getElementById(id);

  function fmtGB(bytes) {
    if (!bytes || bytes <= 0) return "0.0 GB";
    return (bytes / (1024 ** 3)).toFixed(1) + " GB";
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // Theme
  const savedTheme = localStorage.getItem("strata-ui-theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);
  $("theme-btn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", cur);
    localStorage.setItem("strata-ui-theme", cur);
  });

  // Copy endpoint pill
  $("endpoint-btn").addEventListener("click", async () => {
    const url = $("endpoint-btn").textContent;
    try {
      await navigator.clipboard.writeText(url);
      $("endpoint-btn").classList.add("copied");
      setTimeout(() => $("endpoint-btn").classList.remove("copied"), 900);
    } catch { /* ignore */ }
  });

  function switchTab(name) {
    activeTab = name;
    document.querySelectorAll(".tab").forEach((b) => {
      b.setAttribute("aria-selected", String(b.dataset.tab === name));
    });
    ["chat", "requests", "logs", "models"].forEach((tabName) => {
      $("tab-" + tabName).hidden = tabName !== activeTab;
    });
    if (activeTab === "logs") fetchLogs();
    if (activeTab === "models" && latestState) renderAssets(latestState);
    if (activeTab === "requests" && latestState) renderRequests(latestState.requests || []);
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Topbar update pill jumps straight to Models & Binaries
  $("update-pill").addEventListener("click", () => switchTab("models"));

  // Options drawer toggle
  $("options-toggle").addEventListener("click", () => {
    const drawer = $("options-drawer");
    const open = drawer.hidden;
    drawer.hidden = !open;
    $("options-toggle").setAttribute("aria-expanded", String(open));
    if (open && latestState) renderOptions(latestState);
  });

  async function postJson(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function showError(msg) {
    const el = $("error-banner");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.hidden = false;
    }
  }

  // Start / Stop
  $("start-stop-btn").addEventListener("click", async () => {
    if (!latestState) return;
    const btn = $("start-stop-btn");
    btn.disabled = true;
    showError("");
    try {
      const running = ["starting", "running", "external"].includes(latestState.state);
      if (running) {
        const snap = await postJson("/api/stop", { stop_external: true });
        render(snap);
      } else {
        const snap = await postJson("/api/start", { engine: selectedEngine || latestState.settings.selected_engine });
        render(snap);
      }
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false;
    }
  });

  // Save / Apply options
  function readOptionsForm() {
    const portVal = parseInt($("opt-api-port")?.value || "8080", 10);
    const patch = { api_port: Number.isFinite(portVal) ? portVal : 8080 };
    const eng = selectedEngine || latestState?.settings?.selected_engine;
    if (eng === "qwen4-t1" || eng === "qwen4-t3") {
      patch.qwen4 = {
        boost: Boolean($("opt-q4-boost")?.checked),
        arena: $("opt-q4-arena")?.value || "12.7",
        vision: $("opt-q4-vision")?.value || "off",
      };
    } else if (eng === "nemochonk") {
      patch.nemochonk = {
        context: parseInt($("opt-nc-ctx")?.value || "131072", 10),
        arena: $("opt-nc-arena")?.value || "11.0",
        spec: Boolean($("opt-nc-spec")?.checked),
        custom_model: ($("opt-nc-model")?.value || "").trim(),
      };
    } else if (eng === "muse") {
      patch.muse = {
        context: parseInt($("opt-mu-ctx")?.value || "131072", 10),
        kv_type: $("opt-mu-kv")?.value || "q4_1",
        spec: parseInt($("opt-mu-spec")?.value || "7", 10),
        reasoning_effort: $("opt-mu-effort")?.value || "xhigh",
        custom_model: ($("opt-mu-model")?.value || "").trim(),
        custom_draft: ($("opt-mu-draft")?.value || "").trim(),
      };
    }
    return patch;
  }

  $("options-save").addEventListener("click", async () => {
    try {
      showError("");
      const snap = await postJson("/api/config", { settings: readOptionsForm(), restart: false });
      render(snap);
    } catch (err) {
      showError(err.message);
    }
  });

  $("options-apply").addEventListener("click", async () => {
    try {
      showError("");
      const snap = await postJson("/api/config", { settings: readOptionsForm(), restart: true });
      render(snap);
    } catch (err) {
      showError(err.message);
    }
  });

  function renderOptions(state) {
    const s = state.settings;
    const eng = selectedEngine || s.selected_engine;
    const fields = [];

    fields.push(`
      <div class="field">
        <label for="opt-api-port">API Port</label>
        <input id="opt-api-port" type="number" min="1024" max="65535" value="${esc(s.api_port)}">
      </div>
    `);

    if (eng === "qwen4-t1" || eng === "qwen4-t3") {
      fields.push(`
        <div class="field">
          <label for="opt-q4-arena">T=1 Arena (GB)</label>
          <select id="opt-q4-arena">
            <option value="12.7" ${s.qwen4.arena === "12.7" ? "selected" : ""}>12.7 GB (Zero-Cut)</option>
            <option value="9.5" ${s.qwen4.arena === "9.5" ? "selected" : ""}>9.5 GB (Balanced)</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-q4-vision">Vision Sidecar</label>
          <select id="opt-q4-vision">
            <option value="off" ${s.qwen4.vision === "off" ? "selected" : ""}>Off</option>
            <option value="gpu" ${s.qwen4.vision === "gpu" ? "selected" : ""}>Metal GPU (elastic)</option>
            <option value="cpu" ${s.qwen4.vision === "cpu" ? "selected" : ""}>CPU (elastic)</option>
          </select>
        </div>
        <div class="field">
          <label>Metal 4 Boost</label>
          <label class="check-row"><input id="opt-q4-boost" type="checkbox" ${s.qwen4.boost ? "checked" : ""}> Zero-Cut / MMA / F16</label>
        </div>
      `);
    } else if (eng === "nemochonk") {
      fields.push(`
        <div class="field">
          <label for="opt-nc-ctx">Context</label>
          <select id="opt-nc-ctx">
            <option value="32768" ${s.nemochonk.context === 32768 ? "selected" : ""}>32K</option>
            <option value="65536" ${s.nemochonk.context === 65536 ? "selected" : ""}>64K</option>
            <option value="131072" ${s.nemochonk.context === 131072 ? "selected" : ""}>128K (default)</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-nc-arena">Expert Arena</label>
          <select id="opt-nc-arena">
            <option value="11.0" ${s.nemochonk.arena === "11.0" ? "selected" : ""}>11.0 GB</option>
            <option value="8.0" ${s.nemochonk.arena === "8.0" ? "selected" : ""}>8.0 GB</option>
            <option value="auto" ${s.nemochonk.arena === "auto" ? "selected" : ""}>Auto</option>
          </select>
        </div>
        <div class="field">
          <label>Speculative Decode</label>
          <label class="check-row"><input id="opt-nc-spec" type="checkbox" ${s.nemochonk.spec ? "checked" : ""}> Suffix draft (--spec 6)</label>
        </div>
        <div class="field">
          <label for="opt-nc-model">Custom GGUF Path</label>
          <input id="opt-nc-model" type="text" placeholder="Auto-detect" value="${esc(s.nemochonk.custom_model)}">
        </div>
      `);
    } else if (eng === "muse") {
      fields.push(`
        <div class="field">
          <label for="opt-mu-ctx">Context</label>
          <select id="opt-mu-ctx">
            <option value="32768" ${s.muse.context === 32768 ? "selected" : ""}>32K</option>
            <option value="65536" ${s.muse.context === 65536 ? "selected" : ""}>64K</option>
            <option value="131072" ${s.muse.context === 131072 ? "selected" : ""}>128K (default)</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-mu-kv">Global KV Type</label>
          <select id="opt-mu-kv">
            <option value="q4_1" ${s.muse.kv_type === "q4_1" ? "selected" : ""}>Q4_1 (Compact)</option>
            <option value="f16" ${s.muse.kv_type === "f16" ? "selected" : ""}>FP16</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-mu-spec">DFlash-2 Spec</label>
          <select id="opt-mu-spec">
            <option value="7" ${s.muse.spec === 7 ? "selected" : ""}>n_max=7 (default)</option>
            <option value="6" ${s.muse.spec === 6 ? "selected" : ""}>n_max=6</option>
            <option value="0" ${s.muse.spec === 0 ? "selected" : ""}>Off</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-mu-effort">Reasoning Effort</label>
          <select id="opt-mu-effort">
            <option value="low" ${s.muse.reasoning_effort === "low" ? "selected" : ""}>low</option>
            <option value="medium" ${s.muse.reasoning_effort === "medium" ? "selected" : ""}>medium</option>
            <option value="high" ${s.muse.reasoning_effort === "high" ? "selected" : ""}>high</option>
            <option value="xhigh" ${s.muse.reasoning_effort === "xhigh" ? "selected" : ""}>xhigh (default)</option>
          </select>
        </div>
        <div class="field">
          <label for="opt-mu-model">Custom Model GGUF</label>
          <input id="opt-mu-model" type="text" placeholder="Auto-detect" value="${esc(s.muse.custom_model)}">
        </div>
        <div class="field">
          <label for="opt-mu-draft">Custom Draft GGUF</label>
          <input id="opt-mu-draft" type="text" placeholder="Auto-detect" value="${esc(s.muse.custom_draft)}">
        </div>
      `);
    }
    $("options-fields").innerHTML = fields.join("");
  }

  function renderEngineCards(state) {
    const html = ENGINE_ORDER.map((id) => {
      const a = state.assets[id];
      const isSelected = id === selectedEngine;
      const dotClass = a.ready ? "ready" : "missing";
      const statusTitle = a.ready ? "Ready" : "Missing binary or model";
      return `
        <button class="engine-card ${isSelected ? "selected" : ""}" data-engine="${esc(id)}" title="${esc(statusTitle)}">
          <div class="engine-card-top">
            <span class="engine-title">${esc(a.label)}</span>
            <span class="dot ${dotClass}"></span>
          </div>
          <span class="engine-sub">${esc(a.subtitle)}</span>
        </button>
      `;
    }).join("");
    $("engine-cards").innerHTML = html;
    $("engine-cards").querySelectorAll(".engine-card").forEach((el) => {
      el.addEventListener("click", async () => {
        const eng = el.dataset.engine;
        selectedEngine = eng;
        if (!$("options-drawer").hidden) renderOptions(latestState);
        renderEngineCards(latestState);
        if (latestState.state === "stopped") {
          try {
            await postJson("/api/config", { settings: { selected_engine: eng }, restart: false });
          } catch { /* ignore */ }
        }
      });
    });
  }

  function renderChart(svgId, seriesList, maxOverride, guideFrac) {
    const svg = $(svgId);
    const W = 600, H = 150, padL = 6, padR = 44, padT = 8, padB = 10;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let maxVal = maxOverride || 10;
    if (!maxOverride) {
      for (const s of seriesList) {
        for (const v of s.values) {
          if (v > maxVal) maxVal = v;
        }
      }
      maxVal = Math.max(10, Math.ceil(maxVal * 1.15));
    }

    const parts = [];
    const defs = [];
    seriesList.forEach((s, idx) => {
      const gid = `${svgId}-grad-${idx}`;
      defs.push(
        `<linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">` +
        `<stop offset="0%" stop-color="${s.color}" stop-opacity="0.28"/>` +
        `<stop offset="100%" stop-color="${s.color}" stop-opacity="0.02"/>` +
        `</linearGradient>`
      );
    });
    parts.push(`<defs>${defs.join("")}</defs>`);

    for (const frac of [0, 0.5, 1.0]) {
      const y = padT + plotH * (1 - frac);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="var(--line-soft)" stroke-width="1"/>`);
      const label = frac === 0 ? "0" : (maxOverride ? (maxVal * frac).toFixed(0) : Math.round(maxVal * frac));
      parts.push(`<text x="${W - 4}" y="${(y + 3).toFixed(1)}" fill="var(--ink-muted)" font-size="10" font-family="var(--mono)" text-anchor="end">${label}</text>`);
    }

    if (guideFrac) {
      const gy = padT + plotH * (1 - guideFrac);
      parts.push(`<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${padL + plotW}" y2="${gy.toFixed(1)}" stroke="var(--danger)" stroke-opacity="0.5" stroke-dasharray="4 4" stroke-width="1"/>`);
    }

    seriesList.forEach((s, idx) => {
      const vals = s.values;
      if (!vals || vals.length < 2) return;
      const stepX = plotW / Math.max(vals.length - 1, 1);
      const pts = vals.map((v, i) => {
        const clamped = Math.max(0, Math.min(v, maxVal));
        const x = padL + i * stepX;
        const y = padT + plotH * (1 - clamped / maxVal);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      });
      const firstX = padL.toFixed(1);
      const lastX = (padL + (vals.length - 1) * stepX).toFixed(1);
      const baseY = (padT + plotH).toFixed(1);
      parts.push(`<polygon points="${firstX},${baseY} ${pts.join(" ")} ${lastX},${baseY}" fill="url(#${svgId}-grad-${idx})"/>`);
      parts.push(`<polyline points="${pts.join(" ")}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    });

    svg.innerHTML = parts.join("");
  }

  function renderUpdate(state) {
    const up = state.update || {};
    const pill = $("update-pill");
    if (up.available && up.latest_tag) {
      pill.textContent = `Update ${up.latest_tag}`;
      pill.hidden = false;
    } else if (up.updating) {
      pill.textContent = `Updating…`;
      pill.hidden = false;
    } else {
      pill.hidden = true;
    }

    const card = $("update-card");
    card.className = "update-card" + (up.available ? " has-update" : "");
    const installed = state.assets.installed_tag || up.installed_tag || "unknown";
    let meta = `Installed: ${installed}`;
    if (up.latest_tag) meta += ` · Latest: ${up.latest_tag}`;
    $("update-meta").textContent = meta;

    const checkBtn = $("update-check-btn");
    const applyBtn = $("update-apply-btn");
    checkBtn.disabled = Boolean(up.checking || up.updating);
    checkBtn.textContent = up.checking ? "Checking…" : "Check updates";

    if ((up.available || up.stage === "error") && up.latest_tag && !up.updating) {
      applyBtn.textContent = `Update to ${up.latest_tag}`;
      applyBtn.hidden = false;
      applyBtn.disabled = false;
    } else {
      applyBtn.hidden = true;
    }

    const statusEl = $("update-status");
    const barWrap = $("update-bar-wrap");
    const bar = $("update-bar");
    if (up.updating) {
      const pct = up.expected_bytes > 0 ? Math.min(100, Math.round((up.downloaded_bytes / up.expected_bytes) * 100)) : 0;
      const stageLabels = {
        downloading: `Downloading ${up.latest_tag}… ${fmtGB(up.downloaded_bytes)} / ${fmtGB(up.expected_bytes)} (${pct}%)`,
        verifying: "Verifying SHA-256 checksum…",
        installing: "Installing engine binaries and UI assets (models untouched)…",
      };
      statusEl.textContent = stageLabels[up.stage] || "Updating…";
      statusEl.hidden = false;
      barWrap.hidden = false;
      bar.style.width = up.stage === "downloading" ? `${pct}%` : "100%";
    } else if (up.restart_required) {
      statusEl.textContent = `Updated to ${up.latest_tag}. SHA-256 verified. Restart Strata-Metal to load the new UI assets.`;
      statusEl.hidden = false;
      barWrap.hidden = true;
    } else if (up.error) {
      statusEl.textContent = up.error;
      statusEl.hidden = false;
      barWrap.hidden = true;
    } else if (up.checked_at && !up.available && up.latest_tag) {
      statusEl.textContent = `Up to date (${installed}).`;
      statusEl.hidden = false;
      barWrap.hidden = true;
    } else {
      statusEl.hidden = true;
      barWrap.hidden = true;
    }
  }

  function renderAssets(state) {
    renderUpdate(state);
    $("strata-dir-label").textContent = state.strata_dir;
    const dl = state.download;
    if (dl && dl.active) {
      $("download-box").hidden = false;
      const pct = dl.expected_bytes > 0 ? Math.min(100, Math.round((dl.downloaded_bytes / dl.expected_bytes) * 100)) : 0;
      $("download-label").textContent = `Downloading ${dl.filename || dl.target} (${dl.file_index}/${dl.file_count}) · ${fmtGB(dl.downloaded_bytes)} / ${fmtGB(dl.expected_bytes)} (${pct}%)`;
      $("download-bar").style.width = `${pct}%`;
    } else if (dl && dl.error) {
      $("download-box").hidden = false;
      $("download-label").textContent = `Download error: ${dl.error}`;
      $("download-bar").style.width = "0%";
    } else {
      $("download-box").hidden = true;
    }

    const cards = ENGINE_ORDER.map((id) => {
      const a = state.assets[id];
      const rows = [];
      rows.push(`<div>binary: ${a.binary ? esc(a.binary.path) : "missing"}</div>`);
      if (a.model) rows.push(`<div>model: ${esc(a.model.path)} (${a.model.size_gb} GB)</div>`);
      else if (id === "nemochonk" || id === "muse") rows.push(`<div>model: not found</div>`);
      if (a.draft) rows.push(`<div>draft: ${esc(a.draft.path)} (${a.draft.size_gb} GB)</div>`);
      if (a.experts_pack) rows.push(`<div>experts pack: ${esc(a.experts_pack.name)} (${a.experts_pack.size_gb} GB)</div>`);
      if (a.config) rows.push(`<div>config: ${esc(a.config.path)}</div>`);
      if (a.mmproj) rows.push(`<div>mmproj: ${esc(a.mmproj.name)} (${a.mmproj.size_gb} GB)</div>`);

      const dlBtn = a.downloadable && !a.ready && !(dl && dl.active)
        ? `<button class="sm primary" data-download="${esc(id)}">Download</button>`
        : "";
      return `
        <div class="asset-card">
          <div class="asset-head">
            <span class="asset-title"><span class="dot ${a.ready ? "ready" : "missing"}"></span>${esc(a.label)}</span>
            ${dlBtn}
          </div>
          <div class="asset-path">${rows.join("")}</div>
        </div>
      `;
    }).join("");
    $("asset-list").innerHTML = cards;
    $("asset-list").querySelectorAll("[data-download]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          showError("");
          const snap = await postJson("/api/download", { target: btn.dataset.download });
          render(snap);
        } catch (err) {
          showError(err.message);
        }
      });
    });
  }

  function render(state) {
    latestState = state;
    if (!selectedEngine) {
      selectedEngine = state.active_engine || state.settings.selected_engine;
    }

    if (state.assets.installed_tag) {
      $("installed-tag").textContent = state.assets.installed_tag;
      $("installed-tag").hidden = false;
    }
    $("endpoint-btn").textContent = state.api_base_url;

    const pill = $("status-pill");
    pill.className = `status-pill ${state.state}`;
    const stateLabels = {
      stopped: "Stopped",
      starting: `Loading ${state.active_engine || ""}…`,
      running: `Running · ${state.active_engine || ""}`,
      external: `External · ${state.metrics.engine_name || "port " + state.api_port}`,
    };
    $("status-text").textContent = stateLabels[state.state] || state.state;

    const btn = $("start-stop-btn");
    const isActive = ["starting", "running", "external"].includes(state.state);
    btn.textContent = isActive ? "Stop" : "Start";
    btn.className = isActive ? "danger" : "primary";

    if (state.last_error) showError(state.last_error);

    renderEngineCards(state);

    // KPIs
    const m = state.metrics;
    $("kpi-decode").textContent = (m.decode_tok_s || 0).toFixed(1);
    $("kpi-decode-meta").textContent = m.total_output_tokens > 0
      ? `${fmtNum(m.total_output_tokens)} tokens generated`
      : (m.busy ? "Generating…" : "Idle");

    const dfChip = $("kpi-dflash-chip");
    if (m.dflash && m.dflash.drafted > 0) {
      dfChip.textContent = `DFlash ${m.dflash.accept_pct.toFixed(1)}% · ${m.dflash.tok_per_step} tok/step`;
      dfChip.hidden = false;
    } else {
      dfChip.hidden = true;
    }

    $("kpi-prefill").textContent = (m.prefill_tok_s || 0).toFixed(1);
    if (m.prefill_total > 0 && m.prefill_done < m.prefill_total) {
      const pPct = Math.min(100, Math.round((m.prefill_done / m.prefill_total) * 100));
      $("kpi-prefill-meta").textContent = `Prefilling ${fmtNum(m.prefill_done)} / ${fmtNum(m.prefill_total)} (${pPct}%)`;
      $("prefill-bar-wrap").hidden = false;
      $("prefill-bar").style.width = `${pPct}%`;
    } else {
      $("kpi-prefill-meta").textContent = m.total_prompt_tokens > 0
        ? `${fmtNum(m.total_prompt_tokens)} prompt tokens`
        : "Waiting for prompt";
      $("prefill-bar-wrap").hidden = true;
    }

    const kvMax = m.kv_max || 0;
    const kvUsed = m.kv_used || 0;
    const kvPct = kvMax > 0 ? Math.min(100, Math.round((kvUsed / kvMax) * 100)) : 0;
    $("kpi-kv-pct").textContent = kvPct;
    $("kpi-kv-meta").textContent = `${fmtNum(kvUsed)} / ${fmtNum(kvMax)} tokens`;
    const kvBar = $("kv-bar");
    kvBar.style.width = `${kvPct}%`;
    kvBar.className = "progress-fill" + (kvPct >= 90 ? " danger" : kvPct >= 75 ? " warn" : "");

    const mem = state.system_memory;
    const totalGB = mem.total_bytes > 0 ? (mem.total_bytes / (1024 ** 3)) : 24;
    $("kpi-mem-sys").textContent = (mem.used_bytes / (1024 ** 3)).toFixed(1);
    $("kpi-mem-total").textContent = `/ ${totalGB.toFixed(0)} GB`;
    $("kpi-mem-meta").textContent = state.model_bytes > 0
      ? `Model ${fmtGB(state.model_bytes)} · Free ${fmtGB(mem.available_bytes)}`
      : `Free ${fmtGB(mem.available_bytes)}`;

    const memChip = $("kpi-mem-chip");
    const extraParts = [];
    if (mem.compressed_bytes > 0) extraParts.push(`Comp ${fmtGB(mem.compressed_bytes)}`);
    if (mem.swap_used_bytes > 0) extraParts.push(`Swap ${fmtGB(mem.swap_used_bytes)}`);
    if (extraParts.length || mem.pressure_pct >= 85) {
      memChip.textContent = (extraParts.join(" · ") || `${mem.pressure_pct}% used`) + (mem.pressure_pct >= 85 ? " · high" : "");
      memChip.className = "chip" + (mem.pressure_pct >= 92 ? " danger" : mem.pressure_pct >= 85 ? " warn" : "");
      memChip.hidden = false;
    } else {
      memChip.hidden = true;
    }

    // Charts
    const hist = state.history || [];
    renderChart("chart-tps", [
      { color: "var(--accent)", values: hist.map((h) => h.decode_tok_s || 0) },
      { color: "var(--info)", values: hist.map((h) => h.prefill_tok_s || 0) },
    ]);
    renderChart("chart-mem", [
      { color: "var(--copper)", values: hist.map((h) => (h.system_used_bytes || 0) / (1024 ** 3)) },
      { color: "var(--accent)", values: hist.map((h) => (h.model_bytes || 0) / (1024 ** 3)) },
    ], Math.max(4, totalGB), 0.85);

    renderUpdate(state);
    renderRequests(state.requests || []);
    if (activeTab === "models") renderAssets(state);
    $("updated-label").textContent = `Updated ${new Date().toLocaleTimeString()}`;
  }

  // Logs
  async function fetchLogs() {
    try {
      const res = await fetch("/api/logs");
      const data = await res.json();
      const box = $("log-box");
      box.textContent = (data.lines && data.lines.length) ? data.lines.join("\n") : "No logs yet.";
      if ($("log-autoscroll").checked) box.scrollTop = box.scrollHeight;
    } catch { /* ignore */ }
  }
  setInterval(() => { if (activeTab === "logs") fetchLogs(); }, 1500);

  $("log-copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("log-box").textContent); } catch { /* ignore */ }
  });

  // Update actions
  $("update-check-btn").addEventListener("click", async () => {
    $("update-check-btn").disabled = true;
    try {
      showError("");
      const snap = await postJson("/api/update/check");
      render(snap);
      renderAssets(snap);
    } catch (err) {
      showError(err.message);
    } finally {
      $("update-check-btn").disabled = false;
    }
  });
  $("update-apply-btn").addEventListener("click", async () => {
    $("update-apply-btn").disabled = true;
    try {
      showError("");
      const snap = await postJson("/api/update/apply", { tag: latestState?.update?.latest_tag });
      render(snap);
      renderAssets(snap);
    } catch (err) {
      showError(err.message);
    }
  });

  // Assets actions
  $("refresh-assets").addEventListener("click", async () => {
    try {
      const snap = await postJson("/api/refresh");
      render(snap);
      renderAssets(snap);
    } catch (err) { showError(err.message); }
  });
  $("download-cancel").addEventListener("click", async () => {
    try {
      const snap = await postJson("/api/download/cancel");
      render(snap);
      renderAssets(snap);
    } catch (err) { showError(err.message); }
  });

  // --- Requests table ---
  function renderRequests(reqs) {
    const badge = $("req-count-badge");
    if (reqs.length > 0) {
      badge.textContent = String(reqs.length);
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
    const tbody = $("req-tbody");
    if (!reqs.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="req-empty">No requests recorded yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = reqs.map((r) => {
      const ts = r.ts ? new Date(r.ts * 1000).toLocaleTimeString() : "—";
      const cached = r.cached_tokens ? ` <span style="color:var(--accent-text)">(${r.cached_tokens}c)</span>` : "";
      const ttft = r.ttft_s != null ? `${r.ttft_s.toFixed(2)}s` : "—";
      const pref = r.prefill_tok_s > 0 ? `${r.prefill_tok_s.toFixed(1)} t/s` : "—";
      const dec = r.decode_tok_s > 0 ? `${r.decode_tok_s.toFixed(1)} t/s` : "—";
      const finishMap = { stop: "ok", length: "max_tokens", tool_calls: "tools", aborted: "aborted" };
      const srcMap = { ui: "chat", engine: "api" };
      const finishLabel = finishMap[r.finish] || (r.finish || "ok");
      const srcLabel = srcMap[r.source] || (r.source || "api");
      const fin = `${esc(finishLabel)} (${esc(srcLabel)})`;
      return `<tr>
        <td>${esc(ts)}</td>
        <td>${esc(r.engine || "—")}</td>
        <td>${fmtNum(r.prompt_tokens)}${cached}</td>
        <td>${fmtNum(r.output_tokens)}</td>
        <td>${ttft}</td>
        <td>${pref}</td>
        <td>${dec}</td>
        <td>${fin}</td>
      </tr>`;
    }).join("");
  }

  $("req-clear-btn").addEventListener("click", async () => {
    try {
      const snap = await postJson("/api/requests/clear");
      render(snap);
    } catch (err) { showError(err.message); }
  });

  // --- Safe zero-dependency Markdown renderer ---
  function renderInlineMd(s) {
    let out = esc(s);
    out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return out;
  }

  function renderMarkdown(raw) {
    const src = String(raw || "");
    const parts = [];
    const fenceRe = /```([^\n`]*)\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fenceRe.exec(src)) !== null) {
      if (m.index > last) parts.push({ kind: "text", val: src.slice(last, m.index) });
      parts.push({ kind: "code", lang: (m[1] || "").trim() || "code", val: m[2] });
      last = fenceRe.lastIndex;
    }
    if (last < src.length) parts.push({ kind: "text", val: src.slice(last) });

    return parts.map((p) => {
      if (p.kind === "code") {
        const codeId = "code-" + Math.random().toString(36).slice(2, 9);
        return `<div class="code-block"><div class="code-head"><span>${esc(p.lang)}</span><button type="button" class="sm" data-copy-id="${codeId}">Copy</button></div><pre><code id="${codeId}">${esc(p.val)}</code></pre></div>`;
      }
      const lines = p.val.split("\n");
      const html = [];
      let inList = false;
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) {
          if (inList) { html.push("</ul>"); inList = false; }
          continue;
        }
        const hm = trimmed.match(/^(#{1,3})\s+(.+)$/);
        if (hm) {
          if (inList) { html.push("</ul>"); inList = false; }
          const lvl = hm[1].length;
          html.push(`<h${lvl}>${renderInlineMd(hm[2])}</h${lvl}>`);
          continue;
        }
        const lm = trimmed.match(/^[-*]\s+(.+)$/);
        if (lm) {
          if (!inList) { html.push("<ul>"); inList = true; }
          html.push(`<li>${renderInlineMd(lm[1])}</li>`);
          continue;
        }
        if (inList) { html.push("</ul>"); inList = false; }
        html.push(`<p>${renderInlineMd(trimmed)}</p>`);
      }
      if (inList) html.push("</ul>");
      return html.join("");
    }).join("");
  }

  // --- Multi-turn Chat (localStorage persisted) ---
  const CHAT_KEY = "strata-ui-chat-v1";
  const SYS_KEY = "strata-ui-sys-v1";
  let chatHistory = [];
  let pendingImages = []; // [{name, dataUrl}]

  try {
    const saved = JSON.parse(localStorage.getItem(CHAT_KEY) || "[]");
    if (Array.isArray(saved)) chatHistory = saved;
    $("chat-system-prompt").value = localStorage.getItem(SYS_KEY) || "";
  } catch { chatHistory = []; }

  function saveChat() {
    try {
      // Strip inline base64 data URLs before persisting to avoid localStorage quota issues
      const compact = chatHistory.slice(-40).map((m) => ({
        role: m.role,
        text: m.text || "",
        reasoning: m.reasoning || "",
        timingsText: m.timingsText || "",
        imageNames: m.imageNames || [],
      }));
      localStorage.setItem(CHAT_KEY, JSON.stringify(compact));
      localStorage.setItem(SYS_KEY, $("chat-system-prompt").value || "");
    } catch { /* ignore */ }
  }

  function formatTimings(timings) {
    if (!timings) return "";
    const parts = [];
    if (timings.prompt_per_second) parts.push(`prefill ${timings.prompt_per_second.toFixed(1)} tok/s`);
    if (timings.predicted_per_second) parts.push(`decode ${timings.predicted_per_second.toFixed(1)} tok/s`);
    if (timings.cache_n) parts.push(`cached ${timings.cache_n}`);
    if (timings.draft_n > 0) parts.push(`DFlash ${timings.draft_n_accepted}/${timings.draft_n}`);
    return parts.join(" · ");
  }

  function renderAttachments() {
    const wrap = $("chat-attachments");
    if (!pendingImages.length) {
      wrap.hidden = true;
      wrap.innerHTML = "";
      return;
    }
    wrap.hidden = false;
    wrap.innerHTML = pendingImages.map((img, i) => `
      <span class="attach-chip">
        <img src="${esc(img.dataUrl)}" alt="">
        <span>${esc(img.name)}</span>
        <button type="button" data-rm-img="${i}" aria-label="Remove image">×</button>
      </span>
    `).join("");
    wrap.querySelectorAll("[data-rm-img]").forEach((btn) => {
      btn.addEventListener("click", () => {
        pendingImages.splice(parseInt(btn.dataset.rmImg, 10), 1);
        renderAttachments();
      });
    });
  }

  function renderChatThread() {
    const el = $("chat-thread");
    if (!chatHistory.length) {
      el.innerHTML = `<div class="chat-empty">Start a conversation below — supports Markdown, code copy, thinking controls, and images (Qwen4 Vision).</div>`;
      return;
    }
    el.innerHTML = chatHistory.map((m, idx) => {
      const roleLabel = m.role === "user" ? "You" : "Assistant";
      const imgNote = (m.imageNames && m.imageNames.length)
        ? `<div class="msg-img-note">[image: ${esc(m.imageNames.join(", "))}]</div>`
        : "";
      const reasoningHtml = m.reasoning
        ? `<details class="chat-reasoning"${m.streaming && !m.text ? " open" : ""}><summary>Reasoning</summary><pre>${esc(m.reasoning)}</pre></details>`
        : "";
      const bodyHtml = m.role === "assistant"
        ? (m.text ? renderMarkdown(m.text) : (m.streaming ? "…" : (m.reasoning ? "<em>(Reasoning only — increase Max tokens.)</em>" : "")))
        : esc(m.text).replace(/\n/g, "<br>");
      const timingHtml = m.timingsText ? `<div class="chat-timings">${esc(m.timingsText)}</div>` : "";
      return `<div class="msg ${esc(m.role)}" data-idx="${idx}">
        <span class="msg-role">${roleLabel}</span>
        ${imgNote}
        ${reasoningHtml}
        <div class="msg-body">${bodyHtml}</div>
        ${timingHtml}
      </div>`;
    }).join("");
    el.querySelectorAll("[data-copy-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const codeEl = document.getElementById(btn.dataset.copyId);
        if (!codeEl) return;
        try {
          await navigator.clipboard.writeText(codeEl.textContent);
          btn.textContent = "Copied";
          setTimeout(() => { btn.textContent = "Copy"; }, 900);
        } catch { /* ignore */ }
      });
    });
    el.scrollTop = el.scrollHeight;
  }

  $("sys-prompt-toggle").addEventListener("click", () => {
    $("sys-prompt-wrap").hidden = !$("sys-prompt-wrap").hidden;
  });
  $("chat-system-prompt").addEventListener("change", saveChat);
  $("chat-new-btn").addEventListener("click", () => {
    if (chatAbort) chatAbort.abort();
    chatHistory = [];
    pendingImages = [];
    renderAttachments();
    saveChat();
    renderChatThread();
  });
  $("chat-image-btn").addEventListener("click", () => $("chat-image-input").click());
  $("chat-image-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      pendingImages.push({ name: file.name, dataUrl: String(reader.result) });
      renderAttachments();
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  });
  $("chat-prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  renderChatThread();

  $("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const prompt = $("chat-prompt").value.trim();
    if (!prompt && !pendingImages.length) return;

    const imgs = pendingImages.slice();
    pendingImages = [];
    renderAttachments();
    $("chat-prompt").value = "";

    const apiMessages = chatHistory
      .filter((m) => m.role === "user" || (m.role === "assistant" && m.text))
      .map((m) => ({ role: m.role, content: m.text }));

    const userApiContent = imgs.length
      ? [
          ...(prompt ? [{ type: "text", text: prompt }] : []),
          ...imgs.map((img) => ({ type: "image_url", image_url: { url: img.dataUrl } })),
        ]
      : prompt;
    apiMessages.push({ role: "user", content: userApiContent });

    chatHistory.push({
      role: "user",
      text: prompt,
      imageNames: imgs.map((i) => i.name),
    });
    const assistantMsg = { role: "assistant", text: "", reasoning: "", timingsText: "", streaming: true };
    chatHistory.push(assistantMsg);
    renderChatThread();

    const maxTokens = parseInt($("chat-max-tokens").value || "512", 10);
    const tempSel = $("chat-temp").value;
    const thinkingSel = $("chat-thinking").value;
    const systemPrompt = $("chat-system-prompt").value.trim();

    if (chatAbort) chatAbort.abort();
    chatAbort = new AbortController();

    $("chat-send").disabled = true;
    $("chat-stop").hidden = false;

    let timings = null;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: apiMessages,
          system_prompt: systemPrompt,
          max_tokens: maxTokens,
          temperature: tempSel === "auto" ? null : parseFloat(tempSel),
          thinking: thinkingSel,
        }),
        signal: chatAbort.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        let dirty = false;
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          try {
            const obj = JSON.parse(payload);
            const delta = obj.choices?.[0]?.delta;
            if (delta?.reasoning_content) {
              assistantMsg.reasoning += delta.reasoning_content;
              dirty = true;
            }
            if (delta?.content) {
              assistantMsg.text += delta.content;
              dirty = true;
            }
            if (obj.timings) timings = obj.timings;
          } catch { /* ignore malformed chunk */ }
        }
        if (dirty) renderChatThread();
      }
      assistantMsg.timingsText = formatTimings(timings);
    } catch (err) {
      if (err.name !== "AbortError") {
        assistantMsg.text = `Error: ${err.message}`;
      }
    } finally {
      assistantMsg.streaming = false;
      $("chat-send").disabled = false;
      $("chat-stop").hidden = true;
      chatAbort = null;
      saveChat();
      renderChatThread();
    }
  });

  $("chat-stop").addEventListener("click", () => {
    if (chatAbort) chatAbort.abort();
  });

  // Boot & SSE live stream
  function connectSSE() {
    if (evtSource) evtSource.close();
    evtSource = new EventSource("/api/events");
    evtSource.onmessage = (e) => {
      try { render(JSON.parse(e.data)); } catch { /* ignore */ }
    };
    evtSource.onerror = () => {
      $("updated-label").textContent = "Reconnecting…";
    };
  }

  fetch("/api/state")
    .then((r) => r.json())
    .then((snap) => {
      render(snap);
      renderAssets(snap);
      connectSSE();
    })
    .catch(() => {
      $("updated-label").textContent = "Failed to connect";
    });
})();
