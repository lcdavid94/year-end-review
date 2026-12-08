let currentState = null;
let prevStateSnapshot = null;
let lastSeenUpdatedAt = null;
let forceLobby = false;
let pendingSubmission = false;

// Theme / localization state (loaded from /api/state -> state.themes)
let themesMap = {};
let selectedThemeId = "zh";
let appliedThemeId = null;
let lastGuideThemeId = null;

// Selection state for human's turn
let selectedCardId = null;
let selectedMode = "sane";
let selectedTarget = null;
let selectedGuess = null;
let lastHandRenderKey = "";

// Synchronized Step-by-Step Playback Queue (2.2s normal, 3.2s pause on eliminations!)
const STEP_INTERVAL_MS = 2200;
const ELIM_PAUSE_MS = 3200;
let stepQueue = []; // array of { state, hideResultOverlay, focusLogSeq, targetHighlightId, spotlightOverride, turnRibbonOverride, pauseMs }
let stepDrainTimer = null;
let lastStepRenderAt = 0;
let lastStepPauseMs = STEP_INTERVAL_MS;
let prevRenderedLogSeq = 0;
let lastQueuedState = null;

function getActiveThemeId() {
  const showLobby = forceLobby || !currentState || currentState.phase === "lobby";
  if (showLobby) return selectedThemeId;
  return (currentState && currentState.theme) || selectedThemeId || "zh";
}

function getActiveTheme() {
  const tid = getActiveThemeId();
  return themesMap[tid] || themesMap.zh || themesMap.en || null;
}

function ui(key, vars = null) {
  const theme = getActiveTheme();
  let text = (theme && theme.ui && theme.ui[key]) || key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      text = text.replaceAll(`{${k}}`, String(v));
    }
  }
  return text;
}

function isZhTheme() {
  return getActiveThemeId() === "zh";
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function postJson(url, payload = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return res.json();
}

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function applyThemeStaticUI(force = false) {
  const theme = getActiveTheme();
  if (!theme) return;
  if (!force && appliedThemeId === theme.id) return;
  appliedThemeId = theme.id;

  const meta = theme.meta || {};
  document.documentElement.lang = meta.lang || "zh-CN";
  document.title = meta.page_title || "年终述职 — 职场生存卡牌";

  setText("brand-title", meta.brand_title || "年终述职");
  setText("edition-label", meta.brand_subtitle || "");
  setText("btn-card-guide", ui("btn_card_guide"));
  setText("btn-new-game-header", ui("btn_new_game"));

  setText("lobby-heading", meta.lobby_heading || "");
  const lobbyDesc = document.getElementById("lobby-desc");
  if (lobbyDesc && meta.lobby_desc_html) lobbyDesc.innerHTML = meta.lobby_desc_html;

  setText("label-human-name", ui("label_human_name"));
  setText("label-sanity-mode", ui("label_sanity_mode"));
  setText("opt-sanity-one", ui("sanity_one_by_one"));
  setText("opt-sanity-all", ui("sanity_all_at_once"));
  setText("label-banter-mode", ui("label_banter_mode"));
  setText("opt-banter-on", ui("banter_on"));
  setText("opt-banter-off", ui("banter_off"));
  const modelHint = document.getElementById("model-hint");
  if (modelHint) modelHint.innerHTML = ui("model_hint_html");
  setText("section-cpus", ui("section_cpus"));
  const startBtn = document.getElementById("btn-start-match");
  if (startBtn && !startBtn.disabled) startBtn.textContent = ui("btn_start_match");

  setText("round-prefix", ui("round_prefix"));
  setText("round-suffix", ui("round_suffix"));
  setText("deck-label", ui("deck_label"));
  setText("aside-label", ui("aside_label"));
  const asideCard = document.getElementById("aside-card");
  if (asideCard) asideCard.title = ui("aside_title");
  setText("eggs-short-name", ui("eggs_short"));
  const eggsCard = document.getElementById("eggs-card");
  if (eggsCard) eggsCard.title = ui("eggs_title");
  setText("rlyeh-top-prefix", ui("rlyeh_top_prefix"));
  setText("log-title", ui("log_title"));
  setText("notes-title", ui("notes_title"));
  setText("counter-title", ui("counter_title"));
  setText("counter-subtitle", ui("counter_subtitle"));
  setText("guide-title", ui("guide_title"));

  if (theme.catalog) renderCardGuide(theme.catalog, theme.id);
}

function renderLobby(state, forceResetDefaults = false) {
  const container = document.getElementById("cpu-config-list");
  if (!container) return;

  if (!forceResetDefaults && container.dataset.initialized === selectedThemeId) return;
  container.dataset.initialized = selectedThemeId;

  const theme = getActiveTheme();
  const meta = (theme && theme.meta) || {};
  const humanInput = document.getElementById("human-name");
  if (humanInput && (forceResetDefaults || !humanInput.dataset.userEdited)) {
    humanInput.value = meta.default_human_name || "You";
  }

  const defaults = meta.default_cpus || (state && state.default_cpus) || [];
  const modelOptions = [
    { value: "inherit", label: ui("model_inherit") },
    { value: "flash_lite", label: ui("model_flash_lite") },
    { value: "flash", label: ui("model_flash") },
    { value: "pro", label: ui("model_pro") },
  ];
  const isZh = isZhTheme();

  container.innerHTML = defaults
    .map((cpu, idx) => {
      const modelOpts = modelOptions
        .map(
          (m) =>
            `<option value="${m.value}" ${m.value === (cpu.model || "flash") ? "selected" : ""}>${escapeHtml(m.label)}</option>`
        )
        .join("");
      return `
        <div class="cpu-config-box" data-cpu-index="${idx}">
          <h4>${isZh ? `座位 ${idx + 2}` : `Seat ${idx + 2}`} (${escapeHtml(cpu.id)})</h4>
          <div class="form-group">
            <label>${isZh ? "花名" : "Name"}</label>
            <input type="text" class="cpu-name" value="${escapeHtml(cpu.name)}" placeholder="${escapeHtml(ui("cpu_name_placeholder"))}" maxlength="28" />
          </div>
          <div class="form-group">
            <label>${isZh ? "AI 模型" : "Agent Model"}</label>
            <select class="cpu-model">${modelOpts}</select>
          </div>
          <div class="form-group">
            <label>${isZh ? "人设 / 打法风格" : "Personality / Playstyle"}</label>
            <textarea class="cpu-personality" rows="2" placeholder="${escapeHtml(ui("cpu_persona_placeholder"))}">${escapeHtml(cpu.personality)}</textarea>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderStatusChip(p) {
  const theme = getActiveTheme();
  const usePixel = Boolean(theme && theme.meta && theme.meta.use_pixel_icons);
  if (usePixel) {
    if (!p.active) {
      return `<span class="status-avatar-chip out" title="${escapeHtml(ui("badge_out"))}"><img class="status-avatar-img" src="img/ghost.jpg" alt="${escapeHtml(ui("badge_out"))}" /><span>${escapeHtml(ui("badge_out"))}</span></span>`;
    }
    if (p.is_insane) {
      return `<span class="status-avatar-chip insane" title="${escapeHtml(ui("badge_insane", { n: p.insane_discard_count }))}"><img class="status-avatar-img" src="img/insane.jpg" alt="${escapeHtml(ui("token_insane_label"))}" /><span>${escapeHtml(ui("badge_insane_short", { n: p.insane_discard_count }))}</span></span>`;
    }
    return `<span class="status-avatar-chip sane" title="${escapeHtml(ui("badge_sane"))}"><img class="status-avatar-img" src="img/sane.jpg" alt="${escapeHtml(ui("badge_sane"))}" /></span>`;
  }

  if (!p.active) {
    return `<span class="badge badge-out">${escapeHtml(ui("badge_out"))}</span>`;
  }
  if (p.is_insane) {
    return `<span class="badge badge-insane">${escapeHtml(ui("badge_insane", { n: p.insane_discard_count }))}</span>`;
  }
  return `<span class="badge badge-sane">${escapeHtml(ui("badge_sane"))}</span>`;
}

function renderTokens(sane, insane) {
  const theme = getActiveTheme();
  const usePixel = Boolean(theme && theme.meta && theme.meta.use_pixel_icons);
  if (usePixel) {
    const saneIcons = Array.from({ length: 2 })
      .map(
        (_, i) =>
          `<img class="token-icon ${i < sane ? "earned" : "empty"}" src="img/sane.jpg" alt="${escapeHtml(ui("token_sane_label"))}" />`
      )
      .join("");
    const insaneIcons = Array.from({ length: 3 })
      .map(
        (_, i) =>
          `<img class="token-icon insane-tok ${i < insane ? "earned" : "empty"}" src="img/insane.jpg" alt="${escapeHtml(ui("token_insane_label"))}" />`
      )
      .join("");
    return `<span class="token-group" title="${escapeHtml(ui("token_sane_title", { n: sane }))}">${saneIcons}</span>
            <span class="token-group" title="${escapeHtml(ui("token_insane_title", { n: insane }))}">${insaneIcons}</span>`;
  }
  const sDots = "●".repeat(sane) + "○".repeat(Math.max(0, 2 - sane));
  const iDots = "◈".repeat(insane) + "◇".repeat(Math.max(0, 3 - insane));
  return `<span title="${escapeHtml(ui("token_sane_title", { n: sane }))}">${escapeHtml(ui("token_sane_label"))} <strong style="color:#84efe0">${sDots}</strong></span>
          <span title="${escapeHtml(ui("token_insane_title", { n: insane }))}">${escapeHtml(ui("token_insane_label"))} <strong style="color:#ff99ba">${iDots}</strong></span>`;
}

/* Flying Card Animation between two DOM elements inside #table-stage */
function animateCardFlight(fromEl, toEl, cardInfo = null) {
  const stage = document.getElementById("table-stage");
  const fx = document.getElementById("fx-layer");
  if (!stage || !fx || !fromEl || !toEl) return;

  const sRect = stage.getBoundingClientRect();
  const fRect = fromEl.getBoundingClientRect();
  const tRect = toEl.getBoundingClientRect();
  if (!fRect.width || !tRect.width) return;

  const startX = fRect.left + fRect.width / 2 - sRect.left - 29;
  const startY = fRect.top + fRect.height / 2 - sRect.top - 41;
  const endX = tRect.left + tRect.width / 2 - sRect.left - 29;
  const endY = tRect.top + tRect.height / 2 - sRect.top - 41;

  const el = document.createElement("div");
  if (cardInfo) {
    el.className = `flying-card ${cardInfo.type || "arkham"}`;
    el.innerHTML = `<div style="font-size:1rem;color:var(--gold)">${cardInfo.value}</div><div>${escapeHtml(cardInfo.name)}</div>`;
  } else {
    el.className = "flying-card back";
    el.textContent = "✦";
  }
  el.style.transform = `translate(${startX}px, ${startY}px) scale(0.9)`;
  el.style.opacity = "0.95";
  fx.appendChild(el);

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      el.style.transform = `translate(${endX}px, ${endY}px) scale(1.05)`;
      el.style.opacity = "0";
    });
  });

  setTimeout(() => el.remove(), 750);
}

function getSeatElement(playerId) {
  if (playerId === "human") return document.getElementById("human-area");
  return document.getElementById(`seat-${playerId}`);
}

function triggerStateAnimations(prev, next) {
  if (!prev || prev.match_id !== next.match_id) return;
  const deckEl = document.getElementById("deck-pile");
  const centerMat = document.getElementById("center-discards-grid");

  if (next.round > prev.round) {
    (next.players || []).forEach((p, idx) => {
      setTimeout(() => animateCardFlight(deckEl, getSeatElement(p.id), null), idx * 120);
    });
    return;
  }

  const prevMap = Object.fromEntries((prev.players || []).map((p) => [p.id, p]));
  for (const p of next.players || []) {
    const old = prevMap[p.id];
    if (!old) continue;

    if ((p.discards || []).length > (old.discards || []).length) {
      const newest = p.discards[p.discards.length - 1];
      const laneEl = document.getElementById(`discard-lane-${p.id}`) || centerMat;
      animateCardFlight(getSeatElement(p.id), laneEl, newest);
    }

    if (p.hand_count > old.hand_count) {
      animateCardFlight(deckEl, getSeatElement(p.id), null);
    }
  }
}

function renderOpponents(state, prev, hideResultOverlay, targetHighlightId = null, turnRibbonOverride = null, sanityCheckId = null, seatDialogs = null) {
  const prevMap = Object.fromEntries(((prev && prev.players) || []).map((p) => [p.id, p]));
  const revealAll = !hideResultOverlay && (state.phase === "round_over" || state.phase === "match_over");

  for (const cpuId of ["cpu-1", "cpu-2", "cpu-3"]) {
    const slot = document.getElementById(`seat-${cpuId}`);
    if (!slot) continue;
    const p = (state.players || []).find((x) => x.id === cpuId);
    if (!p) {
      slot.innerHTML = "";
      continue;
    }

    const old = prevMap[p.id];
    const justEliminated = old && old.active && !p.active;
    const isTargeted = targetHighlightId === p.id;
    const isSanityCheck = sanityCheckId === p.id;
    const isSelfTargeted = isTargeted && Boolean(p.is_current_turn);

    const classes = ["seat-card"];
    const isActiveTurn = Boolean(p.is_current_turn && !revealAll && !isSanityCheck && (!isTargeted || isSelfTargeted));
    if (isActiveTurn) classes.push("current-turn");
    if (isTargeted && !isSelfTargeted) classes.push("targeted");
    if (isSanityCheck) classes.push("sanity-check");
    if (!p.active) classes.push("eliminated");
    if (justEliminated) classes.push("just-eliminated");

    const ribbonText =
      turnRibbonOverride ||
      (stepQueue.length === 0 ? (isZhTheme() ? "💭 思考中..." : "💭 Thinking...") : ui("turn_ribbon"));
    const turnRibbon = isSanityCheck
      ? `<div class="turn-ribbon sanity-ribbon">${isZhTheme() ? "🧠 半夜看群" : "🧠 Sanity Check"}</div>`
      : isActiveTurn
      ? `<div class="turn-ribbon">${escapeHtml(ribbonText)}</div>`
      : "";

    const dlg = seatDialogs && seatDialogs[p.id];
    const dialogHtml = dlg
      ? `<div class="dialog-bubble ${escapeHtml(dlg.kind)}">${escapeHtml(dlg.text)}</div>`
      : "";

    const badges = [];
    if (isTargeted) badges.push(`<span class="badge badge-targeted">${escapeHtml(ui("badge_targeted"))}</span>`);
    badges.push(renderStatusChip(p));
    if (p.protected) badges.push(`<span class="badge badge-protected">${escapeHtml(ui("badge_protected"))}</span>`);
    if (p.elimination_immune) badges.push(`<span class="badge badge-immune">${escapeHtml(ui("badge_immune"))}</span>`);
    if (state.rlyeh_owner === p.id) badges.push(`<span class="badge badge-insane">${escapeHtml(ui("badge_rlyeh"))}</span>`);

    let handHtml = "";
    if (revealAll && p.hand && p.hand.length) {
      handHtml = p.hand
        .map(
          (c) => `
          <div class="mini-card-face ${c.type}" title="${escapeHtml(c.sane_summary)}">
            <span class="mini-val">${c.value}</span>
            <span class="mini-name">${escapeHtml(c.name)}</span>
          </div>`
        )
        .join("");
    } else if (p.active && p.hand_count > 0) {
      handHtml = Array.from({ length: p.hand_count })
        .map(() => `<div class="mini-card-back"></div>`)
        .join("");
    } else {
      handHtml = `<span class="muted">${escapeHtml(ui("badge_out"))}</span>`;
    }

    const banterHtml = p.last_banter
      ? `<div class="banter-bubble">"${escapeHtml(p.last_banter)}"</div>`
      : "";

    slot.innerHTML = `
      <div class="${classes.join(" ")}">
        ${turnRibbon}
        ${dialogHtml}
        <div class="seat-header">
          <div>
            <div class="seat-name">${escapeHtml(p.name)}</div>
            <div class="muted" style="font-size:0.7rem" title="${escapeHtml(p.personality)}">${escapeHtml(p.personality.split("—")[0].trim())}</div>
          </div>
          <span class="seat-model">${escapeHtml(p.model)}</span>
        </div>
        <div class="badges-row">${badges.join("")}</div>
        <div class="tokens-row">${renderTokens(p.sane_tokens, p.insane_tokens)}</div>
        <div class="opp-hand-row">
          <div class="opp-cards-fan">${handHtml}</div>
        </div>
        ${banterHtml}
      </div>
    `;
  }
}

function renderDeckStack(state) {
  const stack = document.getElementById("deck-stack");
  if (!stack) return;
  const count = state.deck_count ?? 0;
  if (count <= 0) {
    stack.innerHTML = `<div style="width:100%;height:100%;border:1.5px dashed rgba(255,255,255,0.2);border-radius:5px;display:flex;align-items:center;justify-content:center;font-size:0.65rem;color:var(--muted)">Empty</div>`;
    return;
  }

  const layers = Math.min(4, Math.max(1, Math.ceil(count / 5)));
  let html = "";
  for (let i = 0; i < layers; i++) {
    const offset = (layers - 1 - i) * 2;
    html += `<div class="deck-card-layer" style="transform:translate(${-offset}px, ${-offset}px)"></div>`;
  }

  if (state.deck_face_up && state.deck_top_card) {
    const c = state.deck_top_card;
    const topOff = -(layers - 1) * 2;
    html += `
      <div class="deck-top-face ${c.type}" style="transform:translate(${topOff}px, ${topOff}px)">
        <span class="mini-val">${c.value}</span>
        <span class="mini-name">${escapeHtml(c.name)}</span>
      </div>`;
  }
  stack.innerHTML = html;
}

function renderCenterDiscards(state, prev) {
  const prevMap = Object.fromEntries(((prev && prev.players) || []).map((p) => [p.id, p]));

  for (const p of state.players || []) {
    const zone = document.getElementById(`discard-lane-${p.id}`);
    if (!zone) continue;

    const old = prevMap[p.id];
    const prevLen = old && prev && prev.round === state.round ? (old.discards || []).length : (p.discards || []).length;
    zone.classList.toggle("active-lane", Boolean(p.is_current_turn));

    const cardsHtml =
      p.discards && p.discards.length
        ? p.discards
            .map((c, idx) => {
              const isNew = idx >= prevLen;
              return `
                <div class="table-discard-card ${c.type}${isNew ? " new-discard" : ""}" title="${escapeHtml(c.sane_summary)}">
                  <span class="td-val">${c.value}</span>
                  <span class="td-name">${escapeHtml(c.name)}</span>
                </div>`;
            })
            .join("")
        : `<span class="muted" style="font-size:0.7rem;opacity:0.65">${escapeHtml(ui("discard_empty"))}</span>`;

    zone.innerHTML = `
      <div class="zone-label">
        <span>${escapeHtml(p.name)}</span>
      </div>
      <div class="discard-cards-row">${cardsHtml}</div>
    `;
  }
}

function renderActionSpotlight(state, prev, focusLogSeq, spotlightOverride = null) {
  const spot = document.getElementById("action-spotlight");
  if (!spot) return;

  if (spotlightOverride) {
    const cardHtml = spotlightOverride.card
      ? `<div class="spotlight-card ${spotlightOverride.card.type}"><span class="sv">${spotlightOverride.card.value}</span><span class="sn">${escapeHtml(spotlightOverride.card.name)}</span></div>`
      : "";
    spot.className = "action-spotlight";
    spot.innerHTML = `
      ${cardHtml}
      <div>
        <div class="spotlight-tag">${escapeHtml(spotlightOverride.tag || "Card Played")}</div>
        <div class="spotlight-text">${escapeHtml(spotlightOverride.text)}</div>
      </div>
    `;
    return;
  }

  const logs = state.public_log || [];
  let entry = null;
  if (focusLogSeq) {
    entry = logs.find((e) => e.seq === focusLogSeq) || null;
  }
  if (!entry) {
    // Pick the most recent non-banter entry
    for (let i = logs.length - 1; i >= 0; i--) {
      if (logs[i].kind !== "banter") {
        entry = logs[i];
        break;
      }
    }
  }
  if (!entry) {
    spot.classList.add("hidden");
    return;
  }

  // Find newest discarded card by entry.actor if available
  let playedCard = null;
  if (entry.actor) {
    const actor = (state.players || []).find((p) => p.id === entry.actor);
    if (actor && actor.discards && actor.discards.length) {
      playedCard = actor.discards[actor.discards.length - 1];
    }
  }

  const isElim = entry.kind === "elimination" || entry.kind === "sanity_fail";
  const tagMap = isZhTheme()
    ? {
        action: "最新出牌",
        elimination: "出局！",
        sanity_fail: "半夜看群崩溃！",
        sanity_pass: "半夜看群通过",
        round_end: "本局结束",
        match_end: "整场结束",
        system: "牌桌动态",
      }
    : {
        action: "Latest Play",
        elimination: "Elimination!",
        sanity_fail: "Sanity Check Failed!",
        sanity_pass: "Sanity Check Passed",
        round_end: "Round Complete",
        match_end: "Match Over",
        system: "Table Update",
      };
  const tag = tagMap[entry.kind] || (isZhTheme() ? "行动" : "Action");
  const cardHtml = playedCard
    ? `<div class="spotlight-card ${playedCard.type}"><span class="sv">${playedCard.value}</span><span class="sn">${escapeHtml(playedCard.name)}</span></div>`
    : "";

  spot.className = `action-spotlight${isElim ? " elim" : ""}`;
  spot.innerHTML = `
    ${cardHtml}
    <div>
      <div class="spotlight-tag">${escapeHtml(tag)}</div>
      <div class="spotlight-text">${escapeHtml(entry.text)}</div>
    </div>
  `;
}

function renderTableCenter(state, prev, stepMeta) {
  const hideResultOverlay = Boolean(stepMeta && stepMeta.hideResultOverlay);

  document.getElementById("round-num").textContent = state.round || 0;
  document.getElementById("deck-count").textContent = state.deck_count ?? 0;

  renderDeckStack(state);

  const eggsCard = document.getElementById("eggs-card");
  const eggsStatus = document.getElementById("eggs-status");
  if (eggsCard && eggsStatus) {
    eggsCard.classList.toggle("in-play", !state.stowaway_eggs_available);
    eggsStatus.textContent = state.stowaway_eggs_available ? ui("eggs_aside") : ui("eggs_in_play");
  }

  const rlyehBox = document.getElementById("rlyeh-top-box");
  if (state.deck_face_up && state.deck_top_card) {
    rlyehBox.classList.remove("hidden");
    const c = state.deck_top_card;
    const tagTxt = c.is_insane ? ui("type_other_world") : ui("type_arkham");
    document.getElementById("rlyeh-top-card").textContent = `${c.value}: ${c.name} (${tagTxt})`;
  } else {
    rlyehBox.classList.add("hidden");
  }

  // Center Action Spotlight & Center Discards Mat
  renderActionSpotlight(state, prev, stepMeta && stepMeta.focusLogSeq, stepMeta && stepMeta.spotlightOverride);
  renderCenterDiscards(state, prev);

  // Private notes
  const notesEl = document.getElementById("private-notes-list");
  const notes = state.your_private_notes || [];
  notesEl.innerHTML = notes.length
    ? notes
        .map((n) => {
          const cards = n.cards || [];
          const hasInsane = cards.some((c) => c.is_insane);
          const noteClass = hasInsane ? "private-note note-insane" : "private-note note-sane";
          const chipsHtml = cards.length
            ? `<div class="note-cards-row">${cards
                .map((c) => {
                  const lbl = c.label ? `<span class="note-card-owner">${escapeHtml(c.label)}:</span> ` : "";
                  const badge = c.is_insane
                    ? `<span class="badge badge-insane">${escapeHtml(ui("type_other_world"))}</span>`
                    : `<span class="badge badge-sane">${escapeHtml(ui("type_arkham"))}</span>`;
                  return `<span class="note-card-chip ${c.type}">${lbl}<strong>${c.value}: ${escapeHtml(c.name)}</strong> ${badge}</span>`;
                })
                .join("")}</div>`
            : "";
          return `<div class="${noteClass}"><div>${escapeHtml(n.text)}</div>${chipsHtml}</div>`;
        })
        .join("")
    : `<div class="muted">${escapeHtml(ui("notes_empty"))}</div>`;

  // Public log (synced up to focusLogSeq if stepping through multi-event snapshot)
  renderPublicLogDom(state, stepMeta && stepMeta.focusLogSeq);

  // Bottom-right Card Counter (strictly from human's view: excludes public discards & your own hand)
  renderCardCounter(state);

  // Result panel (round_over / match_over)
  const resPanel = document.getElementById("result-panel");
  if (!hideResultOverlay && (state.phase === "round_over" || state.phase === "match_over") && state.round_result) {
    const rr = state.round_result;
    const isMatch = state.phase === "match_over";
    const isZh = isZhTheme();
    const showdownHtml = (rr.showdown || [])
      .map((s) => {
        const isWin = (rr.winner_ids || []).includes(s.id);
        const handStr = s.hand && s.hand.length
          ? `${s.hand[0].value}: ${escapeHtml(s.hand[0].name)}`
          : escapeHtml(ui("badge_out"));
        const statusTxt = s.is_insane ? ui("token_insane_label") : ui("token_sane_label");
        return `
          <div class="showdown-item ${isWin ? "winner" : ""}">
            <div><strong>${escapeHtml(s.name)}</strong> ${isWin ? "🏆" : ""}</div>
            <div>${isZh ? "手牌：" : "Hand: "}<strong>${handStr}</strong></div>
            <div class="muted">${escapeHtml(statusTxt)}</div>
          </div>
        `;
      })
      .join("");

    const actionBtn = isMatch
      ? `<button class="btn btn-primary" id="btn-result-new-game">${escapeHtml(ui("btn_play_again"))}</button>`
      : `<button class="btn btn-primary" id="btn-next-round" ${pendingSubmission ? "disabled" : ""}>${escapeHtml(ui("btn_next_round"))}</button>`;

    resPanel.classList.remove("hidden");
    const heading = isMatch ? ui("match_over_title") : ui("round_over_title", { round: rr.round });
    resPanel.innerHTML = `
      <h3>${escapeHtml(heading)} — ${escapeHtml(rr.reason)}</h3>
      <div>${escapeHtml(ui("winner_line", { winners: (rr.winner_names || []).join(", ") }))}</div>
      <div class="showdown-grid">${showdownHtml}</div>
      <div>${actionBtn}</div>
    `;

    const nextBtn = document.getElementById("btn-next-round");
    if (nextBtn) {
      nextBtn.onclick = async () => {
        pendingSubmission = true;
        nextBtn.disabled = true;
        nextBtn.textContent = ui("dealing_next");
        await postJson("/api/next-round", {});
      };
    }
    const newBtn = document.getElementById("btn-result-new-game");
    if (newBtn) {
      newBtn.onclick = () => {
        forceLobby = true;
        applyThemeStaticUI(true);
        renderLobby(currentState || {}, false);
        updateVisibility();
      };
    }
  } else {
    resPanel.classList.add("hidden");
  }

  // Special action panels (R'lyeh, Randall Tillinghast)
  const spPanel = document.getElementById("special-action-panel");
  if (!hideResultOverlay && state.is_your_turn && state.phase === "awaiting_rlyeh_decision") {
    spPanel.classList.remove("hidden");
    spPanel.innerHTML = `
      <h3>${escapeHtml(ui("rlyeh_title"))}</h3>
      <p>${escapeHtml(ui("rlyeh_desc"))}</p>
      <div class="control-row">
        <button class="btn btn-insane" id="btn-rlyeh-end">${escapeHtml(ui("btn_rlyeh_end"))}</button>
        <button class="btn btn-primary" id="btn-rlyeh-cont">${escapeHtml(ui("btn_rlyeh_continue"))}</button>
      </div>
    `;
    document.getElementById("btn-rlyeh-end").onclick = () => submitMove({ end_round: true });
    document.getElementById("btn-rlyeh-cont").onclick = () => submitMove({ end_round: false });
  } else if (!hideResultOverlay && state.is_your_turn && state.phase === "awaiting_tillinghast_redistribute" && state.pending_tillinghast) {
    const pt = state.pending_tillinghast;
    const targets = pt.targets || [];
    const poolCards = pt.pool_cards || [];
    spPanel.classList.remove("hidden");

    const poolListHtml = poolCards
      .map(
        (c, idx) =>
          `<span class="note-card-chip ${c.type}"><strong>#${idx + 1} — ${c.value}: ${escapeHtml(c.name)}</strong> <span class="badge ${c.is_insane ? "badge-insane" : "badge-sane"}">${escapeHtml(c.is_insane ? ui("type_other_world") : ui("type_arkham"))}</span></span>`
      )
      .join(" ");

    const rowsHtml = targets
      .map((t, tIdx) => {
        const opts = poolCards
          .map(
            (c, pIdx) =>
              `<option value="${pIdx}" ${pIdx === tIdx + 1 ? "selected" : ""}>#${pIdx + 1} — ${c.value}: ${escapeHtml(c.name)} (${escapeHtml(c.is_insane ? ui("type_other_world") : ui("type_arkham"))})</option>`
          )
          .join("");
        const origStr = `${t.original_card.value}: ${t.original_card.name}`;
        return `
          <div class="form-group" style="min-width:210px">
            <label>${escapeHtml(t.name)} (${escapeHtml(ui("tillinghast_had", { card: origStr }))})</label>
            <select class="till-select" data-target="${escapeHtml(t.player_id)}">${opts}</select>
          </div>
        `;
      })
      .join("");

    spPanel.innerHTML = `
      <h3>${escapeHtml(ui("tillinghast_title"))}</h3>
      <p>${escapeHtml(ui("tillinghast_desc"))}</p>
      <div class="note-cards-row" style="margin-bottom:8px">${poolListHtml}</div>
      <div class="control-row" style="align-items:flex-end">${rowsHtml}</div>
      <div id="till-keep-preview" class="muted" style="margin:8px 0"></div>
      <button class="btn btn-insane" id="btn-till-confirm">${escapeHtml(ui("btn_tillinghast_confirm"))}</button>
    `;

    const updateTillPreview = () => {
      const selects = Array.from(spPanel.querySelectorAll(".till-select"));
      const chosen = selects.map((s) => Number(s.value));
      const unique = new Set(chosen);
      const btn = document.getElementById("btn-till-confirm");
      const preview = document.getElementById("till-keep-preview");
      if (unique.size !== chosen.length) {
        preview.textContent = ui("tillinghast_invalid_dup");
        btn.disabled = true;
      } else {
        const keptIdx = poolCards.findIndex((_, i) => !unique.has(i));
        const kc = poolCards[keptIdx];
        const kcStr = `#${keptIdx + 1} — ${kc.value}: ${kc.name}`;
        preview.innerHTML = escapeHtml(ui("tillinghast_keep_preview", { card: kcStr }));
        btn.disabled = false;
      }
    };
    spPanel.querySelectorAll(".till-select").forEach((s) => (s.onchange = updateTillPreview));
    updateTillPreview();

    document.getElementById("btn-till-confirm").onclick = () => {
      const assignments = {};
      spPanel.querySelectorAll(".till-select").forEach((s) => {
        assignments[s.dataset.target] = poolCards[Number(s.value)].id;
      });
      submitMove({ assignments });
    };
  } else {
    spPanel.classList.add("hidden");
  }
}

function renderCardCounter(state) {
  const grid = document.getElementById("card-counter-grid");
  if (!grid || !state || !state.catalog) return;

  const totals = {};
  const remaining = {};
  const namesByVal = {};
  for (let v = 0; v <= 8; v++) {
    totals[v] = 0;
    remaining[v] = 0;
    namesByVal[v] = [];
  }

  for (const c of Object.values(state.catalog)) {
    const v = c.value;
    if (c.set_aside_special && state.stowaway_eggs_available) {
      namesByVal[v].push(`${c.name} (${ui("counter_eggs_aside")})`);
      continue;
    }
    totals[v] += c.count;
    remaining[v] += c.count;
    namesByVal[v].push(`${c.name} ×${c.count}`);
  }

  for (const p of state.players || []) {
    for (const c of p.discards || []) {
      if (typeof c.value === "number") remaining[c.value] = Math.max(0, remaining[c.value] - 1);
    }
  }
  for (const c of state.your_hand || []) {
    if (typeof c.value === "number") remaining[c.value] = Math.max(0, remaining[c.value] - 1);
  }

  grid.innerHTML = Array.from({ length: 9 }, (_, v) => {
    const rem = remaining[v];
    const tot = totals[v];
    const tip = `${v}: ${namesByVal[v].join(" / ")} (${rem}/${tot})`;
    return `
      <div class="counter-cell ${rem === 0 ? "depleted" : ""}" title="${escapeHtml(tip)}">
        <span class="counter-val">${v}</span>
        <span class="counter-rem">${rem}</span>
        <span class="counter-tot">/${tot}</span>
      </div>
    `;
  }).join("");
}

function renderPublicLogDom(state, maxSeqFilter = null) {
  const logEl = document.getElementById("public-log");
  if (!logEl) return;
  let logs = state.public_log || [];
  if (maxSeqFilter) {
    logs = logs.filter((e) => e.seq <= maxSeqFilter);
  }
  const lastSeq = logs.length ? logs[logs.length - 1].seq : 0;
  logEl.innerHTML = logs
    .map((e, idx) => {
      const isNew = prevRenderedLogSeq > 0 ? e.seq > prevRenderedLogSeq : idx === logs.length - 1;
      return `<div class="log-entry ${escapeHtml(e.kind)}${isNew ? " log-latest" : ""}">${escapeHtml(e.text)}</div>`;
    })
    .join("");
  logEl.scrollTop = logEl.scrollHeight;
  prevRenderedLogSeq = Math.max(prevRenderedLogSeq, lastSeq);
  updateQueueIndicator();
}

function updateQueueIndicator() {
  const indicator = document.getElementById("log-queue-indicator");
  if (!indicator) return;
  if (stepQueue.length > 0) {
    indicator.classList.remove("hidden");
    const skipLabel = isZhTheme() ? "跳到最新" : "Show latest";
    indicator.innerHTML = `<span>${escapeHtml(ui("queue_remaining", { n: stepQueue.length }))}</span><button class="log-skip-btn" id="btn-log-skip">${escapeHtml(skipLabel)}</button>`;
    const skipBtn = document.getElementById("btn-log-skip");
    if (skipBtn) skipBtn.onclick = () => flushStepQueue();
  } else {
    indicator.classList.add("hidden");
    indicator.innerHTML = "";
  }
}

function flushStepQueue() {
  if (stepDrainTimer) {
    clearTimeout(stepDrainTimer);
    stepDrainTimer = null;
  }
  if (stepQueue.length === 0) return;
  const latest = stepQueue[stepQueue.length - 1];
  stepQueue = [];
  applyStep({ state: latest.state, hideResultOverlay: false, focusLogSeq: null });
}

function scheduleStepDrain() {
  if (stepDrainTimer || stepQueue.length === 0) return;
  const elapsed = Date.now() - lastStepRenderAt;
  const delay = Math.max(0, lastStepPauseMs - elapsed);
  stepDrainTimer = setTimeout(() => {
    stepDrainTimer = null;
    if (stepQueue.length > 0) {
      const next = stepQueue.shift();
      applyStep(next);
    }
    if (stepQueue.length > 0) {
      scheduleStepDrain();
    }
  }, delay);
}

/* Strip Sanity Check revealed cards (and Sanity Check failure elimination) from a cloned state
   so they NEVER appear before the "🧠 Sanity Check" warning beat! */
function stripSanityCheckFromState(stateCopy, baseState, sanityEntries) {
  for (const se of sanityEntries) {
    const pCopy = (stateCopy.players || []).find((p) => p.id === se.actor);
    const pBase = (baseState.players || []).find((p) => p.id === se.actor);
    if (!pCopy) continue;

    // Count how many cards were actually flipped in the sanity check log entry
    let flippedCount = 0;
    const bracketMatch = se.text.match(/\[([^\]]+)\]/);
    if (bracketMatch && bracketMatch[1] !== "no cards left" && bracketMatch[1] !== "牌堆已空") {
      flippedCount = bracketMatch[1].split(",").length;
    } else {
      const m = se.text.match(/[\(（](\d+)[\)）]/);
      flippedCount = m ? Number(m[1]) : 1;
    }

    const isFail = se.kind === "sanity_fail";
    const stripCount = flippedCount + (isFail ? 1 : 0);
    if (stripCount > 0 && pCopy.discards && pCopy.discards.length >= stripCount) {
      const removed = pCopy.discards.splice(pCopy.discards.length - stripCount, stripCount);
      const removedSum = removed.reduce((acc, c) => acc + (c.value || 0), 0);
      pCopy.discard_sum = Math.max(0, (pCopy.discard_sum || 0) - removedSum);
      pCopy.insane_discard_count = pCopy.discards.filter((c) => c.is_insane).length;
      pCopy.is_insane = pCopy.insane_discard_count >= 1;
    }
    if (isFail) {
      pCopy.active = true;
      if (pBase) pCopy.hand_count = Math.max(1, pBase.hand_count || 1);
      if (se.actor === "human" && baseState.your_hand && baseState.your_hand.length) {
        stateCopy.your_hand = JSON.parse(JSON.stringify(baseState.your_hand));
        pCopy.hand = JSON.parse(JSON.stringify(baseState.your_hand));
      }
    }
    stateCopy.deck_count = (stateCopy.deck_count || 0) + flippedCount;
  }
}

/* Keep sane/insane token counts at their pre-round-end values during intermediate beats
   so tokens only update when the Round Over / Match Over banner appears! */
function stripRoundTokens(stateCopy, baseState) {
  if (!stateCopy || !baseState) return;
  const baseMap = Object.fromEntries((baseState.players || []).map((p) => [p.id, p]));
  for (const p of stateCopy.players || []) {
    const bp = baseMap[p.id];
    if (bp) {
      p.sane_tokens = bp.sane_tokens;
      p.insane_tokens = bp.insane_tokens;
    }
  }
}

/* Hold back the next player's turn-start draw during intermediate resolution / sanity-check beats
   so the draw animation only fires when the turn actually hands off to them! */
function stripNextPlayerDraw(stateCopy, baseState, currentActorId) {
  if (!stateCopy || !baseState) return;
  const nextId = stateCopy.current_player_id;
  if (!nextId || nextId === currentActorId) return;
  const nextP = (stateCopy.players || []).find((p) => p.id === nextId);
  const oldNextP = (baseState.players || []).find((p) => p.id === nextId);
  if (!nextP || !nextP.active) return;
  const preCount = oldNextP ? Math.min(1, oldNextP.hand_count || 1) : 1;
  if (nextP.hand_count > preCount) {
    const diff = nextP.hand_count - preCount;
    nextP.hand_count = preCount;
    stateCopy.deck_count = (stateCopy.deck_count || 0) + diff;
    if (nextId === "human" && baseState.your_hand && baseState.your_hand.length === preCount) {
      stateCopy.your_hand = JSON.parse(JSON.stringify(baseState.your_hand));
    }
  }
}

/* Helper: append Sanity Check warning beat + card-reveal beat(s) for any sanity_pass / sanity_fail entries.
   When sanity_check_stop_on_insane is true (default), reveals each checked card ONE BY ONE! */
function pushSanityCheckBeats(preState, finalState, sanityEntries, baseSeq) {
  let working = JSON.parse(JSON.stringify(preState));
  const oneByOne = finalState.sanity_check_stop_on_insane !== false;

  for (const se of sanityEntries) {
    const sid = se.actor;
    const spFinal = (finalState.players || []).find((p) => p.id === sid);
    const spWork = (working.players || []).find((p) => p.id === sid);
    if (!spFinal || !spWork) continue;

    const matchCount = se.text.match(/[\(（](\d+)[\)）]/);
    const reqCount = matchCount ? Number(matchCount[1]) : (spWork.insane_discard_count || 1);
    const isFail = se.kind === "sanity_fail";

    // Identify the exact flipped cards appended during this sanity check
    let flippedCount = 0;
    const bracketMatch = se.text.match(/\[([^\]]+)\]/);
    if (bracketMatch && bracketMatch[1] !== "no cards left" && bracketMatch[1] !== "牌堆已空") {
      flippedCount = bracketMatch[1].split(",").length;
    } else {
      flippedCount = reqCount;
    }
    const totalAdded = flippedCount + (isFail ? 1 : 0);
    const baseDiscardsLen = Math.max(0, (spFinal.discards || []).length - totalAdded);
    const flippedCards = (spFinal.discards || []).slice(baseDiscardsLen, baseDiscardsLen + flippedCount);

    // Beat A: Sanity Check Indicator BEFORE revealing any cards!
    const isZh = isZhTheme();
    const warnState = JSON.parse(JSON.stringify(working));
    warnState.players.forEach((p) => (p.is_current_turn = false));
    warnState.is_your_turn = false;
    warnState.status_banner = isZh
      ? `🧠 ${spFinal.name} 半夜醒来先看工作群（需翻 ${reqCount} 张）...`
      : `🧠 ${spFinal.name} must perform a Sanity Check (${reqCount} card${reqCount === 1 ? "" : "s"})...`;

    stepQueue.push({
      state: warnState,
      hideResultOverlay: true,
      focusLogSeq: baseSeq,
      targetHighlightId: null,
      sanityCheckId: sid,
      spotlightOverride: {
        tag: ui("spotlight_sanity_title", { name: spFinal.name }),
        text: isZh
          ? `${spFinal.name} 已卷疯（${reqCount} 张内卷卡）—— 正在${oneByOne ? "逐张" : `一次性翻开 ${reqCount} 张`}查看工作群消息...`
          : `${spFinal.name} is Insane (${reqCount} Other World card${reqCount === 1 ? "" : "s"}) — revealing ${oneByOne ? "one by one" : `${reqCount} cards`} from the deck...`,
        card: null,
      },
      pauseMs: STEP_INTERVAL_MS,
    });

    // Beat B: Reveal cards one-by-one (default) or all at once.
    // On a FAILED sanity check, split into:
    //   1) Reveal the Other World card + "Sanity Check Failed!" (pause 2.2s)
    //   2) Reveal their hand & eliminate them (pause 3.2s)
    const elimLogEntry = isFail
      ? (finalState.public_log || []).find((e) => e.seq > se.seq && e.kind === "elimination" && e.actor === sid)
      : null;

    if (oneByOne && flippedCards.length > 0) {
      let stepState = JSON.parse(JSON.stringify(working));
      for (let i = 0; i < flippedCards.length; i++) {
        const card = flippedCards[i];
        const isLastFlip = i === flippedCards.length - 1;
        const nextStep = JSON.parse(JSON.stringify(stepState));
        const pIdx = nextStep.players.findIndex((p) => p.id === sid);
        if (pIdx >= 0) {
          if (isLastFlip && !isFail) {
            // Passed: keep player active and show final post-check discards (but hold off their draw until handoff)
            nextStep.players[pIdx].discards.push(card);
            nextStep.players[pIdx].discard_sum = (nextStep.players[pIdx].discard_sum || 0) + (card.value || 0);
            nextStep.players[pIdx].insane_discard_count = nextStep.players[pIdx].discards.filter((c) => c.is_insane).length;
            nextStep.players[pIdx].is_insane = nextStep.players[pIdx].insane_discard_count >= 1;
          } else {
            // Either an intermediate card OR the fatal Other World card (hand NOT revealed yet!)
            nextStep.players[pIdx].discards.push(card);
            nextStep.players[pIdx].discard_sum = (nextStep.players[pIdx].discard_sum || 0) + (card.value || 0);
            nextStep.players[pIdx].insane_discard_count = nextStep.players[pIdx].discards.filter((c) => c.is_insane).length;
            nextStep.players[pIdx].is_insane = nextStep.players[pIdx].insane_discard_count >= 1;
          }
        }
        nextStep.deck_count = Math.max(0, (nextStep.deck_count || 0) - 1);
        nextStep.deck_top_card = isLastFlip ? finalState.deck_top_card : nextStep.deck_top_card;
        nextStep.public_log = finalState.public_log;
        nextStep.players.forEach((p) => (p.is_current_turn = false));
        nextStep.is_your_turn = false;

        if (isLastFlip && isFail) {
          // Step B-fail-1: Show ONLY the Other World card + "Sanity Check Failed!"
          stepQueue.push({
            state: nextStep,
            hideResultOverlay: true,
            focusLogSeq: se.seq,
            targetHighlightId: null,
            sanityCheckId: sid,
            spotlightOverride: {
              tag: `${ui("spotlight_sanity_fail")} — ${spFinal.name}`,
              text: isZh
                ? `${spFinal.name} 翻到了 ${card.name} (${card.value}) —— 内卷卡！半夜看群崩溃！`
                : `${spFinal.name} revealed ${card.name} (${card.value}) — OTHER WORLD! Sanity Check Failed!`,
              card,
            },
            pauseMs: STEP_INTERVAL_MS,
          });

          // Step B-fail-2: NOW reveal their hand & eliminate them!
          const elimStep = JSON.parse(JSON.stringify(nextStep));
          if (pIdx >= 0) {
            elimStep.players[pIdx] = JSON.parse(JSON.stringify(spFinal));
          }
          if (sid === "human") {
            elimStep.your_hand = [];
          }
          stripRoundTokens(elimStep, preState);
          elimStep.players.forEach((p) => (p.is_current_turn = false));
          elimStep.is_your_turn = false;
          stepQueue.push({
            state: elimStep,
            hideResultOverlay: true,
            focusLogSeq: elimLogEntry ? elimLogEntry.seq : se.seq,
            targetHighlightId: null,
            sanityCheckId: null,
            pauseMs: ELIM_PAUSE_MS,
          });
          stepState = elimStep;
        } else if (isLastFlip) {
          stepQueue.push({
            state: nextStep,
            hideResultOverlay: true,
            focusLogSeq: se.seq,
            targetHighlightId: null,
            sanityCheckId: sid,
            pauseMs: STEP_INTERVAL_MS,
          });
          stepState = nextStep;
        } else {
          stepQueue.push({
            state: nextStep,
            hideResultOverlay: true,
            focusLogSeq: baseSeq,
            targetHighlightId: null,
            sanityCheckId: sid,
            spotlightOverride: {
              tag: `${ui("spotlight_sanity_title", { name: spFinal.name })} (${i + 1}/${reqCount})`,
              text: isZh
                ? `${spFinal.name} 翻出 ${card.name} (${card.value}) —— ${card.is_insane ? "内卷卡！" : "普通卡！继续看群..."}`
                : `${spFinal.name} reveals ${card.name} (${card.value}) — ${card.is_insane ? "OTHER WORLD!" : "Sane! Continuing check..."}`,
              card,
            },
            pauseMs: STEP_INTERVAL_MS,
          });
          stepState = nextStep;
        }
      }
      working = stepState;
    } else {
      const revealState = JSON.parse(JSON.stringify(working));
      const idx = revealState.players.findIndex((p) => p.id === sid);
      if (idx >= 0) {
        if (isFail) {
          // Reveal only the flipped cards first (hand not revealed yet)
          for (const card of flippedCards) {
            revealState.players[idx].discards.push(card);
            revealState.players[idx].discard_sum = (revealState.players[idx].discard_sum || 0) + (card.value || 0);
          }
          revealState.players[idx].insane_discard_count = revealState.players[idx].discards.filter((c) => c.is_insane).length;
          revealState.players[idx].is_insane = revealState.players[idx].insane_discard_count >= 1;
        } else {
          revealState.players[idx] = JSON.parse(JSON.stringify(spFinal));
        }
      }
      revealState.deck_count = Math.max(0, (revealState.deck_count || 0) - flippedCards.length);
      revealState.deck_top_card = finalState.deck_top_card;
      revealState.public_log = finalState.public_log;
      revealState.players.forEach((p) => (p.is_current_turn = false));
      revealState.is_your_turn = false;

      stepQueue.push({
        state: revealState,
        hideResultOverlay: true,
        focusLogSeq: se.seq,
        targetHighlightId: null,
        sanityCheckId: sid,
        pauseMs: STEP_INTERVAL_MS,
      });

      if (isFail) {
        const elimStep = JSON.parse(JSON.stringify(revealState));
        if (idx >= 0) {
          elimStep.players[idx] = JSON.parse(JSON.stringify(spFinal));
        }
        if (sid === "human") {
          elimStep.your_hand = [];
        }
        stripRoundTokens(elimStep, preState);
        elimStep.players.forEach((p) => (p.is_current_turn = false));
        elimStep.is_your_turn = false;
        stepQueue.push({
          state: elimStep,
          hideResultOverlay: true,
          focusLogSeq: elimLogEntry ? elimLogEntry.seq : se.seq,
          targetHighlightId: null,
          sanityCheckId: null,
          pauseMs: ELIM_PAUSE_MS,
        });
        working = elimStep;
      } else {
        working = revealState;
      }
    }

    baseSeq = se.seq;
  }
  return working;
}

/* Break a backend transition into clear sequential beats:
   Beat 1: Actor A plays card + Target B highlighted (before B discards/is eliminated)
   Beat 2: Resolution on Target B (B's discard, reveal, or elimination)
   Beat S: Sanity Check indicator -> pause -> reveal cards (if any Sanity Check occurred!)
   Beat 3: Turn Handoff to next player ("💭 Thinking..." / "★ Your Turn") or Round Over */
function enqueueStateAsBeats(state) {
  const baseState = lastQueuedState || currentState;
  lastQueuedState = state;

  const logs = state.public_log || [];
  const lastQueuedSeq =
    stepQueue.length > 0
      ? (stepQueue[stepQueue.length - 1].focusLogSeq || prevRenderedLogSeq)
      : prevRenderedLogSeq;

  const newEntries = logs.filter((e) => e.seq > lastQueuedSeq && e.kind !== "banter");
  const sanityEntries = newEntries.filter((e) => e.kind === "sanity_pass" || e.kind === "sanity_fail");
  const isEndPhase = state.phase === "round_over" || state.phase === "match_over";

  // Detect if an actor A played a card targeting another player B in the same round
  if (baseState && baseState.match_id === state.match_id && baseState.round === state.round) {
    const actionEntry = newEntries.find((e) => e.kind === "action" && e.actor);
    if (actionEntry) {
      const actorId = actionEntry.actor;
      const oldActor = (baseState.players || []).find((p) => p.id === actorId);
      const newActor = (state.players || []).find((p) => p.id === actorId);
      const actorPlayedCard =
        oldActor && newActor && (newActor.discards || []).length > (oldActor.discards || []).length
          ? newActor.discards[oldActor.discards.length]
          : null;

      let targetPlayer = null;
      const sanityActors = new Set(sanityEntries.map((e) => e.actor));
      for (const np of state.players || []) {
        if (np.id === actorId || sanityActors.has(np.id)) continue;
        const op = (baseState.players || []).find((x) => x.id === np.id);
        if (!op) continue;
        const affected =
          (op.active && !np.active) ||
          (np.discards || []).length > (op.discards || []).length;
        if (affected) {
          targetPlayer = np;
          break;
        }
      }
      if (!targetPlayer) {
        for (const np of state.players || []) {
          if (np.id !== actorId && actionEntry.text.includes(np.name)) {
            targetPlayer = np;
            break;
          }
        }
      }
      // Self-targeting detection (e.g., Tommy Gun / R'lyeh Sane / The Musician / Stowaway Sane on self)
      if (
        !targetPlayer &&
        newActor &&
        (actionEntry.text.includes(`on ${newActor.name}`) ||
          actionEntry.text.includes(`at ${newActor.name}`) ||
          actionEntry.text.includes(`targeting ${newActor.name}`) ||
          actionEntry.text.includes(`对 ${newActor.name}`))
      ) {
        targetPlayer = newActor;
      }

      if (actorPlayedCard && targetPlayer) {
        const isZh = isZhTheme();
        const isInsaneAction =
          actionEntry.text.includes("[INSANE EFFECT]") || actionEntry.text.includes("【疯狂效果】");
        // Check if this is Card 1 (guess), Card 2 (peek), or Card 3 (compare) for seat dialog bubbles!
        const isGuessCard = actorPlayedCard.id === "investigators" || actorPlayedCard.id === "cultists";
        const isPeekCard = actorPlayedCard.id === "the_fed" || actorPlayedCard.id === "nightgaunt";
        const isCompareCard =
          actorPlayedCard.id === "the_boxer" ||
          (actorPlayedCard.id === "deep_one" && !isInsaneAction);

        let beat1Dialogs = null;
        let beat2Dialogs = null;

        if (isGuessCard) {
          const isCultistsInsane = actorPlayedCard.id === "cultists" && isInsaneAction;
          const gMatch = actionEntry.text.match(/(?:guess(?:ing|es|ed)\s+|猜(?:点数|)\s*)(\d+)/i);
          const guessedNum = gMatch ? gMatch[1] : null;
          const isHit =
            actionEntry.text.includes("HIT!") ||
            actionEntry.text.includes("CORRECT!") ||
            actionEntry.text.includes("holding a 1") ||
            actionEntry.text.includes("hold a 1") ||
            actionEntry.text.includes("猜中了") ||
            actionEntry.text.includes("正好是 1 点");
          const askText = isCultistsInsane
            ? guessedNum !== null
              ? ui("bubble_cultists_both", { guess: guessedNum })
              : ui("bubble_cultists_one")
            : guessedNum !== null
            ? ui("bubble_guess", { guess: guessedNum })
            : isZh
            ? "💬 猜猜你的手牌..."
            : "💬 Guessing your card...";
          beat1Dialogs = { [actorId]: { kind: "ask", text: askText } };
          beat2Dialogs = {
            [targetPlayer.id]: isHit
              ? { kind: "yes", text: ui("bubble_hit") }
              : { kind: "no", text: ui("bubble_miss") },
          };
        } else if (isPeekCard || isCompareCard) {
          beat1Dialogs = {
            [actorId]: {
              kind: "ask",
              text: isPeekCard ? ui("bubble_peek") : ui("bubble_compare"),
            },
          };

          // Find any newly added private note for the human so we can show the real card if human saw it!
          const oldNotesLen = (baseState.your_private_notes || []).length;
          const newNotes = (state.your_private_notes || []).slice(oldNotesLen);
          const latestNote = newNotes.length ? newNotes[newNotes.length - 1] : null;
          const noteCards = (latestNote && latestNote.cards) || [];

          if (isPeekCard) {
            if (actorId === "human" && noteCards.length > 0) {
              const rc = noteCards[0];
              beat2Dialogs = {
                [targetPlayer.id]: {
                  kind: rc.is_insane ? "card-other_world" : "card-arkham",
                  text: `🃏 ${rc.value}: ${rc.name} (${rc.is_insane ? ui("type_other_world") : ui("type_arkham")})`,
                },
              };
            } else {
              beat2Dialogs = {
                [targetPlayer.id]: {
                  kind: "secret",
                  text: ui("bubble_peeked"),
                },
              };
            }
          } else {
            // Card 3 (Compare hands)
            beat2Dialogs = {};
            const oppCardRef = noteCards.find(
              (c) => !["You", "Yours", "你的牌", "你"].includes(c.label)
            );
            if ((actorId === "human" || targetPlayer.id === "human") && oppCardRef) {
              const oppId = actorId === "human" ? targetPlayer.id : actorId;
              beat2Dialogs[oppId] = {
                kind: oppCardRef.is_insane ? "card-other_world" : "card-arkham",
                text: `🃏 ${oppCardRef.value}: ${oppCardRef.name} (${oppCardRef.is_insane ? ui("type_other_world") : ui("type_arkham")})`,
              };
            } else {
              const oldTarget = (baseState.players || []).find((p) => p.id === targetPlayer.id);
              const targetLost = oldTarget && oldTarget.active && !targetPlayer.active;
              const actorLost = oldActor && oldActor.active && !newActor.active;
              if (targetLost && targetPlayer.discards.length) {
                const rc = targetPlayer.discards[targetPlayer.discards.length - 1];
                beat2Dialogs[targetPlayer.id] = {
                  kind: rc.is_insane ? "card-other_world" : "card-arkham",
                  text: `🃏 ${rc.value}: ${rc.name} (${ui("badge_out")})`,
                };
              } else if (actorLost && newActor.discards.length) {
                const rc = newActor.discards[newActor.discards.length - 1];
                beat2Dialogs[actorId] = {
                  kind: rc.is_insane ? "card-other_world" : "card-arkham",
                  text: `🃏 ${rc.value}: ${rc.name} (${ui("badge_out")})`,
                };
              } else {
                beat2Dialogs[targetPlayer.id] = { kind: "secret", text: ui("bubble_tie") };
              }
            }
          }
        }

        // Beat 0: A plays the card into their discard zone FIRST (no target highlighted yet!)
        const beat0State = JSON.parse(JSON.stringify(baseState));
        beat0State.players.forEach((p) => (p.is_current_turn = p.id === actorId));
        const b0Actor = beat0State.players.find((p) => p.id === actorId);
        if (b0Actor) {
          b0Actor.discards.push(actorPlayedCard);
          b0Actor.discard_sum = (b0Actor.discard_sum || 0) + actorPlayedCard.value;
          b0Actor.hand_count = Math.max(0, (b0Actor.hand_count || 1) - 1);
          b0Actor.last_banter = newActor.last_banter || b0Actor.last_banter;
        }
        const playLine = ui("spotlight_play", {
          name: newActor.name,
          card: `${actorPlayedCard.name} (${actorPlayedCard.value})`,
        });
        beat0State.status_banner = `${playLine}...`;
        beat0State.is_your_turn = false;

        stepQueue.push({
          state: beat0State,
          hideResultOverlay: true,
          focusLogSeq: lastQueuedSeq,
          targetHighlightId: null,
          turnRibbonOverride: ui("turn_ribbon"),
          seatDialogs: null,
          spotlightOverride: {
            tag: playLine,
            text: `${playLine}...`,
            card: actorPlayedCard,
          },
          pauseMs: 1600,
        });

        // Beat 1: Target B lights up as "Targeted" (+ A's dialog bubble if Card 1/2/3!)
        const beat1State = JSON.parse(JSON.stringify(beat0State));
        const targetLine = isZh
          ? `${newActor.name} 对 ${targetPlayer.name} 打出 ${actorPlayedCard.name} (${actorPlayedCard.value})...`
          : `${newActor.name} targets ${targetPlayer.name} with ${actorPlayedCard.name} (${actorPlayedCard.value})...`;
        beat1State.status_banner = targetLine;

        stepQueue.push({
          state: beat1State,
          hideResultOverlay: true,
          focusLogSeq: lastQueuedSeq,
          targetHighlightId: targetPlayer.id,
          turnRibbonOverride: ui("turn_ribbon"),
          seatDialogs: beat1Dialogs,
          spotlightOverride: {
            tag: `${newActor.name} → ${targetPlayer.name}`,
            text: isGuessCard && beat1Dialogs
              ? `${newActor.name} → ${targetPlayer.name}: "${beat1Dialogs[actorId].text.replace("💬 ", "")}"`
              : targetLine,
            card: actorPlayedCard,
          },
          pauseMs: STEP_INTERVAL_MS,
        });

        // Beat 2: Resolution on B (WITHOUT yet showing any subsequent Sanity Check discards, round tokens, OR next player's draw!)
        const beat2State = JSON.parse(JSON.stringify(state));
        stripSanityCheckFromState(beat2State, baseState, sanityEntries);
        stripNextPlayerDraw(beat2State, baseState, actorId);
        stripRoundTokens(beat2State, baseState);
        beat2State.players.forEach((p) => (p.is_current_turn = p.id === actorId));
        beat2State.is_your_turn = false;
        const firstSanitySeq = sanityEntries.length ? sanityEntries[0].seq : Infinity;
        const resEntries = newEntries.filter(
          (e) => e.seq < firstSanitySeq && e.kind !== "round_end" && e.kind !== "match_end"
        );
        const lastResSeq = resEntries.length ? resEntries[resEntries.length - 1].seq : actionEntry.seq;
        const hadElim = resEntries.some((e) => e.kind === "elimination");
        stepQueue.push({
          state: beat2State,
          hideResultOverlay: true,
          focusLogSeq: lastResSeq,
          targetHighlightId: targetPlayer.id,
          turnRibbonOverride: "★ Active Turn",
          seatDialogs: beat2Dialogs,
          pauseMs: hadElim ? ELIM_PAUSE_MS : STEP_INTERVAL_MS,
        });

        // Beat S: Any Sanity Check(s) triggered on the next player's turn!
        if (sanityEntries.length) {
          pushSanityCheckBeats(beat2State, state, sanityEntries, lastResSeq);
        }

        // Final Beat: Clear highlights & hand off to next player or Round Over
        stepQueue.push({
          state,
          hideResultOverlay: false,
          focusLogSeq: logs.length ? logs[logs.length - 1].seq : null,
          targetHighlightId: null,
          turnRibbonOverride: null,
          pauseMs: STEP_INTERVAL_MS,
        });

        updateQueueIndicator();
        scheduleStepDrain();
        return;
      }
    }
  }

  // Non-targeted play followed by Sanity Check(s)
  if (sanityEntries.length && baseState && baseState.match_id === state.match_id && baseState.round === state.round) {
    const firstSanitySeq = sanityEntries[0].seq;
    const preEntries = newEntries.filter((e) => e.seq < firstSanitySeq);
    let preState = JSON.parse(JSON.stringify(baseState));
    let preSeq = lastQueuedSeq;
    if (preEntries.length) {
      // Show the non-targeted action first (without Sanity Check discards, round tokens, or next player's draw yet)
      preState = JSON.parse(JSON.stringify(state));
      stripSanityCheckFromState(preState, baseState, sanityEntries);
      stripNextPlayerDraw(preState, baseState, preEntries[0].actor);
      stripRoundTokens(preState, baseState);
      preState.players.forEach((p) => (p.is_current_turn = false));
      preState.is_your_turn = false;
      preSeq = preEntries[preEntries.length - 1].seq;
      stepQueue.push({
        state: preState,
        hideResultOverlay: true,
        focusLogSeq: preSeq,
        targetHighlightId: null,
        pauseMs: STEP_INTERVAL_MS,
      });
    }
    pushSanityCheckBeats(preState, state, sanityEntries, preSeq);
    stepQueue.push({
      state,
      hideResultOverlay: false,
      focusLogSeq: logs.length ? logs[logs.length - 1].seq : null,
      targetHighlightId: null,
      pauseMs: STEP_INTERVAL_MS,
    });
    updateQueueIndicator();
    scheduleStepDrain();
    return;
  }

  // Non-targeted plays (e.g., 4: The Urchin / Necronomicon, 7: The Entertainer, 0: R'lyeh Insane)
  // Always pause AFTER the play resolves BEFORE the next player lights up and draws!
  const nonTargetedAction = newEntries.find((e) => e.kind === "action" && e.actor);
  const hasElimEntry = newEntries.some((e) => e.kind === "elimination" || e.kind === "sanity_fail");
  if (hasElimEntry) {
    const elimEntry = [...newEntries].reverse().find((e) => e.kind === "elimination" || e.kind === "sanity_fail");
    const elimBeatState = JSON.parse(JSON.stringify(state));
    stripNextPlayerDraw(elimBeatState, baseState, elimEntry.actor);
    stripRoundTokens(elimBeatState, baseState);
    elimBeatState.players.forEach((p) => (p.is_current_turn = false));
    elimBeatState.is_your_turn = false;
    stepQueue.push({
      state: elimBeatState,
      hideResultOverlay: true,
      focusLogSeq: elimEntry.seq,
      targetHighlightId: null,
      pauseMs: ELIM_PAUSE_MS,
    });
    stepQueue.push({
      state,
      hideResultOverlay: false,
      focusLogSeq: logs.length ? logs[logs.length - 1].seq : null,
      targetHighlightId: null,
      pauseMs: STEP_INTERVAL_MS,
    });
  } else if (
    nonTargetedAction &&
    baseState &&
    baseState.match_id === state.match_id &&
    baseState.round === state.round &&
    state.current_player_id !== nonTargetedAction.actor
  ) {
    // Beat 1: Show actor playing the card (next player has NOT drawn yet!)
    const playBeatState = JSON.parse(JSON.stringify(state));
    stripNextPlayerDraw(playBeatState, baseState, nonTargetedAction.actor);
    stripRoundTokens(playBeatState, baseState);
    playBeatState.players.forEach((p) => (p.is_current_turn = p.id === nonTargetedAction.actor));
    playBeatState.is_your_turn = false;
    stepQueue.push({
      state: playBeatState,
      hideResultOverlay: true,
      focusLogSeq: nonTargetedAction.seq,
      targetHighlightId: null,
      turnRibbonOverride: "★ Active Turn",
      pauseMs: STEP_INTERVAL_MS,
    });
    // Beat 2: Hand off to next player (now drawing their card) or Round Over
    stepQueue.push({
      state,
      hideResultOverlay: false,
      focusLogSeq: logs.length ? logs[logs.length - 1].seq : null,
      targetHighlightId: null,
      turnRibbonOverride: null,
      pauseMs: STEP_INTERVAL_MS,
    });
  } else if (newEntries.length >= 2) {
    newEntries.forEach((entry, idx) => {
      const isLast = idx === newEntries.length - 1;
      stepQueue.push({
        state,
        hideResultOverlay: isEndPhase && !isLast,
        focusLogSeq: entry.seq,
        targetHighlightId: null,
        pauseMs: STEP_INTERVAL_MS,
      });
    });
  } else {
    stepQueue.push({
      state,
      hideResultOverlay: false,
      focusLogSeq: newEntries.length === 1 ? newEntries[0].seq : null,
      targetHighlightId: null,
      pauseMs: STEP_INTERVAL_MS,
    });
  }
  updateQueueIndicator();
  scheduleStepDrain();
}

function renderHumanArea(state, hideResultOverlay, targetHighlightId = null, sanityCheckId = null, seatDialogs = null) {
  const human = (state.players || []).find((p) => p.is_human);
  if (!human) return;

  const humanAreaEl = document.getElementById("human-area");
  const isHumanSanity = sanityCheckId === "human";
  const isHumanTargeted = targetHighlightId === "human";
  const isHumanSelfTargeted = isHumanTargeted && Boolean(human.is_current_turn);
  const isHumanActiveTurn = Boolean(
    human.is_current_turn &&
      !hideResultOverlay &&
      state.phase !== "round_over" &&
      state.phase !== "match_over" &&
      !isHumanSanity &&
      (!isHumanTargeted || isHumanSelfTargeted)
  );
  if (humanAreaEl) {
    humanAreaEl.classList.toggle("targeted", isHumanTargeted && !isHumanSelfTargeted);
    humanAreaEl.classList.toggle("sanity-check", isHumanSanity);
    humanAreaEl.classList.toggle("current-turn", isHumanActiveTurn);
    let ribbon = humanAreaEl.querySelector(".turn-ribbon");
    if (isHumanSanity) {
      if (!ribbon) {
        ribbon = document.createElement("div");
        humanAreaEl.prepend(ribbon);
      }
      ribbon.className = "turn-ribbon sanity-ribbon";
      ribbon.textContent = isZhTheme() ? "🧠 半夜看群" : "🧠 Sanity Check";
    } else if (isHumanActiveTurn) {
      if (!ribbon) {
        ribbon = document.createElement("div");
        humanAreaEl.prepend(ribbon);
      }
      ribbon.className = "turn-ribbon";
      ribbon.textContent = ui("your_turn_ribbon");
    } else if (ribbon) {
      ribbon.remove();
    }

    const dlg = seatDialogs && seatDialogs["human"];
    let dlgEl = humanAreaEl.querySelector(".dialog-bubble");
    if (dlg) {
      if (!dlgEl) {
        dlgEl = document.createElement("div");
        humanAreaEl.prepend(dlgEl);
      }
      dlgEl.className = `dialog-bubble ${dlg.kind}`;
      dlgEl.textContent = dlg.text;
    } else if (dlgEl) {
      dlgEl.remove();
    }
  }

  const meta = document.getElementById("human-meta");
  const badges = [];
  if (targetHighlightId === "human") badges.push(`<span class="badge badge-targeted">${escapeHtml(ui("badge_targeted"))}</span>`);
  badges.push(renderStatusChip(human));
  if (human.protected) badges.push(`<span class="badge badge-protected">${escapeHtml(ui("badge_protected"))}</span>`);
  if (human.elimination_immune) badges.push(`<span class="badge badge-immune">${escapeHtml(ui("badge_immune"))}</span>`);
  if (state.rlyeh_owner === human.id) badges.push(`<span class="badge badge-insane">${escapeHtml(ui("badge_rlyeh"))}</span>`);

  meta.innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
      <strong style="font-size:1rem">${escapeHtml(human.name)}</strong>
      ${badges.join("")}
    </div>
    <div class="tokens-row">${renderTokens(human.sane_tokens, human.insane_tokens)}</div>
  `;

  const handEl = document.getElementById("human-hand");
  const legal = state.legal_moves || [];
  const legalCardIds = new Set(legal.map((m) => m.card_id));
  const interactiveNow = !hideResultOverlay && stepQueue.length === 0 && state.is_your_turn;

  if (interactiveNow && state.phase === "awaiting_move") {
    if (selectedCardId && !legalCardIds.has(selectedCardId)) {
      selectedCardId = null;
      selectedMode = "sane";
      selectedTarget = null;
      selectedGuess = null;
    }
  } else {
    selectedCardId = null;
  }

  const handKey = JSON.stringify({
    theme: getActiveThemeId(),
    cards: (state.your_hand || []).map((c) => c.id),
    interactiveNow,
    phase: state.phase,
    selectedCardId,
    legal: Array.from(legalCardIds).sort(),
  });

  if (handKey !== lastHandRenderKey) {
    lastHandRenderKey = handKey;
    handEl.innerHTML = (state.your_hand || [])
      .map((c, idx) => {
        const canClick = interactiveNow && state.phase === "awaiting_move" && legalCardIds.has(c.id);
        const isSelected = interactiveNow && state.phase === "awaiting_move" && selectedCardId === c.id;
        const insaneBlock = c.insane_summary
          ? `<div class="card-effect-block insane-block"><strong>${escapeHtml(ui("guide_insane_label"))}</strong> ${escapeHtml(c.insane_summary)}</div>`
          : "";

        return `
          <div class="game-card ${c.type} ${isSelected ? "selected" : ""} ${canClick ? "" : "disabled"}" data-card-id="${c.id}" data-idx="${idx}">
            <div class="card-top">
              <span class="card-val">${c.value}</span>
              <span class="card-type-tag ${c.type}">${escapeHtml(c.is_insane ? ui("type_other_world") : ui("type_arkham"))}</span>
            </div>
            <div class="card-name">${escapeHtml(c.name)}</div>
            <div class="card-effect-block"><strong>${escapeHtml(ui("guide_sane_label"))}</strong> ${escapeHtml(c.sane_summary)}</div>
            ${insaneBlock}
          </div>
        `;
      })
      .join("");

    handEl.querySelectorAll(".game-card").forEach((el) => {
      if (el.classList.contains("disabled")) return;
      el.onclick = () => {
        const cid = el.dataset.cardId;
        if (selectedCardId !== cid) {
          selectedCardId = cid;
          const modesForCard = legal.filter((m) => m.card_id === cid);
          selectedMode = modesForCard.some((m) => m.mode === "sane") ? "sane" : modesForCard[0]?.mode || "sane";
          selectedTarget = null;
          selectedGuess = null;
          renderHumanArea(state, hideResultOverlay, targetHighlightId, sanityCheckId, seatDialogs);
        }
      };
    });
  }

  renderActionControls(state, interactiveNow);
}

function renderActionControls(state, interactiveNow = false) {
  const box = document.getElementById("action-controls");

  if (!interactiveNow) {
    const waitSub = isZhTheme()
      ? (stepQueue.length > 0 ? "正在回放牌桌动态..." : "等待其他同事行动...")
      : (stepQueue.length > 0 ? "Playing back table actions..." : "Waiting for other investigators...");
    box.innerHTML = `
      <div class="muted" style="margin:auto;text-align:center;line-height:1.5">
        <div style="font-size:0.98rem;color:var(--text);margin-bottom:4px">${escapeHtml(state.status_banner)}</div>
        <div>${escapeHtml(waitSub)}</div>
      </div>
    `;
    return;
  }

  if (state.phase !== "awaiting_move") {
    const specialMsg = isZhTheme()
      ? "请在牌桌中央完成特殊结算操作。"
      : "Complete the special action in the center of the table.";
    box.innerHTML = `<div class="muted" style="margin:auto;text-align:center">${escapeHtml(specialMsg)}</div>`;
    return;
  }

  const legal = state.legal_moves || [];
  const modesForCard = legal.filter((m) => m.card_id === selectedCardId);
  if (!modesForCard.length) {
    box.innerHTML = "";
    return;
  }

  let activeRule = modesForCard.find((m) => m.mode === selectedMode) || modesForCard[0];
  selectedMode = activeRule.mode;

  const cardInfo = state.catalog[selectedCardId];
  const validTargets = activeRule.valid_targets || [];
  const guessOptions = activeRule.guess_options || [];

  if (validTargets.length === 1 && !selectedTarget) {
    selectedTarget = validTargets[0];
  } else if (selectedTarget && !validTargets.includes(selectedTarget)) {
    selectedTarget = null;
  }

  if (selectedGuess !== null && !guessOptions.includes(selectedGuess)) {
    selectedGuess = null;
  }

  const modeHtml =
    modesForCard.length > 1
      ? `
      <div>
        <div class="control-label">${isZhTheme() ? "选择效果（你已卷疯！）" : "Effect Mode (You are Insane!)"}</div>
        <div class="control-row">
          <button class="choice-btn ${selectedMode === "sane" ? "active" : ""}" data-mode="sane">${escapeHtml(ui("btn_mode_sane"))}</button>
          <button class="choice-btn ${selectedMode === "insane" ? "active" : ""}" data-mode="insane">✦ ${escapeHtml(ui("btn_mode_insane"))}</button>
        </div>
      </div>`
      : "";

  let targetHtml = "";
  if (validTargets.length > 0) {
    const btns = validTargets
      .map((tid) => {
        const p = state.players.find((x) => x.id === tid);
        const label = p ? (p.is_human ? `${p.name} ${ui("you_tag")}` : p.name) : tid;
        return `<button class="choice-btn ${selectedTarget === tid ? "active" : ""}" data-target="${tid}">${escapeHtml(label)}</button>`;
      })
      .join("");
    targetHtml = `
      <div>
        <div class="control-label">${escapeHtml(ui("label_target"))}</div>
        <div class="control-row">${btns}</div>
      </div>`;
  } else if (activeRule.no_valid_targets) {
    targetHtml = `<div class="muted">${escapeHtml(ui("no_valid_targets"))}</div>`;
  }

  let guessHtml = "";
  if (guessOptions.length > 0) {
    const btns = guessOptions
      .map(
        (g) =>
          `<button class="choice-btn ${selectedGuess === g ? "active" : ""}" data-guess="${g}">${g}</button>`
      )
      .join("");
    guessHtml = `
      <div>
        <div class="control-label">${escapeHtml(ui("label_guess"))}</div>
        <div class="control-row">${btns}</div>
      </div>`;
  }

  const readyToPlay =
    !pendingSubmission &&
    (validTargets.length === 0 || selectedTarget !== null) &&
    (guessOptions.length === 0 || selectedGuess !== null);

  const effectDesc = selectedMode === "insane" ? cardInfo.insane_text : cardInfo.sane_text;
  const modeLabel = selectedMode === "insane" ? ui("token_insane_label") : ui("token_sane_label");

  box.innerHTML = `
    <div>
      <strong style="color:var(--gold)">${cardInfo.value}: ${escapeHtml(cardInfo.name)}</strong>
      <div class="muted" style="margin-top:3px;line-height:1.38">${escapeHtml(effectDesc)}</div>
    </div>
    ${modeHtml}
    ${targetHtml}
    ${guessHtml}
    <div style="margin-top:auto;display:flex;justify-content:flex-end">
      <button class="btn ${selectedMode === "insane" ? "btn-insane" : "btn-primary"}" id="btn-confirm-play" ${readyToPlay ? "" : "disabled"}>
        ${pendingSubmission ? escapeHtml(ui("submitting_move")) : `${escapeHtml(ui("btn_play_card", { name: cardInfo.name }))} (${escapeHtml(modeLabel)})`}
      </button>
    </div>
  `;

  box.querySelectorAll("[data-mode]").forEach((b) => {
    b.onclick = () => {
      selectedMode = b.dataset.mode;
      selectedTarget = null;
      selectedGuess = null;
      renderActionControls(state, true);
    };
  });
  box.querySelectorAll("[data-target]").forEach((b) => {
    b.onclick = () => {
      selectedTarget = b.dataset.target;
      renderActionControls(state, true);
    };
  });
  box.querySelectorAll("[data-guess]").forEach((b) => {
    b.onclick = () => {
      selectedGuess = Number(b.dataset.guess);
      renderActionControls(state, true);
    };
  });

  const confirmBtn = document.getElementById("btn-confirm-play");
  if (confirmBtn) {
    confirmBtn.onclick = () => {
      submitMove({
        card_id: selectedCardId,
        mode: selectedMode,
        target: selectedTarget,
        guess: selectedGuess,
      });
    };
  }
}

async function submitMove(movePayload) {
  if (pendingSubmission) return;
  pendingSubmission = true;
  if (currentState) renderActionControls(currentState, true);
  await postJson("/api/move", movePayload);
}

function renderCardGuide(catalog, themeId = null) {
  const body = document.getElementById("card-guide-body");
  const tid = themeId || getActiveThemeId();
  if (!catalog || lastGuideThemeId === tid) return;
  lastGuideThemeId = tid;
  const isZh = tid === "zh";
  const cards = Object.values(catalog).sort((a, b) => a.value - b.value || (a.is_insane ? 1 : -1));
  body.innerHTML = `
    <table class="guide-table">
      <thead>
        <tr>
          <th>${isZh ? "点数" : "Val"}</th>
          <th>${isZh ? "角色卡" : "Card"}</th>
          <th>${isZh ? "类型" : "Type"}</th>
          <th>${isZh ? "张数" : "Qty"}</th>
          <th>${isZh ? "清醒效果" : "Sane Effect"}</th>
          <th>${isZh ? "疯狂效果" : "Insane Effect"}</th>
        </tr>
      </thead>
      <tbody>
        ${cards
          .map(
            (c) => `
          <tr>
            <td><strong>${c.value}</strong></td>
            <td><strong>${escapeHtml(c.name)}</strong></td>
            <td><span class="card-type-tag ${c.type}">${escapeHtml(c.is_insane ? ui("type_other_world") : ui("type_arkham"))}</span></td>
            <td>${c.count}</td>
            <td>${escapeHtml(c.sane_text)}</td>
            <td>${c.insane_text ? escapeHtml(c.insane_text) : '<span class="muted">—</span>'}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function updateVisibility() {
  const lobby = document.getElementById("lobby-view");
  const table = document.getElementById("table-view");
  const showLobby = forceLobby || !currentState || currentState.phase === "lobby";
  lobby.classList.toggle("hidden", !showLobby);
  table.classList.toggle("hidden", showLobby);
}

function applyStep(step) {
  const { state, hideResultOverlay, focusLogSeq, targetHighlightId, spotlightOverride, turnRibbonOverride, sanityCheckId, seatDialogs, pauseMs } = step;
  const prev = prevStateSnapshot;
  lastStepRenderAt = Date.now();
  lastStepPauseMs = pauseMs || STEP_INTERVAL_MS;
  pendingSubmission = false;
  currentState = state;

  if (state.themes && Object.keys(state.themes).length) {
    themesMap = state.themes;
    if (!appliedThemeId && state.theme && themesMap[state.theme]) {
      selectedThemeId = state.theme;
    }
  }
  applyThemeStaticUI(false);

  if (state.catalog) renderCardGuide(state.catalog, getActiveThemeId());
  renderLobby(state);

  document.getElementById("status-text").textContent = state.status_banner || (isZhTheme() ? "就绪" : "Ready");
  const dot = document.getElementById("status-dot");
  dot.classList.remove("thinking", "your-turn");
  if (!hideResultOverlay && stepQueue.length === 0 && state.is_your_turn) {
    dot.classList.add("your-turn");
  } else if (state.phase && !["lobby", "round_over", "match_over"].includes(state.phase)) {
    dot.classList.add("thinking");
  }

  updateVisibility();

  if (state.phase && state.phase !== "lobby" && !forceLobby) {
    renderOpponents(state, prev, hideResultOverlay, targetHighlightId, turnRibbonOverride, sanityCheckId, seatDialogs);
    renderTableCenter(state, prev, { hideResultOverlay, focusLogSeq, spotlightOverride });
    renderHumanArea(state, hideResultOverlay, targetHighlightId, sanityCheckId, seatDialogs);
    triggerStateAnimations(prev, state);
  }
  prevStateSnapshot = state;
}

async function pollState() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    const data = await res.json();
    if (data.updated_at !== lastSeenUpdatedAt) {
      lastSeenUpdatedAt = data.updated_at;
      const isReset =
        !currentState ||
        data.phase === "lobby" ||
        data.match_id !== currentState.match_id;
      if (isReset) {
        if (stepDrainTimer) {
          clearTimeout(stepDrainTimer);
          stepDrainTimer = null;
        }
        stepQueue = [];
        prevRenderedLogSeq = 0;
        prevStateSnapshot = null;
        lastQueuedState = data;
        applyStep({ state: data, hideResultOverlay: false, focusLogSeq: null, targetHighlightId: null });
      } else {
        enqueueStateAsBeats(data);
      }
    }
  } catch (err) {
    document.getElementById("status-text").textContent = "Reconnecting to local server...";
  }
}

// Event Listeners
document.getElementById("human-name").addEventListener("input", (e) => {
  e.target.dataset.userEdited = e.target.value.trim() ? "true" : "";
});

document.getElementById("btn-start-match").onclick = async () => {
  const btn = document.getElementById("btn-start-match");
  btn.disabled = true;
  btn.textContent = ui("starting_match");

  const theme = getActiveTheme();
  const defaultHuman = (theme && theme.meta && theme.meta.default_human_name) || "You";

  const cpus = Array.from(document.querySelectorAll(".cpu-config-box")).map((box, idx) => ({
    id: `cpu-${idx + 1}`,
    name: box.querySelector(".cpu-name").value.trim() || `CPU ${idx + 1}`,
    model: box.querySelector(".cpu-model").value,
    personality: box.querySelector(".cpu-personality").value.trim(),
  }));

  const payload = {
    theme: selectedThemeId,
    human_name: document.getElementById("human-name").value.trim() || defaultHuman,
    sanity_check_stop_on_insane: document.getElementById("sanity-mode").value === "one_by_one",
    enable_banter: (document.getElementById("banter-mode")?.value || "on") === "on",
    cpus,
  };

  forceLobby = false;
  await postJson("/api/new-game", payload);
  document.getElementById("status-text").textContent = ui("starting_match");
  setTimeout(() => {
    btn.disabled = false;
    btn.textContent = ui("btn_start_match");
  }, 1500);
};

document.getElementById("btn-new-game-header").onclick = () => {
  forceLobby = !forceLobby;
  if (currentState && currentState.phase === "lobby") forceLobby = true;
  applyThemeStaticUI(true);
  renderLobby(currentState || {}, false);
  updateVisibility();
};

document.getElementById("btn-card-guide").onclick = () => {
  document.getElementById("card-guide-modal").classList.remove("hidden");
};
document.getElementById("btn-close-guide").onclick = () => {
  document.getElementById("card-guide-modal").classList.add("hidden");
};
document.getElementById("modal-backdrop").onclick = () => {
  document.getElementById("card-guide-modal").classList.add("hidden");
};

pollState();
setInterval(pollState, 600);
