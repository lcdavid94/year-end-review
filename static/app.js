// Game id comes from ?game=<id>; a tab without one (or with an expired one) creates a fresh game.
let gameId = new URLSearchParams(window.location.search).get("game");
let createGamePromise = null;
let currentState = null;
let prevStateSnapshot = null;
let lastSeenSessionId = null;
let lastSeenVersion = -1;
let lastSeenViewerId = null;
let pendingSubmission = false;
const NN_MAX_SEATS = 4; // tables bigger than this play their AI seats with the rule bot (engine.NN_MAX_SEATS)
let submitSafetyTimer = null;

// Theme / localization state (loaded once from /api/config)
let themesMap = {};
let publicBaseUrl = null; // from /api/config: the address friends can reach (e.g. a tunnel)
let selectedThemeId = "zh";
let appliedThemeId = null;
let lastGuideThemeId = null;

// Selection state for human's turn
let selectedCardId = null;
let selectedMode = "sane";
let selectedTarget = null;
let selectedGuess = null;
let lastHandRenderKey = "";

let prevRenderedLogSeq = 0;
let resultModalDismissedKey = null;

// "join" is the lobby screen for a visitor who has no seat yet.
function isLobbyPhase(phase) {
  return phase === "lobby" || phase === "join";
}

function myInfo(state = currentState) {
  return (state && state.me) || null;
}

function amHost(state = currentState) {
  const me = myInfo(state);
  return Boolean(me && me.is_host);
}

function getActiveThemeId() {
  const showLobby = !currentState || isLobbyPhase(currentState.phase);
  if (showLobby) return selectedThemeId;
  return (currentState && currentState.theme) || selectedThemeId || "zh";
}

function getActiveTheme() {
  const tid = getActiveThemeId();
  return themesMap[tid] || themesMap.zh || themesMap.en || null;
}

function getActiveCatalog() {
  const theme = getActiveTheme();
  return (theme && theme.catalog) || {};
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

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function gameUrl(action, id = gameId) {
  return `/api/games/${encodeURIComponent(id || "")}/${action}`;
}

// Shared by the poll loop and the start button so concurrent callers never create two games.
function ensureGame() {
  if (gameId) return Promise.resolve();
  if (!createGamePromise) {
    createGamePromise = createGame().finally(() => {
      createGamePromise = null;
    });
  }
  return createGamePromise;
}

// The server forgot game `requestedId` (idle expiry or restart): drop the id so the next poll/ensureGame
// starts fresh. Only if the page is still on that game: a late reply must never discard a newer game.
function handleGameNotFound(res, requestedId) {
  if (res && res.code === "game_not_found") {
    if (gameId === requestedId) gameId = null;
    return true;
  }
  return false;
}

// Seat tokens: one per game, kept in this browser. The server knows who we are only from this token.
function tokenKey(id) {
  return `seat-token:${id}`;
}

function seatToken(id = gameId) {
  if (!id) return null;
  try {
    return window.localStorage.getItem(tokenKey(id));
  } catch (err) {
    return null;
  }
}

function saveSeatToken(id, token) {
  try {
    window.localStorage.setItem(tokenKey(id), token);
  } catch (err) {
    // Private mode without storage: the seat lasts until this tab reloads.
  }
  memoryTokens[id] = token;
}

const memoryTokens = {};

function authHeaders(id) {
  const token = seatToken(id) || (id && memoryTokens[id]);
  return token ? { "X-Seat-Token": token } : {};
}

async function createGame() {
  const nameInput = document.getElementById("human-name");
  const name = nameInput && nameInput.dataset.userEdited ? nameInput.value.trim() : "";
  const res = await postJson("/api/games", { theme: selectedThemeId, name }, null);
  if (!res || !res.ok || !res.game_id) {
    const err = new Error((res && res.error) || "Could not create a game.");
    err.isCreateGameError = true;
    throw err;
  }
  gameId = res.game_id;
  if (res.token) saveSeatToken(gameId, res.token);
  const url = new URL(window.location.href);
  url.searchParams.set("game", gameId);
  window.history.replaceState(null, "", url);
  lastSeenSessionId = null;
  lastSeenVersion = -1;
}

async function postJson(url, payload = {}, id = gameId) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(id) },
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
  setText("label-table-order", ui("label_table_order"));
  setText("label-player-count", ui("label_player_count"));
  document.querySelectorAll("#player-count option").forEach((o) => {
    o.textContent = ui("player_count_option", { n: o.value });
  });
  setText("opt-shuffle-seats", ui("opt_shuffle_seats"));
  setText("opt-random-start", ui("opt_random_start"));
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

// The lobby is server-driven: seats come from state.seats. Only the host can edit; everyone else sees
// the same table read-only. Visitors without a seat get the join panel instead.
let lobbyRenderKey = "";

function renderLobby(state) {
  const container = document.getElementById("cpu-config-list");
  if (!container || !state) return;
  const seats = state.seats || [];
  const me = myInfo(state);
  const isHost = amHost(state);
  const joinView = state.phase === "join";

  const shareInput = document.getElementById("share-link");
  if (shareInput && gameId) shareInput.value = `${publicBaseUrl || window.location.origin}/?game=${gameId}`;
  setText("label-share-link", ui("share_link_label"));

  document.getElementById("join-panel").classList.toggle("hidden", !joinView);
  document.getElementById("lobby-config").classList.toggle("hidden", joinView);
  if (joinView) {
    setText("join-heading", ui("join_heading"));
    setText(
      "join-note",
      state.reclaim_name
        ? ui("join_reclaim", { name: state.reclaim_name })
        : state.match_running
        ? ui("join_match_running")
        : state.joinable
        ? ui("join_note")
        : ui("join_full")
    );
    const joinBtn = document.getElementById("btn-join");
    if (!joinBtn.dataset.busy) {
      joinBtn.disabled = !state.joinable;
      joinBtn.textContent = ui("btn_join");
    }
    // Taking over a reopened seat keeps that seat's name, so don't ask for one.
    const joinName = document.getElementById("join-name");
    joinName.placeholder = ui("cpu_name_placeholder");
    joinName.classList.toggle("hidden", Boolean(state.reclaim_name));
    return;
  }

  const mySeat = seats.find((seat) => me && seat.id === me.player_id);
  const nameInput = document.getElementById("human-name");
  if (nameInput && mySeat && document.activeElement !== nameInput) nameInput.value = mySeat.name;
  if (nameInput) nameInput.disabled = !isHost;
  document.getElementById("sanity-mode").disabled = !isHost;
  document.getElementById("shuffle-seats").disabled = !isHost;
  const countSelect = document.getElementById("player-count");
  countSelect.disabled = !isHost;
  if (document.activeElement !== countSelect) countSelect.value = String(seats.length);
  document.getElementById("random-start").disabled = !isHost;

  const openSeats = seats.filter((seat) => seat.kind === "open").length;
  const startBtn = document.getElementById("btn-start-match");
  startBtn.classList.toggle("hidden", !isHost);
  if (!startBtn.dataset.busy) startBtn.disabled = openSeats > 0;
  setText("lobby-hint", !isHost ? ui("waiting_for_host") : openSeats ? ui("start_blocked_open") : "");
  const fillBtn = document.getElementById("btn-fill-ai");
  fillBtn.classList.toggle("hidden", !isHost || openSeats === 0);
  fillBtn.textContent = ui("btn_fill_ai");

  // Re-render the seat boxes only when something changed and the host isn't editing one of them.
  const key = JSON.stringify([seats, isHost, me && me.player_id, getActiveThemeId()]);
  if (key === lobbyRenderKey || container.contains(document.activeElement)) return;
  lobbyRenderKey = key;

  const modelOptions = [
    { value: "nn_easy", label: ui("model_nn_easy") },
    { value: "nn_medium", label: ui("model_nn_medium") },
    { value: "nn_hard", label: ui("model_nn_hard") },
  ];
  const dis = isHost ? "" : "disabled";
  // The neural-network AIs only know four seats; bigger tables play every AI seat with the rule bot.
  const ruleOnly = seats.length > NN_MAX_SEATS;

  container.innerHTML = seats
    .map((seat) => {
      const isMe = Boolean(me && seat.id === me.player_id);
      const tags = `${seat.is_host ? ui("host_tag") : ""}${isMe ? ui("seat_you") : ""}`;
      let kindHtml = "";
      if (!seat.is_host) {
        const opts = [
          seat.kind === "human"
            ? `<option value="friend" selected>${escapeHtml(ui("seat_kind_friend", { name: seat.name }))}</option>`
            : "",
          `<option value="ai" ${seat.kind === "ai" ? "selected" : ""}>${escapeHtml(ui("seat_kind_ai"))}</option>`,
          `<option value="open" ${seat.kind === "open" ? "selected" : ""}>${escapeHtml(ui("seat_kind_open"))}</option>`,
        ].join("");
        kindHtml = `
          <div class="form-group">
            <label>${escapeHtml(ui("label_seat_kind"))}</label>
            <select class="seat-kind" ${dis}>${opts}</select>
          </div>`;
      }
      let bodyHtml;
      if (seat.kind === "ai") {
        const modelOpts = modelOptions
          .map((m) => `<option value="${m.value}" ${m.value === seat.model ? "selected" : ""}>${escapeHtml(m.label)}</option>`)
          .join("");
        bodyHtml = `
          <div class="form-group">
            <label>${escapeHtml(ui("label_cpu_name"))}</label>
            <input type="text" class="seat-name" value="${escapeHtml(seat.name)}" maxlength="24" ${dis} />
          </div>
          <div class="form-group">
            <label>${escapeHtml(ui("label_cpu_model"))}</label>
            ${
              ruleOnly
                ? `<div class="seat-status">${escapeHtml(ui("model_rule"))}</div>`
                : `<select class="seat-model" ${dis}>${modelOpts}</select>`
            }
          </div>`;
      } else if (seat.kind === "open") {
        bodyHtml = `<div class="seat-status">${escapeHtml(ui("seat_waiting_friend"))}</div>`;
      } else {
        bodyHtml = `<div class="seat-status joined">${escapeHtml(seat.name)}${escapeHtml(tags)}</div>`;
      }
      return `
        <div class="cpu-config-box ${isMe ? "is-you" : ""}" data-seat-index="${seat.index}">
          <h4>${escapeHtml(ui("seat_label", { n: seat.index + 1 }))}</h4>
          ${kindHtml}
          ${bodyHtml}
        </div>`;
    })
    .join("");
}

document.getElementById("player-count").addEventListener("change", (e) => {
  const seats = (currentState && currentState.seats) || [];
  if (!amHost() || !currentState || currentState.phase !== "lobby") return;
  const count = Number(e.target.value);
  const removed = seats.slice(count).filter((seat) => seat.kind === "human").map((seat) => seat.name);
  if (removed.length && !window.confirm(ui("confirm_remove_players", { names: removed.join("、") }))) {
    e.target.value = String(seats.length);
    return;
  }
  e.target.blur();
  sendSeatChange({ count });
});

async function sendSeatChange(payload) {
  const requestedId = gameId;
  let res = null;
  try {
    res = await postJson(gameUrl("seats", requestedId), payload, requestedId);
  } catch (err) {
    res = null;
  }
  lobbyRenderKey = ""; // re-render from the server's answer on the next poll, success or not
  if (!res || !res.ok) {
    setText("status-text", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
  }
}

// Presence changes without a new state version (a friend's browser simply stops polling), so this runs
// after every poll: offline / waiting-for-takeover badges, the host's reissue button, and the
// "waiting for X to reconnect" note when the table is stuck on an absent player.
// Phases in which the table is waiting for the current player to act.
const WAITING_PHASES = ["awaiting_move", "awaiting_rlyeh_decision", "awaiting_tillinghast_redistribute"];

function renderPresence(state) {
  if (!state || !state.seats || !currentState) return;
  const inMatch = !isLobbyPhase(state.phase);
  for (const seat of state.seats) {
    let el = null;
    if (inMatch) {
      // Attach to the seat card itself (rebuilt on every render), not its wider layout slot.
      const slot = isViewer(seat.id, state) ? null : document.getElementById(`seat-${seatPosition(seat.id, state)}`);
      el = slot && (slot.querySelector(".seat-card") || slot);
    } else {
      el = document.querySelector(`#cpu-config-list [data-seat-index="${seat.index}"]`);
    }
    if (!el) continue;
    const label = seat.reclaimable
      ? ui("seat_reissued_badge")
      : seat.kind === "human" && !seat.online
      ? ui("offline_badge")
      : "";
    el.classList.toggle("seat-offline", Boolean(label));
    if (label) el.dataset.presence = label;
    else delete el.dataset.presence;

    const wantButton = inMatch && amHost(state) && !seat.is_host && seat.kind === "human" && !seat.online && !seat.reclaimable;
    let btn = el.querySelector(".reissue-btn");
    if (wantButton && !btn) {
      btn = document.createElement("button");
      btn.className = "btn btn-ghost reissue-btn";
      btn.textContent = ui("btn_reissue_seat");
      btn.onclick = () => reissueSeat(seat.index, seat.name);
      el.appendChild(btn);
    } else if (!wantButton && btn) {
      btn.remove();
    }
  }

  // Only touch the status line when the waiting note itself changes: error messages written there by
  // other code (a rejected move, a failed seat change) must stay until the next real update.
  const statusEl = document.getElementById("status-text");
  if (statusEl && statusEl.dataset.base !== undefined) {
    let note = "";
    const waitingForMove = WAITING_PHASES.includes(state.phase);
    if (waitingForMove && state.current_player_id && !isViewer(state.current_player_id, state)) {
      const cur = state.seats.find((seat) => seat.id === state.current_player_id);
      if (cur && cur.kind === "human" && (!cur.online || cur.reclaimable)) {
        note = ui("waiting_reconnect", { name: cur.name });
      }
    }
    if (note !== (statusEl.dataset.note || "")) {
      statusEl.textContent = note ? `${statusEl.dataset.base} · ${note}` : statusEl.dataset.base;
      statusEl.dataset.note = note;
    }
  }
}

async function reissueSeat(index, name) {
  if (!amHost() || !window.confirm(ui("confirm_reissue", { name }))) return;
  const requestedId = gameId;
  let res = null;
  try {
    res = await postJson(gameUrl("reissue", requestedId), { index }, requestedId);
  } catch (err) {
    res = null;
  }
  if (!res || !res.ok) {
    setText("status-text", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
  }
}

// Host only: send every player back to the lobby (seats are kept).
async function backToLobby() {
  const requestedId = gameId;
  let res = null;
  try {
    res = await postJson(gameUrl("lobby", requestedId), { theme: selectedThemeId }, requestedId);
  } catch (err) {
    res = null;
  }
  if (!res || !res.ok) {
    setText("status-text", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
  }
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

/* Smooth Solid Card Flight Animation (no fade — slides cleanly into the destination card slot) */
function animateCardFlight(fromEl, toEl, cardInfo = null, hideTargetDuringFlight = false, delayMs = 0) {
  const stage = document.getElementById("table-stage");
  const fx = document.getElementById("fx-layer");
  if (!stage || !fx || !fromEl || !toEl) return;

  if (hideTargetDuringFlight) {
    toEl.style.visibility = "hidden";
  }

  const launch = () => {
    const sRect = stage.getBoundingClientRect();
    const fRect = fromEl.getBoundingClientRect();
    const tRect = toEl.getBoundingClientRect();
    if (!fRect.width || !tRect.width) {
      if (hideTargetDuringFlight) toEl.style.visibility = "";
      return;
    }

    const cardW = hideTargetDuringFlight ? Math.max(36, Math.min(tRect.width, 96)) : 54;
    const cardH = hideTargetDuringFlight ? Math.max(44, Math.min(tRect.height, 110)) : 72;

    const startX = fRect.left + fRect.width / 2 - sRect.left - cardW / 2;
    const startY = fRect.top + fRect.height / 2 - sRect.top - cardH / 2;
    const endX = tRect.left + tRect.width / 2 - sRect.left - cardW / 2;
    const endY = tRect.top + tRect.height / 2 - sRect.top - cardH / 2;

    const el = document.createElement("div");
    el.style.width = `${cardW}px`;
    el.style.height = `${cardH}px`;
    if (cardInfo) {
      el.className = `flying-card ${cardInfo.type || "arkham"}`;
      el.innerHTML = `<div style="font-size:0.9rem;color:var(--gold);line-height:1">${cardInfo.value}</div><div style="margin-top:2px;line-height:1.1">${escapeHtml(cardInfo.name)}</div>`;
    } else {
      el.className = "flying-card back";
      el.textContent = "✦";
    }

    el.style.transform = `translate3d(${startX}px, ${startY}px, 0)`;
    fx.appendChild(el);

    // Force layout so the initial transform is committed before sliding to destination
    el.getBoundingClientRect();
    requestAnimationFrame(() => {
      el.style.transform = `translate3d(${endX}px, ${endY}px, 0)`;
    });

    setTimeout(() => {
      if (hideTargetDuringFlight) {
        toEl.style.visibility = "";
      }
      el.remove();
    }, 440);
  };

  if (delayMs > 0) {
    setTimeout(launch, delayMs);
  } else {
    launch();
  }
}

// Seats are laid out relative to the viewer: you at the bottom ("self"), then the other players
// clockwise in turn order, starting on your left. Which slots are used depends on the table size.
const OTHER_SEAT_POSITIONS = ["left", "top-left", "top", "top-right", "right"];
const SEAT_LAYOUTS = {
  1: ["top"],
  2: ["left", "right"],
  3: ["left", "top", "right"],
  4: ["left", "top-left", "top-right", "right"],
  5: ["left", "top-left", "top", "top-right", "right"],
};

function seatLayout(state = currentState) {
  const others = Math.max(0, ((state && state.players) || []).length - 1);
  return SEAT_LAYOUTS[others] || SEAT_LAYOUTS[3];
}

function viewerIdOf(state = currentState) {
  return (state && state.viewer_id) || "human";
}

function seatPosition(playerId, state = currentState) {
  const players = (state && state.players) || [];
  const idx = players.findIndex((p) => p.id === playerId);
  if (idx < 0) return null;
  const me = Math.max(0, players.findIndex((p) => p.id === viewerIdOf(state)));
  const rel = (idx - me + players.length) % players.length;
  return rel === 0 ? "self" : seatLayout(state)[rel - 1] || null;
}

function isViewer(playerId, state = currentState) {
  return playerId === viewerIdOf(state);
}

function getSeatElement(playerId) {
  if (isViewer(playerId)) return document.getElementById("human-area");
  return document.getElementById(`seat-${seatPosition(playerId)}`);
}

function getPlayerHandAnchor(playerId) {
  if (isViewer(playerId)) {
    return document.getElementById("human-hand") || document.getElementById("human-area");
  }
  const seat = document.getElementById(`seat-${seatPosition(playerId)}`);
  return (seat && seat.querySelector(".opp-cards-fan")) || seat;
}

function getPlayerHandCardSlot(playerId) {
  if (isViewer(playerId)) {
    const handCards = document.querySelectorAll("#human-hand .game-card");
    if (handCards.length) return { el: handCards[handCards.length - 1], isCardSlot: true };
    return { el: getPlayerHandAnchor(playerId), isCardSlot: false };
  }
  const seat = document.getElementById(`seat-${seatPosition(playerId)}`);
  const backs = seat ? seat.querySelectorAll(".mini-card-back") : [];
  if (backs.length) return { el: backs[backs.length - 1], isCardSlot: true };
  return { el: getPlayerHandAnchor(playerId), isCardSlot: false };
}

function triggerStateAnimations(prev, next) {
  if (!prev || prev.match_id !== next.match_id) return;
  const deckEl = document.getElementById("deck-stack") || document.getElementById("deck-pile");
  const centerMat = document.getElementById("center-discards-grid");

  if (next.round > prev.round) {
    (next.players || []).forEach((p, idx) => {
      setTimeout(() => animateCardFlight(deckEl, getPlayerHandAnchor(p.id), null, false), idx * 110);
    });
    return;
  }

  const swapPair = next.presentation && next.presentation.swap_pair;
  if (Array.isArray(swapPair) && swapPair.length === 2) {
    const [aId, bId] = swapPair;
    const slotA = getPlayerHandCardSlot(aId);
    const slotB = getPlayerHandCardSlot(bId);
    if (slotA.el && slotB.el) {
      animateCardFlight(slotA.el, slotB.el, null, slotB.isCardSlot);
      animateCardFlight(slotB.el, slotA.el, null, slotA.isCardSlot);
    }
  }

  const prevMap = Object.fromEntries((prev.players || []).map((p) => [p.id, p]));
  const pres = next.presentation || {};
  const sanityCheckId = pres.sanity_check_id || null;
  const deckToDiscardTarget = pres.deck_to_discard_target || null;
  const forcedRedrawTarget = pres.forced_redraw_target || null;
  const redrawFromAside = Boolean(pres.redraw_from_aside);

  for (const p of next.players || []) {
    const old = prevMap[p.id];
    if (!old) continue;

    const oldDiscardsLen = (old.discards || []).length;
    const newDiscardsLen = (p.discards || []).length;
    const addedCount = newDiscardsLen - oldDiscardsLen;
    const isFromDeck = sanityCheckId === p.id || deckToDiscardTarget === p.id;

    if (addedCount > 0) {
      const laneEl = document.getElementById(`discard-lane-${seatPosition(p.id, next)}`) || centerMat;
      const discardCards = laneEl ? laneEl.querySelectorAll(".table-discard-card") : [];
      const originEl = isFromDeck ? deckEl : getPlayerHandAnchor(p.id);
      for (let i = 0; i < addedCount; i++) {
        const cardObj = p.discards[oldDiscardsLen + i];
        const destIdx = oldDiscardsLen + i;
        const destEl = discardCards[destIdx] || discardCards[discardCards.length - 1] || laneEl;
        animateCardFlight(originEl, destEl, cardObj, Boolean(discardCards.length), i * 180);
      }
    }

    const isForcedRedraw = forcedRedrawTarget === p.id;
    if (p.hand_count > old.hand_count || isForcedRedraw) {
      const slot = getPlayerHandCardSlot(p.id);
      // On forced discard-and-redraw (Card 5), let the discard finish + pause briefly before drawing!
      const drawDelayMs = isForcedRedraw ? 680 : 0;
      const drawOrigin = isForcedRedraw && redrawFromAside ? (document.getElementById("aside-card") || deckEl) : deckEl;
      animateCardFlight(drawOrigin, slot.el, null, slot.isCardSlot, drawDelayMs);
    }
  }
}

function renderOpponents(
  state,
  prev,
  hideResultOverlay,
  targetHighlightId = null,
  turnRibbonOverride = null,
  sanityCheckId = null,
  seatDialogs = null,
  activeActorId = null
) {
  const prevMap = Object.fromEntries(((prev && prev.players) || []).map((p) => [p.id, p]));
  const revealAll = !hideResultOverlay && (state.phase === "round_over" || state.phase === "match_over");

  const usedPositions = seatLayout(state);
  for (const pos of OTHER_SEAT_POSITIONS) {
    const slot = document.getElementById(`seat-${pos}`);
    if (!slot) continue;
    const unused = !usedPositions.includes(pos);
    slot.classList.toggle("slot-unused", unused);
    const lane = document.getElementById(`discard-lane-${pos}`);
    if (lane) lane.classList.toggle("slot-unused", unused);
    const p = (state.players || []).find((x) => seatPosition(x.id, state) === pos);
    if (!p) {
      slot.innerHTML = "";
      if (lane) lane.innerHTML = "";
      continue;
    }

    const old = prevMap[p.id];
    const justEliminated = old && old.active && !p.active;
    const isTargeted = targetHighlightId === p.id;
    const isSanityCheck = sanityCheckId === p.id;
    const isCurrentActor = activeActorId ? p.id === activeActorId : Boolean(p.is_current_turn);
    const isSelfTargeted = isTargeted && isCurrentActor;

    const classes = ["seat-card"];
    const isActiveTurn = Boolean(isCurrentActor && !revealAll && !isSanityCheck && (!isTargeted || isSelfTargeted));
    if (isActiveTurn) classes.push("current-turn");
    if (isTargeted && !isSelfTargeted) classes.push("targeted");
    if (isSanityCheck) classes.push("sanity-check");
    if (!p.active) classes.push("eliminated");
    if (justEliminated) classes.push("just-eliminated");

    const ribbonText = turnRibbonOverride || ui("turn_ribbon");
    const turnRibbon = isSanityCheck
      ? `<div class="turn-ribbon sanity-ribbon">${escapeHtml(ui("sanity_ribbon"))}</div>`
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

    slot.innerHTML = `
      <div class="${classes.join(" ")}">
        ${turnRibbon}
        ${dialogHtml}
        <div class="seat-header">
          <div class="seat-name">${escapeHtml(p.name)}</div>
          ${p.is_human ? "" : `<span class="seat-model">${escapeHtml(p.model)}</span>`}
        </div>
        <div class="badges-row">${badges.join("")}</div>
        <div class="tokens-row">${renderTokens(p.sane_tokens, p.insane_tokens)}</div>
        <div class="opp-hand-row">
          <div class="opp-cards-fan">${handHtml}</div>
        </div>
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

function renderCenterDiscards(state, prev, activeActorId = null) {
  const prevMap = Object.fromEntries(((prev && prev.players) || []).map((p) => [p.id, p]));

  for (const p of state.players || []) {
    const zone = document.getElementById(`discard-lane-${seatPosition(p.id, state)}`);
    if (!zone) continue;

    const old = prevMap[p.id];
    const prevLen = old && prev && prev.round === state.round ? (old.discards || []).length : (p.discards || []).length;
    const isCurrentActor = activeActorId ? p.id === activeActorId : Boolean(p.is_current_turn);
    zone.classList.toggle("active-lane", isCurrentActor);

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

  // Center Discards Mat
  renderCenterDiscards(state, prev, stepMeta && stepMeta.activeActorId);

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

  // Public log
  renderPublicLogDom(state);

  // Bottom-right Card Counter (strictly from human's view: excludes public discards & your own hand)
  renderCardCounter(state);

  // Result modal overlay & top-right corner actions (round_over / match_over)
  const resModal = document.getElementById("result-modal");
  const resPanel = document.getElementById("result-panel");
  const cornerActions = document.getElementById("table-corner-actions");
  const showEndResult =
    !hideResultOverlay &&
    (state.phase === "round_over" || state.phase === "match_over") &&
    Boolean(state.round_result);

  if (showEndResult) {
    const rr = state.round_result;
    const isMatch = state.phase === "match_over";
    const resultKey = `${state.match_id}:${state.round}:${state.phase}`;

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
            <div>${escapeHtml(ui("showdown_hand_label"))}<strong>${handStr}</strong></div>
            <div class="muted">${escapeHtml(statusTxt)}</div>
          </div>
        `;
      })
      .join("");

    const dismissLabel = ui("btn_view_table");
    const showResultLabel = ui("btn_show_result");
    const primaryLabel = isMatch ? ui("btn_play_again") : ui("btn_next_round");

    const triggerNextRound = async () => {
      if (pendingSubmission) return;
      pendingSubmission = true;
      document.querySelectorAll(".js-next-round-btn").forEach((b) => {
        b.disabled = true;
        b.textContent = ui("dealing_next");
      });
      const requestedId = gameId;
      let res = null;
      try {
        res = await postJson(gameUrl("next-round", requestedId), {}, requestedId);
      } catch (err) {
        res = null;
      }
      if (!res || !res.ok) {
        pendingSubmission = false;
        const expired = handleGameNotFound(res, requestedId);
        document.querySelectorAll(".js-next-round-btn").forEach((b) => {
          b.disabled = expired;
          b.textContent = primaryLabel;
        });
        setText("status-text", expired ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
      }
    };

    const triggerPlayAgain = () => {
      resultModalDismissedKey = null;
      if (resModal) resModal.classList.add("hidden");
      backToLobby();
    };

    const dismissResultModal = () => {
      resultModalDismissedKey = resultKey;
      if (resModal) resModal.classList.add("hidden");
    };

    const heading = isMatch ? ui("match_over_title") : ui("round_over_title", { round: rr.round });
    const waitingBtn = `<button class="btn btn-primary" disabled>${escapeHtml(ui("waiting_for_host_short"))}</button>`;
    const primaryModalBtn = !amHost(state)
      ? waitingBtn
      : isMatch
      ? `<button class="btn btn-primary" id="btn-result-new-game">${escapeHtml(primaryLabel)}</button>`
      : `<button class="btn btn-primary js-next-round-btn" id="btn-next-round" ${pendingSubmission ? "disabled" : ""}>${escapeHtml(primaryLabel)}</button>`;

    resPanel.innerHTML = `
      <div class="result-modal-header">
        <h3>${escapeHtml(heading)} — ${escapeHtml(rr.reason)}</h3>
        <button class="btn btn-ghost" id="btn-close-result" title="${escapeHtml(dismissLabel)}">✕</button>
      </div>
      <div>${escapeHtml(ui("winner_line", { winners: (rr.winner_names || []).join(", ") }))}</div>
      <div class="showdown-grid">${showdownHtml}</div>
      <div class="result-modal-actions">
        <button class="btn btn-ghost" id="btn-dismiss-result">${escapeHtml(dismissLabel)}</button>
        ${primaryModalBtn}
      </div>
    `;

    if (resModal) {
      resModal.classList.toggle("hidden", resultModalDismissedKey === resultKey);
    }

    const backdrop = document.getElementById("result-modal-backdrop");
    if (backdrop) backdrop.onclick = dismissResultModal;
    const closeBtn = document.getElementById("btn-close-result");
    if (closeBtn) closeBtn.onclick = dismissResultModal;
    const dismissBtn = document.getElementById("btn-dismiss-result");
    if (dismissBtn) dismissBtn.onclick = dismissResultModal;
    const nextBtn = document.getElementById("btn-next-round");
    if (nextBtn) nextBtn.onclick = triggerNextRound;
    const newBtn = document.getElementById("btn-result-new-game");
    if (newBtn) newBtn.onclick = triggerPlayAgain;

    if (cornerActions) {
      const cornerPrimaryBtn = !amHost(state)
        ? waitingBtn
        : isMatch
        ? `<button class="btn btn-primary" id="btn-corner-new-game">${escapeHtml(primaryLabel)}</button>`
        : `<button class="btn btn-primary js-next-round-btn" id="btn-corner-next-round" ${pendingSubmission ? "disabled" : ""}>${escapeHtml(primaryLabel)}</button>`;
      cornerActions.classList.remove("hidden");
      cornerActions.innerHTML = `
        <button class="btn btn-ghost" id="btn-corner-show-result">${escapeHtml(showResultLabel)}</button>
        ${cornerPrimaryBtn}
      `;
      const showBtn = document.getElementById("btn-corner-show-result");
      if (showBtn) {
        showBtn.onclick = () => {
          resultModalDismissedKey = null;
          if (resModal) resModal.classList.remove("hidden");
        };
      }
      const cornerNext = document.getElementById("btn-corner-next-round");
      if (cornerNext) cornerNext.onclick = triggerNextRound;
      const cornerNew = document.getElementById("btn-corner-new-game");
      if (cornerNew) cornerNew.onclick = triggerPlayAgain;
    }
  } else {
    if (resModal) resModal.classList.add("hidden");
    if (cornerActions) {
      cornerActions.classList.add("hidden");
      cornerActions.innerHTML = "";
    }
  }

  // Special action panels (R'lyeh, Randall Tillinghast)
  const spPanel = document.getElementById("special-action-panel");
  const interactiveSpecial = Boolean(stepMeta && stepMeta.interactiveNow);
  if (interactiveSpecial && state.phase === "awaiting_rlyeh_decision") {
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
  } else if (interactiveSpecial && state.phase === "awaiting_tillinghast_redistribute" && state.pending_tillinghast) {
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

  // Hide the center deck dock only while an inline special-action panel is open
  const deckDock = document.getElementById("deck-pile");
  if (deckDock) {
    deckDock.classList.toggle("hidden", !spPanel.classList.contains("hidden"));
  }
}

function renderCardCounter(state) {
  const grid = document.getElementById("card-counter-grid");
  const catalog = getActiveCatalog();
  if (!grid || !state || !Object.keys(catalog).length) return;

  const totals = {};
  const remaining = {};
  const namesByVal = {};
  for (let v = 0; v <= 8; v++) {
    totals[v] = 0;
    remaining[v] = 0;
    namesByVal[v] = [];
  }

  for (const c of Object.values(catalog)) {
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

function renderPublicLogDom(state) {
  const logEl = document.getElementById("public-log");
  if (!logEl) return;
  const logs = state.public_log || [];
  const lastSeq = logs.length ? logs[logs.length - 1].seq : 0;
  logEl.innerHTML = logs
    .map((e, idx) => {
      const isNew = prevRenderedLogSeq > 0 ? e.seq > prevRenderedLogSeq : idx === logs.length - 1;
      return `<div class="log-entry ${escapeHtml(e.kind)}${isNew ? " log-latest" : ""}">${escapeHtml(e.text)}</div>`;
    })
    .join("");
  logEl.scrollTop = logEl.scrollHeight;
  prevRenderedLogSeq = Math.max(prevRenderedLogSeq, lastSeq);
}

function renderHumanArea(
  state,
  hideResultOverlay,
  targetHighlightId = null,
  sanityCheckId = null,
  seatDialogs = null,
  turnRibbonOverride = null,
  activeActorId = null,
  interactiveNow = false
) {
  const myId = viewerIdOf(state);
  const human = (state.players || []).find((p) => p.id === myId);
  if (!human) return;

  const humanAreaEl = document.getElementById("human-area");
  const isHumanSanity = sanityCheckId === myId;
  const isHumanTargeted = targetHighlightId === myId;
  const isHumanCurrent = activeActorId ? activeActorId === myId : Boolean(human.is_current_turn);
  const isHumanSelfTargeted = isHumanTargeted && isHumanCurrent;
  const isHumanActiveTurn = Boolean(
    isHumanCurrent &&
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
      ribbon.textContent = ui("sanity_ribbon");
    } else if (isHumanActiveTurn) {
      if (!ribbon) {
        ribbon = document.createElement("div");
        humanAreaEl.prepend(ribbon);
      }
      ribbon.className = "turn-ribbon";
      ribbon.textContent = turnRibbonOverride || ui("your_turn_ribbon");
    } else if (ribbon) {
      ribbon.remove();
    }

    const dlg = seatDialogs && seatDialogs[myId];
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
  if (targetHighlightId === myId) badges.push(`<span class="badge badge-targeted">${escapeHtml(ui("badge_targeted"))}</span>`);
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
          renderHumanArea(
            state,
            hideResultOverlay,
            targetHighlightId,
            sanityCheckId,
            seatDialogs,
            turnRibbonOverride,
            activeActorId,
            interactiveNow
          );
        }
      };
    });
  }

  renderActionControls(state, interactiveNow);
}

// While a card that needs a target is selected, the valid targets' seat boxes (your own info bar for
// yourself) are clickable and do the same as the matching target button.
const TARGET_SEAT_IDS = [...OTHER_SEAT_POSITIONS.map((pos) => `seat-${pos}`), "human-meta"];

function targetSeatElement(playerId, state) {
  if (isViewer(playerId, state)) return document.getElementById("human-meta");
  const pos = seatPosition(playerId, state);
  return pos ? document.getElementById(`seat-${pos}`) : null;
}

function syncTargetableSeats(state, targetIds = [], picked = null) {
  for (const id of TARGET_SEAT_IDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.classList.remove("targetable", "target-picked");
    delete el.dataset.targetPlayer;
  }
  for (const pid of targetIds) {
    const el = targetSeatElement(pid, state);
    if (!el) continue;
    el.classList.add("targetable");
    el.classList.toggle("target-picked", pid === picked);
    el.dataset.targetPlayer = pid;
  }
}

for (const id of TARGET_SEAT_IDS) {
  const el = document.getElementById(id);
  if (!el) continue;
  el.addEventListener("click", (e) => {
    // Buttons inside a seat (e.g. the host's reopen-seat button) keep their own meaning.
    if (e.target.closest("button")) return;
    const pid = el.dataset.targetPlayer;
    if (!pid || !el.classList.contains("targetable") || pendingSubmission || !currentState) return;
    selectedTarget = pid;
    renderActionControls(currentState, true);
  });
}

function renderActionControls(state, interactiveNow = false) {
  const box = document.getElementById("action-controls");
  syncTargetableSeats(state);

  if (!interactiveNow) {
    const waitSub = ui("waiting_for_others");
    box.innerHTML = `
      <div class="muted" style="margin:auto;text-align:center;line-height:1.5">
        <div style="font-size:0.98rem;color:var(--text);margin-bottom:4px">${escapeHtml(state.status_banner)}</div>
        <div>${escapeHtml(waitSub)}</div>
      </div>
    `;
    return;
  }

  if (state.phase !== "awaiting_move") {
    const specialMsg = ui("special_action_hint");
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

  const cardInfo = getActiveCatalog()[selectedCardId];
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
  if (!pendingSubmission) syncTargetableSeats(state, validTargets, selectedTarget);

  const modeHtml =
    modesForCard.length > 1
      ? `
      <div>
        <div class="control-label">${escapeHtml(ui("label_effect_mode"))}</div>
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
        const label = p ? (isViewer(p.id, state) ? `${p.name} ${ui("you_tag")}` : p.name) : tid;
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

function clearSubmitSafetyTimer() {
  if (submitSafetyTimer !== null) {
    clearTimeout(submitSafetyTimer);
    submitSafetyTimer = null;
  }
}

async function submitMove(movePayload) {
  if (pendingSubmission) return;
  pendingSubmission = true;
  const submittedVersion = lastSeenVersion;
  const requestedId = gameId;
  if (currentState) renderActionControls(currentState, true);

  clearSubmitSafetyTimer();
  submitSafetyTimer = setTimeout(() => {
    submitSafetyTimer = null;
    if (pendingSubmission && lastSeenVersion === submittedVersion) {
      pendingSubmission = false;
      if (currentState) renderActionControls(currentState, Boolean(currentState.is_your_turn));
    }
  }, 8000);

  try {
    const res = await postJson(gameUrl("move", requestedId), movePayload, requestedId);
    if (!res || !res.ok) {
      clearSubmitSafetyTimer();
      pendingSubmission = false;
      const errText = handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("move_rejected");
      setText("status-text", errText);
      if (currentState) renderActionControls(currentState, Boolean(currentState.is_your_turn));
    }
  } catch (err) {
    clearSubmitSafetyTimer();
    pendingSubmission = false;
    setText("status-text", ui("submit_failed"));
    if (currentState) renderActionControls(currentState, Boolean(currentState.is_your_turn));
  }
}

function renderCardGuide(catalog, themeId = null) {
  const body = document.getElementById("card-guide-body");
  const tid = themeId || getActiveThemeId();
  if (!catalog || lastGuideThemeId === tid) return;
  lastGuideThemeId = tid;
  const cards = Object.values(catalog).sort((a, b) => a.value - b.value || (a.is_insane ? 1 : -1));
  body.innerHTML = `
    <table class="guide-table">
      <thead>
        <tr>
          <th>${escapeHtml(ui("guide_col_value"))}</th>
          <th>${escapeHtml(ui("guide_col_card"))}</th>
          <th>${escapeHtml(ui("guide_col_type"))}</th>
          <th>${escapeHtml(ui("guide_col_count"))}</th>
          <th>${escapeHtml(ui("guide_col_sane"))}</th>
          <th>${escapeHtml(ui("guide_col_insane"))}</th>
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
  const showLobby = !currentState || isLobbyPhase(currentState.phase);
  lobby.classList.toggle("hidden", !showLobby);
  table.classList.toggle("hidden", showLobby);
}

function renderState(state) {
  const prev = prevStateSnapshot;
  const pres = state.presentation || {};
  const hideResultOverlay = Boolean(pres.hide_result_overlay);
  const targetHighlightId = pres.target_highlight_id || null;
  const sanityCheckId = pres.sanity_check_id || null;
  const turnRibbonOverride = pres.turn_ribbon || null;
  const seatDialogs = pres.seat_dialogs || null;
  const spotlightOverride = pres.spotlight || null;
  const activeActorId = pres.active_actor_id || null;
  const interactiveNow =
    (pres.interactive !== undefined ? Boolean(pres.interactive) : true) &&
    !hideResultOverlay &&
    Boolean(state.is_your_turn);

  clearSubmitSafetyTimer();
  pendingSubmission = false;
  currentState = state;

  if (!appliedThemeId && state.theme && themesMap[state.theme]) {
    selectedThemeId = state.theme;
  }
  applyThemeStaticUI(false);

  const activeCatalog = getActiveCatalog();
  if (Object.keys(activeCatalog).length) renderCardGuide(activeCatalog, getActiveThemeId());
  renderLobby(state);

  document.getElementById("btn-new-game-header").classList.toggle("hidden", !amHost(state) || isLobbyPhase(state.phase));
  const statusEl = document.getElementById("status-text");
  statusEl.dataset.base =
    state.last_error || state.status_banner || (state.phase === "join" ? ui("join_heading") : ui("status_ready"));
  statusEl.textContent = statusEl.dataset.base;
  statusEl.dataset.note = "";
  const dot = document.getElementById("status-dot");
  dot.classList.remove("thinking", "your-turn");
  if (interactiveNow) {
    dot.classList.add("your-turn");
  } else if (state.phase && !isLobbyPhase(state.phase) && !["round_over", "match_over"].includes(state.phase)) {
    dot.classList.add("thinking");
  }

  updateVisibility();

  if (state.phase && !isLobbyPhase(state.phase)) {
    renderOpponents(
      state,
      prev,
      hideResultOverlay,
      targetHighlightId,
      turnRibbonOverride,
      sanityCheckId,
      seatDialogs,
      activeActorId
    );
    renderTableCenter(state, prev, {
      hideResultOverlay,
      spotlightOverride,
      activeActorId,
      interactiveNow,
    });
    renderHumanArea(
      state,
      hideResultOverlay,
      targetHighlightId,
      sanityCheckId,
      seatDialogs,
      turnRibbonOverride,
      activeActorId,
      interactiveNow
    );
    triggerStateAnimations(prev, state);
  }
  prevStateSnapshot = state;
}

async function pollState() {
  try {
    await ensureGame();
    const requestedId = gameId;
    const res = await fetch(gameUrl("state", requestedId), { cache: "no-store", headers: authHeaders(requestedId) });
    if (gameId !== requestedId) return; // The page switched games meanwhile; this reply is stale.
    if (res.status === 404) {
      // Game expired or the server restarted: start a fresh one on the next poll.
      gameId = null;
      return;
    }
    const data = await res.json();
    if (gameId !== requestedId) return;
    const sessionChanged = Boolean(data.session_id && data.session_id !== lastSeenSessionId);
    if (sessionChanged) {
      lastSeenSessionId = data.session_id;
      lastSeenVersion = -1;
    }
    const ver = typeof data.state_version === "number" ? data.state_version : -1;
    // The version tracks the game, not who is looking: joining (or being removed) changes what this
    // browser should see without a new version, and a reply sent before the token existed may carry the
    // same version as the first one after. So a change of identity always re-renders.
    const viewer = data.me ? data.me.player_id : null;
    const viewerChanged = viewer !== lastSeenViewerId;
    if (sessionChanged || viewerChanged || ver > lastSeenVersion) {
      lastSeenVersion = ver;
      lastSeenViewerId = viewer;
      const isReset =
        sessionChanged ||
        viewerChanged ||
        !currentState ||
        isLobbyPhase(data.phase) ||
        data.match_id !== currentState.match_id;
      if (isReset) {
        prevRenderedLogSeq = 0;
        prevStateSnapshot = null;
        resultModalDismissedKey = null;
      }
      renderState(data);
    }
    renderPresence(data);
  } catch (err) {
    document.getElementById("status-text").textContent =
      err && err.isCreateGameError ? err.message : "Reconnecting to local server...";
  }
}

async function pollLoop() {
  if (!configLoaded && (await loadConfig())) {
    // Re-render the current view now that the catalog and UI strings are available.
    lastSeenVersion = -1;
  }
  await pollState();
  setTimeout(pollLoop, 250);
}

// Event Listeners
document.getElementById("human-name").addEventListener("input", (e) => {
  e.target.dataset.userEdited = e.target.value.trim() ? "true" : "";
});

document.getElementById("btn-start-match").onclick = async () => {
  const btn = document.getElementById("btn-start-match");
  btn.disabled = true;
  btn.dataset.busy = "1";
  btn.textContent = ui("starting_match");
  const resetButton = () => {
    delete btn.dataset.busy;
    btn.disabled = false;
    btn.textContent = ui("btn_start_match");
  };

  const requestedId = gameId;
  let res = null;
  try {
    // Make sure the host's latest name edit is saved before the seats become a match.
    const nameInput = document.getElementById("human-name");
    const hostSeat = ((currentState && currentState.seats) || [])[0];
    const typed = nameInput.value.trim();
    if (hostSeat && typed && typed !== hostSeat.name) {
      await postJson(gameUrl("seats", requestedId), { index: 0, name: typed }, requestedId);
    }
    res = await postJson(
      gameUrl("new-game", requestedId),
      {
        theme: selectedThemeId,
        sanity_check_stop_on_insane: document.getElementById("sanity-mode").value === "one_by_one",
        shuffle_seats: document.getElementById("shuffle-seats").checked,
        random_start: document.getElementById("random-start").checked,
      },
      requestedId
    );
  } catch (err) {
    res = null;
  }
  if (!res || !res.ok) {
    setText("status-text", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
    resetButton();
    return;
  }
  document.getElementById("status-text").textContent = ui("starting_match");
  setTimeout(resetButton, 1500);
};

document.getElementById("human-name").addEventListener("change", (e) => {
  if (amHost() && currentState && currentState.phase === "lobby") sendSeatChange({ index: 0, name: e.target.value });
});

document.getElementById("cpu-config-list").addEventListener("change", (e) => {
  const box = e.target.closest("[data-seat-index]");
  if (!box || !amHost()) return;
  const payload = { index: Number(box.dataset.seatIndex) };
  if (e.target.classList.contains("seat-kind")) {
    if (e.target.value === "friend") return;
    payload.kind = e.target.value;
  } else if (e.target.classList.contains("seat-name")) {
    payload.name = e.target.value;
  } else if (e.target.classList.contains("seat-model")) {
    payload.model = e.target.value;
  } else {
    return;
  }
  e.target.blur(); // let the seat boxes re-render with the server's answer
  sendSeatChange(payload);
});

// renderLobby skips redrawing the seats while the host is editing one; once focus leaves them, catch up
// on anything that changed meanwhile (e.g. a friend joined) without waiting for the next version.
document.getElementById("cpu-config-list").addEventListener("focusout", () => {
  setTimeout(() => {
    if (currentState && isLobbyPhase(currentState.phase)) renderLobby(currentState);
  }, 0);
});

document.getElementById("btn-fill-ai").onclick = async () => {
  if (!amHost()) return;
  const requestedId = gameId;
  let res = null;
  try {
    res = await postJson(gameUrl("fill-ai", requestedId), {}, requestedId);
  } catch (err) {
    res = null;
  }
  lobbyRenderKey = "";
  if (!res || !res.ok) {
    setText("status-text", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
  }
};

document.getElementById("btn-copy-link").onclick = async () => {
  const input = document.getElementById("share-link");
  const btn = document.getElementById("btn-copy-link");
  try {
    await navigator.clipboard.writeText(input.value);
  } catch (err) {
    input.select();
    document.execCommand("copy");
  }
  btn.textContent = ui("link_copied");
  setTimeout(() => (btn.textContent = ui("btn_copy_link")), 1500);
};

document.getElementById("btn-join").onclick = async () => {
  const btn = document.getElementById("btn-join");
  btn.disabled = true;
  btn.dataset.busy = "1";
  btn.textContent = ui("joining");
  const requestedId = gameId;
  let res = null;
  try {
    res = await postJson(gameUrl("join", requestedId), { name: document.getElementById("join-name").value.trim() }, null);
  } catch (err) {
    res = null;
  }
  delete btn.dataset.busy;
  if (res && res.ok && res.token) {
    saveSeatToken(requestedId, res.token);
    lastSeenVersion = -1;
    lobbyRenderKey = "";
    return;
  }
  btn.disabled = false;
  btn.textContent = ui("btn_join");
  setText("join-note", handleGameNotFound(res, requestedId) ? ui("game_expired") : (res && res.error) || ui("submit_failed"));
};

document.getElementById("btn-new-game-header").onclick = () => {
  if (!amHost() || !currentState || isLobbyPhase(currentState.phase)) return;
  const finished = ["round_over", "match_over"].includes(currentState.phase);
  if (finished || window.confirm(ui("confirm_back_to_lobby"))) backToLobby();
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

let configLoaded = false;

async function loadConfig() {
  try {
    const res = await fetch("/api/config", { cache: "no-store" });
    const cfg = await res.json();
    if (cfg && cfg.themes && Object.keys(cfg.themes).length) {
      themesMap = cfg.themes;
      publicBaseUrl = cfg.public_url || null;
      if (cfg.default_theme && themesMap[cfg.default_theme]) {
        selectedThemeId = cfg.default_theme;
      }
      configLoaded = true;
      applyThemeStaticUI(true);
    }
  } catch (err) {
    // pollLoop() retries until the config has loaded.
  }
  return configLoaded;
}

function boot() {
  pollLoop();
}

boot();
