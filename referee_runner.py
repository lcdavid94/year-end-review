#!/usr/bin/env python3
"""
Deterministic Python Referee Orchestrator for 《年终述职》 (Year-End Review 27-card game).

Replaces the LLM Referee subagent with pure Python:
    Browser UI <--> server.py <--> referee_runner.py (engine.py) <--> CPU Player Agents

Key guarantees:
- Zero stalls / hallucinated tool calls: deterministic async polling loop.
- Zero UTF-8 / Base64 encoding issues: Python passes dicts directly to engine.py.
- Strict privacy: CPU agents receive ONLY build_compact_cpu_view(state, cpu_id).
- Never auto-advances round_over; stays alive after match_over for new_game / return_lobby.
- 10s timeout nudge + automatic flash_lite fallback + deterministic legal-move fallback.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

import engine
import themes

EVENT_INBOX_PATH = engine.STATE_DIR / "event_inbox.json"
SUPPORTED_MODELS = {"inherit", "flash", "flash_lite", "pro"}
FALLBACK_MODEL = "flash_lite"

MOVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "card_id": {"type": "string"},
        "mode": {"type": "string", "enum": ["sane", "insane"]},
        "target": {"type": ["string", "null"]},
        "guess": {"type": ["integer", "null"]},
        "banter": {"type": "string"},
    },
    "required": ["analysis", "card_id", "mode", "banter"],
}

RLYEH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "end_round": {"type": "boolean"},
        "banter": {"type": "string"},
    },
    "required": ["analysis", "end_round", "banter"],
}

TILLINGHAST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "assignments": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "banter": {"type": "string"},
    },
    "required": ["analysis", "assignments", "banter"],
}

CARD_RULES: dict[str, str] = {
    "tommy_gun": "Target any player (or self): put top 2 deck cards into their discard (no effects).",
    "rlyeh": "Sane = same as tommy_gun. Insane = flip deck face-up (top visible); at start of your next turn (before Sanity Check), you may end the round.",
    "stowaway_eggs": "Out if PLAYED; safe if DISCARDED.",
    "investigators": "Target player & guess non-1 value (0-8); hit = out.",
    "cultists": "Sane = same as investigators. Insane = if target holds 1 -> out; else also guess non-1 value.",
    "the_fed": "Secretly peek at target's hand.",
    "nightgaunt": "Sane = peek. Insane = peek AND take a full extra turn (no Sanity Check).",
    "the_boxer": "Compare hands with target; lower value is out (tie = safe).",
    "deep_one": "Sane = compare hands. Insane = target a Sane player -> instant elimination.",
    "the_urchin": "Protected from targeting until your next turn.",
    "necronomicon": "Sane = protected. Insane = IMMUNE to all elimination for the rest of the round.",
    "the_musician": "Target any player (or self) to discard & redraw.",
    "stowaway": "Sane = discard & redraw. Insane = steal target's hand, give them stowaway_eggs (0) if available, then immediately play 1 of your 2 cards.",
    "the_sailor": "Trade hands with target.",
    "randall_tillinghast": "Sane = trade hands. Insane = collect ALL active hands (even PROT), view them, keep 1, redistribute 1 to each other player.",
    "the_entertainer": "No effect (must play if paired with a 5-8 card).",
    "shoggoth": "Sane = no effect (forced with 5-8). Insane = if remaining hand is 5-8, immediately WIN THE ROUND.",
    "the_dilettante": "Out if played or discarded.",
    "cthulhu": "Out if played/discarded. Insane = if you ALREADY have >=2 OW cards in discard, immediately WIN THE ENTIRE MATCH (else out).",
}

CPU_STANDING_PROMPT_TEMPLATE = (
    "You are a CPU player in the 27-card workplace deduction game 《年终述职》 (Year-End Review).\n"
    "Theme setting: {setting_intro}\n"
    "Character: {name} ({player_id})\n"
    "Personality: {personality}\n"
    "{voice_block}"
    "\n"
    "GAME RULES (27-CARD DECK):\n"
    "- Win the match: reach 2 Sane tokens OR 3 Insane tokens (or trigger cthulhu's Insane effect).\n"
    "- Round end: last player standing OR deck empty -> highest hand value wins (ties share victory; each tied player gains a token). "
    "Winner gains 1 Insane token if Insane (1+ OW card in discard), else 1 Sane token.\n"
    "- Insanity & Sanity Check: having >=1 OW card in your discard makes you Insane. You unlock Insane effects on OW cards, "
    "BUT at the start of each turn you must reveal 1 deck card per OW card in your discard; hitting any OW card eliminates you (unless IMMUNE).\n"
    "- Forced 7: if holding a 7 AND any 5-8 card, you MUST play the 7.\n"
    "- Protection / Immunity: PROT = cannot be targeted until their next turn; IMMUNE = cannot be eliminated by ANY effect (including Sanity Check or discarding an 8).\n\n"
    "CARD REFERENCE (val | id [theme name] | qty | Rule | Flavor):\n"
    "{card_reference}\n\n"
    "TACTICAL GUIDELINES:\n"
    "1. Never self-eliminate: never play the_dilettante, stowaway_eggs, or cthulhu (<2 prior OW discards), "
    "and NEVER target yourself with Card 5 (the_musician / stowaway Sane) while holding an 8 (the_dilettante / cthulhu) if any other target exists.\n"
    "2. Check `notes` first: if you know a target's card and they haven't discarded/traded it, snipe them with Card 1, beat them with Card 3, or force-discard an 8 with Card 5.\n"
    "3. Never guess a value with 0 copies in `unseen_by_val`; prefer high-probability or high-threat values.\n"
    "4. Don't compare hands (Card 3 Sane) while holding a low card (0-3) unless forced or you know the target's card is lower.\n"
    "5. Don't waste elimination attacks on IMMUNE players; prioritize stopping leaders (S1 or I2 tokens, or players with 2+ OW discards who threaten cthulhu).\n"
    "6. Match your personality while playing smartly.\n\n"
    "OUTPUT FORMAT:\n"
    "- Your move must strictly match one entry in `legal_moves`.\n"
    "- Put your private deduction in `analysis` first (up to 100 words; never shown to players).\n"
    "{banter_output_rule}"
    "- Return the schema-compliant JSON object via `finish`."
)


def build_card_reference(theme_id: str | None = None, *, include_flavor: bool = True) -> str:
    theme = themes.load_theme(theme_id)
    lines: list[str] = []
    for c in theme["cards"]:
        cid = c["id"]
        kind = "OW" if c["is_insane"] else "Normal"
        aside = ", set aside" if c.get("set_aside_special") else ""
        rule = CARD_RULES.get(cid, c.get("sane_summary", ""))
        flavor = (c.get("flavor") or "").strip() if include_flavor else ""
        flavor_part = f" | Flavor: {flavor}" if flavor else ""
        lines.append(f"- {c['value']} {cid} [{c['name']}] (×{c['count']}, {kind}{aside}) | Rule: {rule}{flavor_part}")
    return "\n".join(lines)


def build_standing_prompt(
    player_cfg: dict[str, Any],
    theme_id: str | None = None,
    *,
    enable_banter: bool = True,
) -> str:
    theme = themes.load_theme(theme_id)
    ref = theme["referee"]
    pid = player_cfg["id"]
    name = player_cfg.get("name") or pid
    personality = player_cfg.get("personality") or "Office worker"

    voice_block = ""
    if enable_banter:
        voice_examples: list[str] = []
        for preset in theme["meta"].get("default_cpus", []):
            if preset.get("name") == name and preset.get("voice_examples"):
                voice_examples = list(preset["voice_examples"])
                break
        if voice_examples:
            voice_block = "Voice examples (match this tone in banter):\n" + "\n".join(
                f'- "{line}"' for line in voice_examples
            ) + "\n"

    banter_output_rule = (
        f"- Banter style: {ref['banter_instruction']} Never reveal your hidden card in `banter`.\n"
        if enable_banter
        else "- Banter is disabled for this match; omit banter and focus purely on optimal play.\n"
    )

    return CPU_STANDING_PROMPT_TEMPLATE.format(
        setting_intro=ref.get("setting_intro", ""),
        name=name,
        player_id=pid,
        personality=personality,
        voice_block=voice_block,
        card_reference=build_card_reference(theme_id, include_flavor=enable_banter),
        banter_output_rule=banter_output_rule,
    )

# AgentFactory(standing_prompt, role, model) -> async callable(turn_prompt, schema) -> dict
AgentFactory = Callable[[str, str, str], Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]]


def normalize_model(model: str | None) -> str:
    if model in SUPPORTED_MODELS:
        return model
    return FALLBACK_MODEL


def schema_for_phase(phase: str, *, enable_banter: bool = True) -> dict[str, Any]:
    if phase == "awaiting_rlyeh_decision":
        base = RLYEH_SCHEMA
    elif phase == "awaiting_tillinghast_redistribute":
        base = TILLINGHAST_SCHEMA
    else:
        base = MOVE_SCHEMA
    if enable_banter:
        return base
    return {
        "type": "object",
        "properties": {k: v for k, v in base["properties"].items() if k != "banter"},
        "required": [k for k in base["required"] if k != "banter"],
    }


def format_cpu_turn_prompt(view: dict[str, Any], retry_error: str | None = None) -> str:
    payload = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    if retry_error:
        return (
            f"Your previous move was invalid (error: {retry_error}). "
            f"Choose a strictly valid move from legal_moves and include a short banter line:\n{payload}"
        )
    return f"It is your turn (phase={view.get('phase')}). Choose your best legal move:\n{payload}"


def format_cpu_nudge_prompt(view: dict[str, Any]) -> str:
    payload = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    return (
        f"Reminder: no response received within 10 seconds — please act now (phase={view.get('phase')})! "
        f"Choose a legal move from legal_moves and return the JSON via finish:\n{payload}"
    )


def build_fallback_move(
    view: dict[str, Any],
    theme_id: str | None = None,
    *,
    enable_banter: bool = True,
) -> dict[str, Any]:
    """Build a guaranteed-legal move from a compact CPU view so a match can never stall."""
    ref_strings = themes.load_theme(theme_id)["referee"]
    phase = view.get("phase")
    legal_moves = view.get("legal_moves") or []

    if phase == "awaiting_rlyeh_decision":
        return {"end_round": False, "banter": ref_strings["fallback_rlyeh"] if enable_banter else ""}

    if phase == "awaiting_tillinghast_redistribute":
        if legal_moves:
            spec = legal_moves[0]
            targets = spec.get("targets") or []
            pool = list(spec.get("pool") or [])
            assignments = {tid: pool[i] for i, tid in enumerate(targets) if i < len(pool)}
            return {"assignments": assignments, "banter": ref_strings["fallback_tillinghast"] if enable_banter else ""}
        return {"assignments": {}, "banter": ref_strings["fallback_tillinghast"] if enable_banter else ""}

    if not legal_moves:
        return {"card_id": "", "mode": "sane", "target": None, "guess": None, "banter": ""}

    avoid_ids = {"the_dilettante", "stowaway_eggs"}
    chosen = None
    for m in legal_moves:
        if m.get("card_id") not in avoid_ids:
            chosen = m
            break
    if chosen is None:
        chosen = legal_moves[0]

    valid_targets = chosen.get("valid_targets") or []
    guess_options = chosen.get("guess_options") or []
    return {
        "card_id": chosen["card_id"],
        "mode": chosen.get("mode", "sane"),
        "target": valid_targets[0] if valid_targets else None,
        "guess": (5 if 5 in guess_options else guess_options[0]) if guess_options else None,
        "banter": ref_strings["fallback_move"] if enable_banter else "",
    }


def read_inbox_event(inbox_path: Path = EVENT_INBOX_PATH) -> dict[str, Any] | None:
    if not inbox_path.exists():
        return None
    try:
        data = json.loads(inbox_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("event_id"):
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


class RefereeController:
    """Pure-Python controller bridging server.py's inbox, engine.py, and CPU agents."""

    def __init__(
        self,
        agent_factory: AgentFactory,
        *,
        log_fn: Callable[[str], None] = print,
        state_path: Path = engine.GAME_STATE_PATH,
        human_view_path: Path = engine.HUMAN_VIEW_PATH,
        inbox_path: Path = EVENT_INBOX_PATH,
        cpu_timeout_s: float | None = 10.0,
        poll_interval_s: float = 0.2,
    ) -> None:
        self.agent_factory = agent_factory
        self.log = log_fn
        self.state_path = state_path
        self.human_view_path = human_view_path
        self.inbox_path = inbox_path
        self.cpu_timeout_s = cpu_timeout_s
        self.poll_interval_s = poll_interval_s

        self.cpu_agents: dict[str, Any] = {}
        self.cpu_configs: dict[str, dict[str, Any]] = {}
        self.theme_id: str = themes.DEFAULT_THEME
        self.enable_banter: bool = True
        self.last_event_id: str | None = None

    def _clear_cpu_agents(self) -> None:
        self.cpu_agents.clear()
        self.cpu_configs.clear()

    def _spawn_cpu_agent(self, player_cfg: dict[str, Any], *, model_override: str | None = None) -> Any:
        pid = player_cfg["id"]
        name = player_cfg.get("name") or pid
        personality = player_cfg.get("personality") or "Office worker"
        model = normalize_model(model_override or player_cfg.get("model"))
        cfg_copy = {
            "id": pid,
            "name": name,
            "personality": personality,
            "model": model,
        }
        standing_prompt = build_standing_prompt(cfg_copy, self.theme_id, enable_banter=self.enable_banter)
        self.cpu_configs[pid] = cfg_copy
        agent_obj = self.agent_factory(standing_prompt, f"{name} ({pid})", model)
        self.cpu_agents[pid] = agent_obj
        return agent_obj

    def _spawn_all_cpus(self, state: dict[str, Any]) -> None:
        self.theme_id = engine.state_theme(state)
        self.enable_banter = bool(state.get("enable_banter", True))
        self._clear_cpu_agents()
        for p in state["players"]:
            if not p.get("is_human"):
                self._spawn_cpu_agent(p)

    def _save(self, state: dict[str, Any]) -> None:
        engine.save_game_state(state, state_path=self.state_path, human_view_path=self.human_view_path)

    def _load(self) -> dict[str, Any]:
        return engine.read_game_state(state_path=self.state_path)

    async def _await_with_timeout(self, awaitable: Awaitable[Any]) -> Any:
        if self.cpu_timeout_s is None:
            return await awaitable
        return await asyncio.wait_for(awaitable, timeout=self.cpu_timeout_s)

    async def _call_cpu_agent(
        self,
        cpu_id: str,
        view: dict[str, Any],
        retry_error: str | None = None,
    ) -> dict[str, Any]:
        schema = schema_for_phase(view["phase"], enable_banter=self.enable_banter)
        prompt = format_cpu_turn_prompt(view, retry_error=retry_error)
        agent_obj = self.cpu_agents.get(cpu_id)
        if agent_obj is None:
            state = self._load()
            p = engine.get_player(state, cpu_id)
            agent_obj = self._spawn_cpu_agent(p)

        try:
            res = await self._await_with_timeout(agent_obj(prompt, schema))
            if isinstance(res, dict):
                return res
            raise ValueError(f"Expected dict from CPU agent, got {type(res).__name__}")
        except (TimeoutError, asyncio.TimeoutError):
            cfg = self.cpu_configs.get(cpu_id, {})
            cur_model = cfg.get("model")
            self.log(f"[Referee] {cpu_id} ({cur_model}) did not respond within {self.cpu_timeout_s}s; nudging...")
            nudge_prompt = format_cpu_nudge_prompt(view)
            try:
                res = await self._await_with_timeout(agent_obj(nudge_prompt, schema))
                if isinstance(res, dict):
                    return res
                raise ValueError(f"Expected dict from CPU agent on nudge, got {type(res).__name__}")
            except Exception as exc_nudge:
                self.log(f"[Referee] {cpu_id} nudge failed: {exc_nudge}")
                if cur_model != FALLBACK_MODEL and cfg:
                    self.log(f"[Referee] Falling back {cpu_id} to {FALLBACK_MODEL}...")
                    fallback_agent = self._spawn_cpu_agent(cfg, model_override=FALLBACK_MODEL)
                    try:
                        res = await self._await_with_timeout(fallback_agent(nudge_prompt, schema))
                        if isinstance(res, dict):
                            return res
                    except Exception as exc2:
                        self.log(f"[Referee] {cpu_id} fallback ({FALLBACK_MODEL}) also failed: {exc2}")
                return build_fallback_move(view, self.theme_id, enable_banter=self.enable_banter)
        except Exception as exc:
            cfg = self.cpu_configs.get(cpu_id, {})
            cur_model = cfg.get("model")
            err_str = str(exc)
            self.log(f"[Referee] {cpu_id} ({cur_model}) error: {err_str}")
            # If the agent simply forgot to call `finish`, nudge the SAME agent once instead of downgrading its model
            if "without calling finish" in err_str.lower() or "expected dict" in err_str.lower():
                self.log(f"[Referee] Nudging same {cpu_id} ({cur_model}) to invoke finish tool...")
                finish_nudge = (
                    "You ended your turn without calling the `finish` tool. "
                    "Please invoke `finish` directly with your schema-compliant JSON move now:\n"
                    f"{json.dumps(view, ensure_ascii=False, separators=(',', ':'))}"
                )
                try:
                    res = await self._await_with_timeout(agent_obj(finish_nudge, schema))
                    if isinstance(res, dict):
                        return res
                except Exception as exc_retry:
                    self.log(f"[Referee] {cpu_id} same-agent finish retry failed: {exc_retry}")
            if cur_model != FALLBACK_MODEL and cfg:
                self.log(f"[Referee] Falling back {cpu_id} to {FALLBACK_MODEL}...")
                fallback_agent = self._spawn_cpu_agent(cfg, model_override=FALLBACK_MODEL)
                try:
                    res = await self._await_with_timeout(fallback_agent(prompt, schema))
                    if isinstance(res, dict):
                        return res
                except Exception as exc2:
                    self.log(f"[Referee] {cpu_id} fallback ({FALLBACK_MODEL}) also failed: {exc2}")
            return build_fallback_move(view, self.theme_id, enable_banter=self.enable_banter)

    async def drive_cpu_turns(self) -> dict[str, Any]:
        """Run consecutive CPU turns until human input is needed (your turn, round_over, or match_over)."""
        state = self._load()
        self.theme_id = engine.state_theme(state)
        self.enable_banter = bool(state.get("enable_banter", True))
        resp = engine._build_step_response(state)

        guard = 0
        while resp["awaiting"] == "cpu" and guard < 64:
            guard += 1
            cpu_id = resp["current_player_id"]
            view = resp["next_cpu_view"]

            move = await self._call_cpu_agent(cpu_id, view)
            move_clean = {k: v for k, v in move.items() if k not in ("analysis", "thought")}
            res = engine.apply_move(state, cpu_id, move_clean)

            if not res.get("ok"):
                err = res.get("error", "Illegal move")
                self.log(f"[Referee] {cpu_id} illegal move ({err}); retrying once.")
                move = await self._call_cpu_agent(cpu_id, view, retry_error=err)
                move_clean = {k: v for k, v in move.items() if k not in ("analysis", "thought")}
                res = engine.apply_move(state, cpu_id, move_clean)

            if not res.get("ok"):
                self.log(f"[Referee] {cpu_id} retry failed ({res.get('error')}); using deterministic fallback.")
                fallback = build_fallback_move(view, self.theme_id, enable_banter=self.enable_banter)
                res = engine.apply_move(state, cpu_id, fallback)
                if not res.get("ok"):
                    raise RuntimeError(f"Fallback move rejected for {cpu_id}: {res}")

            engine.advance_until_input(state)
            self._save(state)
            resp = engine._build_step_response(state)

        return resp

    async def handle_event(self, event: dict[str, Any], *, seed: int | None = None) -> dict[str, Any]:
        etype = event.get("type")
        payload = event.get("payload") or {}
        self.log(f"[Referee] Handling event {etype} ({event.get('event_id')})")

        if etype == "new_game":
            state = engine.create_match(payload, seed=seed)
            self.theme_id = engine.state_theme(state)
            engine.advance_until_input(state)
            self._save(state)
            self._spawn_all_cpus(state)
            return await self.drive_cpu_turns()

        if etype == "return_lobby":
            self._clear_cpu_agents()
            target_theme = payload.get("theme") or self.theme_id
            view = engine.init_lobby_view(human_view_path=self.human_view_path, theme_id=target_theme)
            return {"ok": True, "phase": view["phase"], "theme": view["theme"], "awaiting": "human"}

        if etype == "next_round":
            if not self.state_path.exists():
                return {"ok": False, "error": "No active match"}
            state = self._load()
            if state["phase"] != "round_over":
                self.log(f"[Referee] Ignoring next_round in phase '{state['phase']}'")
                return engine._build_step_response(state)
            engine.start_new_round(state)
            engine.advance_until_input(state)
            self._save(state)
            return await self.drive_cpu_turns()

        if etype == "human_move":
            if not self.state_path.exists():
                return {"ok": False, "error": "No active match"}
            state = self._load()
            res = engine.apply_move(state, "human", payload)
            if not res.get("ok"):
                self.log(f"[Referee] Rejected human_move: {res.get('error')}")
                return res
            engine.advance_until_input(state)
            self._save(state)
            return await self.drive_cpu_turns()

        self.log(f"[Referee] Unknown event type: {etype}")
        return {"ok": False, "error": f"Unknown event type: {etype}"}

    async def poll_once(self) -> dict[str, Any] | None:
        """Check inbox once and process a single new event if present."""
        event = read_inbox_event(self.inbox_path)
        if event and event["event_id"] != self.last_event_id:
            self.last_event_id = event["event_id"]
            try:
                return await self.handle_event(event)
            except Exception as exc:
                self.log(f"[Referee] Error handling {event.get('type')}: {exc}")
                return {"ok": False, "error": str(exc)}
        return None

    async def run_forever(
        self,
        *,
        process_existing: bool = False,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Continuously poll state/event_inbox.json and process UI events."""
        if not process_existing:
            existing = read_inbox_event(self.inbox_path)
            if existing:
                self.last_event_id = existing["event_id"]

        self.log(f"[Referee] Polling {self.inbox_path} (after={self.last_event_id})...")
        while stop_event is None or not stop_event.is_set():
            await self.poll_once()
            await asyncio.sleep(self.poll_interval_s)
