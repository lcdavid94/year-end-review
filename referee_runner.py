#!/usr/bin/env python3
"""
Deterministic Python Referee Orchestrator for 《年终述职》 (Year-End Review 27-card game).

Architecture:
    Browser UI <--> server.py <--> GameSession <--> referee_runner.py (engine.py + presentation.py) <--> Local PyTorch NN Agents

Key guarantees:
- Single source of truth: all rules execute exclusively in engine.py; referee_runner.py only paces/animates engine events.
- Strict privacy: published views never leak opponent hands.
- Never auto-advances round_over; control events (new_game / return_lobby) cancel running CPU chains cleanly.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from typing import Any, Awaitable, Callable

import engine
from game_session import GameSession
import presentation
import themes

SUPPORTED_MODELS = {"nn_easy", "nn_medium", "nn_hard", "rule"}

AgentCallable = Callable[[dict[str, Any], str], Awaitable[dict[str, Any]]]
AgentFactory = Callable[[str, str], AgentCallable]


def normalize_model(model: str | None) -> str:
    m = (model or "nn_easy").strip().lower()
    return m if m in SUPPORTED_MODELS else "nn_easy"


def build_fallback_move(state: dict[str, Any], player_id: str) -> dict[str, Any]:
    """Build a guaranteed-legal move directly from game state so a match can never stall."""
    phase = state.get("phase")
    legal_moves = engine.compute_legal_moves(state, player_id)

    if phase == "awaiting_rlyeh_decision":
        return {"end_round": False}

    if phase == "awaiting_tillinghast_redistribute":
        if legal_moves:
            spec = legal_moves[0]
            targets = spec.get("targets") or []
            pool = list(spec.get("pool") or [])
            assignments = {tid: pool[i] for i, tid in enumerate(targets) if i < len(pool)}
            return {"assignments": assignments}
        return {"assignments": {}}

    if not legal_moves:
        return {"card_id": "", "mode": "sane", "target": None, "guess": None}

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
    }


class RefereeController:
    """Pure-Python controller bridging GameSession, engine.py, presentation.py, and local CPU agents."""

    def __init__(
        self,
        agent_factory: AgentFactory,
        *,
        session: GameSession | None = None,
        log_fn: Callable[[str], None] = print,
        cpu_timeout_s: float | None = 10.0,
        pace_scale: float = 1.0,
    ) -> None:
        self.agent_factory = agent_factory
        self.session = session or GameSession()
        self.log = log_fn
        self.cpu_timeout_s = cpu_timeout_s
        self.pace_scale = pace_scale

        self.state: dict[str, Any] | None = None
        self.cpu_agents: dict[str, AgentCallable] = {}
        self.cpu_configs: dict[str, dict[str, Any]] = {}
        self.theme_id: str = themes.DEFAULT_THEME
        self._drive_task: asyncio.Task[Any] | None = None

    def _clear_cpu_agents(self) -> None:
        self.cpu_agents.clear()
        self.cpu_configs.clear()

    def _spawn_cpu_agent(self, player_cfg: dict[str, Any]) -> AgentCallable:
        pid = player_cfg["id"]
        name = player_cfg.get("name") or pid
        model = normalize_model(player_cfg.get("model"))
        cfg_copy = {"id": pid, "name": name, "model": model}
        self.cpu_configs[pid] = cfg_copy
        agent_obj = self.agent_factory(pid, model)
        self.cpu_agents[pid] = agent_obj
        return agent_obj

    def _spawn_all_cpus(self, state: dict[str, Any]) -> None:
        self.theme_id = engine.state_theme(state)
        self._clear_cpu_agents()
        for p in state["players"]:
            if not p.get("is_human"):
                self._spawn_cpu_agent(p)

    def _set_state(self, state: dict[str, Any] | None) -> None:
        self.state = state
        self.session.set_live_state(state)

    async def _await_with_timeout(self, awaitable: Awaitable[Any]) -> Any:
        if self.cpu_timeout_s is None:
            return await awaitable
        return await asyncio.wait_for(awaitable, timeout=self.cpu_timeout_s)

    async def _call_cpu_agent(self, state: dict[str, Any], cpu_id: str) -> dict[str, Any]:
        agent_obj = self.cpu_agents.get(cpu_id)
        if agent_obj is None:
            p = engine.get_player(state, cpu_id)
            agent_obj = self._spawn_cpu_agent(p)

        try:
            res = await self._await_with_timeout(agent_obj(copy.deepcopy(state), cpu_id))
            if isinstance(res, dict):
                return res
            raise ValueError(f"Expected dict from CPU agent, got {type(res).__name__}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log(f"[Referee] {cpu_id} error ({exc}); using deterministic fallback.")
            return build_fallback_move(state, cpu_id)

    async def _pause(self, seconds: float) -> None:
        if self.pace_scale > 0 and seconds > 0:
            await asyncio.sleep(seconds * self.pace_scale)

    def _publish_beat(
        self,
        state: dict[str, Any],
        pres: dict[str, Any] | None = None,
        *,
        commit: bool = False,
        last_error: str | None = None,
    ) -> None:
        self.session.publish(state, pres, commit=commit, last_error=last_error)

    async def _play_beats(
        self,
        beats: list[tuple[dict[str, Any], dict[str, Any], float, bool]],
    ) -> None:
        for beat_state, pres, pause_s, commit in beats:
            self._publish_beat(beat_state, pres, commit=commit)
            if pause_s > 0:
                await self._pause(pause_s)

    async def _advance_until_input_paced(self, state: dict[str, Any]) -> None:
        """Advance turn_start transitions using engine.start_turn() and animate emitted events."""
        guard = 0
        while state["phase"] == "turn_start" and guard < 16:
            guard += 1
            pre_state = copy.deepcopy(state)
            res = engine.start_turn(state)
            self.session.commit_state(state)
            beats = presentation.project_turn_start_beats(pre_state, state, res.get("events") or [])
            await self._play_beats(beats)

    async def _apply_move_paced(
        self,
        state: dict[str, Any],
        player_id: str,
        move: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate & apply a move via engine.apply_move() and animate the emitted events."""
        pre_state = copy.deepcopy(state)
        res = engine.apply_move(state, player_id, move)
        if not res.get("ok"):
            return res
        self.session.commit_state(state)

        beats = presentation.project_move_beats(pre_state, state, res.get("events") or [])
        await self._play_beats(beats)

        if state["phase"] == "turn_start":
            await self._advance_until_input_paced(state)
        return res

    async def drive_cpu_turns(self) -> dict[str, Any]:
        """Run consecutive CPU turns until human input is needed (your turn, round_over, or match_over)."""
        if self.state is None:
            return {"ok": False, "error": "No active match"}
        state = self.state
        self.theme_id = engine.state_theme(state)
        if state["phase"] == "turn_start":
            await self._advance_until_input_paced(state)
        resp = engine._build_step_response(state)

        guard = 0
        while resp["awaiting"] == "cpu" and guard < 64:
            guard += 1
            cpu_id = resp["current_player_id"]
            cpu_player = engine.get_player(state, cpu_id)

            # Show "Thinking..." before calling the model (keep live state untouched by using a preview banner)
            think_preview = copy.deepcopy(state)
            think_preview["status_banner"] = themes.t(self.theme_id, "cpu_thinking_banner", name=cpu_player["name"])
            self._publish_beat(
                think_preview,
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": cpu_id,
                    "turn_ribbon": themes.t(self.theme_id, "beat_ribbon_thinking"),
                },
            )
            t0 = time.monotonic()
            move = await self._call_cpu_agent(state, cpu_id)
            elapsed = time.monotonic() - t0
            min_think = 1.0 * self.pace_scale
            if self.pace_scale > 0 and elapsed < min_think:
                await asyncio.sleep(min_think - elapsed)

            res = await self._apply_move_paced(state, cpu_id, move)
            if not res.get("ok"):
                self.log(f"[Referee] {cpu_id} move rejected ({res.get('error')}); using deterministic fallback.")
                fallback = build_fallback_move(state, cpu_id)
                res = await self._apply_move_paced(state, cpu_id, fallback)
                if not res.get("ok"):
                    raise RuntimeError(f"Fallback move rejected for {cpu_id}: {res}")

            resp = engine._build_step_response(state)

        # Commit authoritative state whenever stopping for human input or round/match end
        if state["phase"] in (
            "awaiting_move",
            "awaiting_rlyeh_decision",
            "awaiting_tillinghast_redistribute",
            "round_over",
            "match_over",
        ):
            cur = state["players"][state["current_player_idx"]]
            if state["phase"] in ("round_over", "match_over"):
                pres: dict[str, Any] = {
                    "interactive": False,
                    "hide_result_overlay": False,
                    "active_actor_id": None,
                    "turn_ribbon": None,
                }
            else:
                pres = presentation.input_beat_pres(self.theme_id, cur)
            self._publish_beat(state, pres, commit=True)

        return resp

    async def handle_event(self, event: dict[str, Any], *, seed: int | None = None) -> dict[str, Any]:
        etype = event.get("type")
        payload = event.get("payload") or {}
        self.log(f"[Referee] Handling event {etype}")

        if etype == "new_game":
            state = engine.create_match(payload, seed=seed)
            self.theme_id = engine.state_theme(state)
            self._set_state(state)
            self.session.clear_human_move_pending()
            self._spawn_all_cpus(state)
            self._publish_beat(state, {"interactive": False, "hide_result_overlay": True}, commit=True)
            await self._advance_until_input_paced(state)
            return await self.drive_cpu_turns()

        if etype == "return_lobby":
            self._clear_cpu_agents()
            self._set_state(None)
            target_theme = payload.get("theme") or self.theme_id
            view = self.session.publish_lobby(theme_id=target_theme)
            return {"ok": True, "phase": view["phase"], "theme": view["theme"], "awaiting": "human"}

        if etype == "next_round":
            if self.state is None:
                return {"ok": False, "error": "No active match"}
            state = self.state
            if state["phase"] != "round_over":
                self.log(f"[Referee] Ignoring next_round in phase '{state['phase']}'")
                return engine._build_step_response(state)
            engine.start_new_round(state)
            self._publish_beat(state, {"interactive": False, "hide_result_overlay": True}, commit=True)
            await self._advance_until_input_paced(state)
            return await self.drive_cpu_turns()

        if etype == "human_move":
            player_id = event.get("player_id")
            if not player_id:
                self.log("[Referee] Dropping human_move without a player_id.")
                return {"ok": False, "error": "human_move requires a player_id"}
            try:
                if self.state is None:
                    self.session.publish_error("No active match", player_id)
                    return {"ok": False, "error": "No active match"}
                state = self.state
                res = await self._apply_move_paced(state, player_id, payload)
                if not res.get("ok"):
                    err = res.get("error", "Illegal move")
                    self.log(f"[Referee] Rejected human_move from {player_id}: {err}")
                    self.session.publish_error(err, player_id)
                    return res
            finally:
                self.session.clear_human_move_pending()
            return await self.drive_cpu_turns()

        self.log(f"[Referee] Unknown event type: {etype}")
        return {"ok": False, "error": f"Unknown event type: {etype}"}

    async def _cancel_drive_task(self) -> None:
        if self._drive_task is not None and not self._drive_task.done():
            self._drive_task.cancel()
            try:
                await self._drive_task
            except asyncio.CancelledError:
                pass
        self._drive_task = None

    async def _run_event_safe(self, event: dict[str, Any]) -> None:
        try:
            await self.handle_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log(f"[Referee] Error handling {event.get('type')}: {exc}")
            self.session.publish_error(str(exc))

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        ready_flag: threading.Event | None = None,
    ) -> None:
        """Event-queue loop: control events (new_game / return_lobby) cancel any running CPU sequence."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.session.attach_loop(loop, queue)
        if ready_flag is not None:
            ready_flag.set()

        self.log("[Referee] Listening on in-memory event queue...")
        try:
            while stop_event is None or not stop_event.is_set():
                get_task = asyncio.create_task(queue.get())
                wait_set: set[asyncio.Task[Any]] = {get_task}
                stop_task: asyncio.Task[Any] | None = None
                if stop_event is not None:
                    stop_task = asyncio.create_task(stop_event.wait())
                    wait_set.add(stop_task)

                try:
                    done, pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError:
                    # Cancelled from outside (e.g. the game was removed): don't orphan the waiters.
                    for p in wait_set:
                        p.cancel()
                    raise
                for p in pending:
                    p.cancel()
                    try:
                        await p
                    except asyncio.CancelledError:
                        pass

                if stop_task is not None and stop_task in done:
                    break
                if get_task not in done:
                    continue

                event = get_task.result()
                etype = event.get("type")

                if etype in ("new_game", "return_lobby"):
                    await self._cancel_drive_task()
                    if etype == "return_lobby":
                        await self._run_event_safe(event)
                    else:
                        self._drive_task = asyncio.create_task(self._run_event_safe(event))
                else:
                    if self._drive_task is not None and not self._drive_task.done():
                        self.log(f"[Referee] Ignoring '{etype}' while turn sequence is already running.")
                        if etype == "human_move":
                            # The HTTP layer already answered 200; tell the UI so it re-enables its controls.
                            self.session.publish_error(
                                "Opponents are still acting; please wait for your turn.",
                                event.get("player_id"),
                            )
                        continue
                    self._drive_task = asyncio.create_task(self._run_event_safe(event))
        finally:
            await self._cancel_drive_task()
