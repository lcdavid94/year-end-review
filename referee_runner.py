#!/usr/bin/env python3
"""
Deterministic Python Referee Orchestrator for 《年终述职》 (Year-End Review 27-card game).

Architecture:
    Browser UI <--> server.py <--> referee_runner.py (engine.py) <--> Local PyTorch NN Agents

Key guarantees:
- Backend-driven step-by-step beat pacing for every turn.
- Strict privacy: human_view.json never leaks opponent hands.
- Never auto-advances round_over; stays alive after match_over for new_game / return_lobby.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from typing import Any, Awaitable, Callable

import engine
from game_session import GameSession
import themes

SUPPORTED_MODELS = {"nn_easy", "nn_medium", "nn_hard"}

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
    """Pure-Python controller bridging GameSession, engine.py, and local CPU agents."""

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
        presentation: dict[str, Any] | None = None,
        *,
        commit: bool = False,
        last_error: str | None = None,
    ) -> None:
        """Publish a leak-proof human view snapshot to the in-memory GameSession."""
        self.session.publish(state, presentation, commit=commit, last_error=last_error)

    async def _advance_until_input_paced(self, state: dict[str, Any]) -> None:
        """
        Step-by-step backend-driven turn start:
        1. Player becomes active (1.4s)
        2. R'lyeh pre-check if applicable
        3. Sanity Check warning (2.0s) -> reveal card by card (1.8s each) -> fail elimination (2.6s) or pass (1.4s)
        4. Draw card (1.2s)
        """
        tid = engine.state_theme(state)
        guard = 0
        while state["phase"] == "turn_start" and guard < 16:
            guard += 1
            if engine.check_round_end(state):
                self._publish_beat(state, {"interactive": False, "hide_result_overlay": False}, commit=True)
                return

            player = state["players"][state["current_player_idx"]]
            if not player["active"]:
                state["current_player_idx"] = engine.next_active_idx(state, state["current_player_idx"])
                player = state["players"][state["current_player_idx"]]

            state["turn_number"] += 1
            player["protected"] = False
            player["last_banter"] = ""

            # Beat 1: Player becomes active
            state["status_banner"] = (
                "轮到你了，准备行动..." if player["is_human"] else f"轮到 {player['name']}..."
            )
            self._publish_beat(
                state,
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "turn_ribbon": "★ 轮到你了" if player["is_human"] else "★ 行动中",
                    "spotlight": {
                        "tag": "回合开始",
                        "text": f"轮到 {player['name']} 行动",
                        "card": None,
                    },
                },
                commit=True,
            )
            await self._pause(1.3)

            # R'lyeh Insane pre-Sanity-Check decision
            if state["rlyeh_owner"] == player["id"]:
                state["phase"] = "awaiting_rlyeh_decision"
                state["status_banner"] = themes.t(tid, "rlyeh_prompt_banner", name=player["name"])
                self._publish_beat(
                    state,
                    {
                        "interactive": bool(player["is_human"]),
                        "hide_result_overlay": False,
                        "turn_ribbon": "★ 轮到你了" if player["is_human"] else "💭 思考中...",
                    },
                    commit=True,
                )
                return

            # Beat 2: Sanity Check (if Insane)
            n_insane = engine.insane_discard_count(player)
            if n_insane > 0:
                stop_on_insane = state.get("sanity_check_stop_on_insane", True)
                state["status_banner"] = f"🧠 {player['name']} 半夜醒来先看工作群（需翻 {n_insane} 张）..."
                self._publish_beat(
                    state,
                    {
                        "interactive": False,
                        "hide_result_overlay": True,
                        "sanity_check_id": player["id"],
                        "turn_ribbon": "🧠 半夜看群",
                        "spotlight": {
                            "tag": f"🧠 半夜看工作群 —— {player['name']}",
                            "text": f"{player['name']} 已卷疯（{n_insane} 张内卷卡）—— 准备查看工作群...",
                            "card": None,
                        },
                    },
                )
                await self._pause(2.0)

                flipped: list[str] = []
                revealed_other_world = False
                for idx_flip in range(n_insane):
                    if not state["deck"]:
                        break
                    c = state["deck"].pop()
                    player["discards"].append(c)
                    flipped.append(c)
                    c_info = engine.card_info(c, tid)
                    is_ow = bool(c_info["is_insane"])
                    if is_ow:
                        revealed_other_world = True

                    if is_ow and not player["elimination_immune"]:
                        state["status_banner"] = f"💥 {player['name']} 翻到 {c_info['name']} ({c_info['value']}) —— 半夜看群崩溃！"
                        self._publish_beat(
                            state,
                            {
                                "interactive": False,
                                "hide_result_overlay": True,
                                "sanity_check_id": player["id"],
                                "turn_ribbon": "🧠 半夜看群",
                                "spotlight": {
                                    "tag": f"💀 崩溃出局 —— {player['name']}",
                                    "text": f"{player['name']} 翻到了 {c_info['name']} ({c_info['value']}) —— 内卷卡！半夜看群崩溃！",
                                    "card": c_info,
                                    "is_elim": True,
                                },
                            },
                        )
                        await self._pause(2.0)
                        if stop_on_insane:
                            break
                    else:
                        tag_suffix = "（内卷卡，但有老板把柄免疫！）" if is_ow else "普通卡，继续！"
                        self._publish_beat(
                            state,
                            {
                                "interactive": False,
                                "hide_result_overlay": True,
                                "sanity_check_id": player["id"],
                                "turn_ribbon": "🧠 半夜看群",
                                "spotlight": {
                                    "tag": f"🧠 半夜看工作群 ({idx_flip + 1}/{n_insane}) —— {player['name']}",
                                    "text": f"{player['name']} 翻出 {c_info['name']} ({c_info['value']}) —— {tag_suffix}",
                                    "card": c_info,
                                },
                            },
                        )
                        await self._pause(1.8)

                flipped_str = (
                    ", ".join(f"{engine.card_info(c, tid)['name']} ({engine.card_info(c, tid)['value']})" for c in flipped)
                    or themes.t(tid, "sanity_empty_cards")
                )
                plural = "" if n_insane == 1 else "s"
                if revealed_other_world and not player["elimination_immune"]:
                    engine.add_log(
                        state,
                        themes.t(tid, "sanity_fail_log", name=player["name"], needed=n_insane, plural=plural, drawn=flipped_str),
                        kind="sanity_fail",
                        actor=player["id"],
                    )
                    engine.eliminate_player(state, player, themes.t(tid, "reason_failed_sanity"))
                    self._publish_beat(
                        state,
                        {
                            "interactive": False,
                            "hide_result_overlay": True,
                            "sanity_check_id": None,
                        },
                        commit=True,
                    )
                    await self._pause(2.6)
                    if engine.check_round_end(state):
                        self._publish_beat(
                            state,
                            {"interactive": False, "hide_result_overlay": False},
                            commit=True,
                        )
                        return
                    state["current_player_idx"] = engine.next_active_idx(state, state["current_player_idx"])
                    state["phase"] = "turn_start"
                    next_p = state["players"][state["current_player_idx"]]
                    state["status_banner"] = themes.t(tid, "sanity_fail_banner", name=player["name"], next_name=next_p["name"])
                    self._publish_beat(state, {"interactive": False, "hide_result_overlay": True}, commit=True)
                    continue
                elif revealed_other_world and player["elimination_immune"]:
                    engine.add_log(
                        state,
                        themes.t(tid, "sanity_immune_log", name=player["name"], needed=n_insane, drawn=flipped_str),
                        kind="sanity_pass",
                        actor=player["id"],
                    )
                    self._publish_beat(state, {"interactive": False, "hide_result_overlay": True}, commit=True)
                    await self._pause(1.5)
                else:
                    engine.add_log(
                        state,
                        themes.t(tid, "sanity_pass_log", name=player["name"], needed=n_insane, plural=plural, drawn=flipped_str),
                        kind="sanity_pass",
                        actor=player["id"],
                    )
                    self._publish_beat(state, {"interactive": False, "hide_result_overlay": True}, commit=True)
                    await self._pause(1.4)

            # Deck empty after Sanity Check -> showdown
            if not state["deck"]:
                engine.resolve_round_end(state, themes.t(tid, "reason_deck_after_sanity"))
                self._publish_beat(state, {"interactive": False, "hide_result_overlay": False}, commit=True)
                return

            # Beat 3: Draw card
            drawn = state["deck"].pop()
            player["hand"].append(drawn)
            state["phase"] = "awaiting_move"
            if player["is_human"]:
                state["status_banner"] = themes.t(tid, "your_turn_banner")
                self._publish_beat(
                    state,
                    {
                        "interactive": True,
                        "hide_result_overlay": False,
                        "turn_ribbon": "★ 轮到你了",
                    },
                    commit=True,
                )
            else:
                state["status_banner"] = f"{player['name']} 摸了一张牌..."
                self._publish_beat(
                    state,
                    {
                        "interactive": False,
                        "hide_result_overlay": True,
                        "turn_ribbon": "★ 行动中",
                        "spotlight": {
                            "tag": "摸牌",
                            "text": f"{player['name']} 摸了一张牌",
                            "card": None,
                        },
                    },
                    commit=True,
                )
                await self._pause(1.2)
            return

    def _build_ask_dialogs(
        self,
        actor_id: str,
        card_id: str,
        mode: str,
        guess: int | None,
    ) -> dict[str, dict[str, str]] | None:
        if card_id in ("investigators", "cultists"):
            if card_id == "cultists" and mode == "insane":
                txt = f"💬 你手里是 1 点或者 {guess} 点吗？" if guess is not None else "💬 你手里是 1 点吗？"
            else:
                txt = f"💬 你手里是 {guess} 点吗？" if guess is not None else "💬 猜猜你的手牌..."
            return {actor_id: {"kind": "ask", "text": txt}}
        if card_id in ("the_fed", "nightgaunt"):
            return {actor_id: {"kind": "ask", "text": "💬 让我看看你的电脑屏幕…"}}
        if card_id == "deep_one" and mode == "insane":
            return {actor_id: {"kind": "ask", "text": "💬 还在准点下班？卷出局吧！"}}
        if card_id in ("the_boxer", "deep_one"):
            return {actor_id: {"kind": "ask", "text": "💬 来做个绩效面谈，比比点数！"}}
        return None

    def _build_resolution_dialogs(
        self,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
        actor_id: str,
        target_id: str | None,
        card_id: str,
        mode: str,
    ) -> dict[str, dict[str, str]] | None:
        if not target_id:
            return None
        tid = engine.state_theme(post_state)
        pre_target = engine.get_player(pre_state, target_id)
        post_target = engine.get_player(post_state, target_id)
        pre_actor = engine.get_player(pre_state, actor_id)
        post_actor = engine.get_player(post_state, actor_id)

        if card_id in ("investigators", "cultists"):
            target_out = pre_target["active"] and not post_target["active"]
            target_immune_hit = pre_target["elimination_immune"] and any(
                "安然无恙" in e["text"] or "immunity" in e["text"].lower()
                for e in post_state["public_log"][len(pre_state["public_log"]) :]
            )
            if target_immune_hit:
                return {target_id: {"kind": "secret", "text": "✦ 有把柄免疫！"}}
            return {
                target_id: {"kind": "yes", "text": "💥 猜中了！"}
                if target_out
                else {"kind": "no", "text": "💨 没猜中！"}
            }

        if card_id in ("the_fed", "nightgaunt"):
            if actor_id == "human" and pre_target["hand"]:
                rc = engine.card_info(pre_target["hand"][0], tid)
                tag = "内卷卡" if rc["is_insane"] else "普通卡"
                return {
                    target_id: {
                        "kind": "card-other_world" if rc["is_insane"] else "card-arkham",
                        "text": f"🃏 {rc['value']}: {rc['name']} ({tag})",
                    }
                }
            return {target_id: {"kind": "secret", "text": "👀 已被偷看！"}}

        if card_id == "deep_one" and mode == "insane":
            if pre_target["active"] and not post_target["active"]:
                return {target_id: {"kind": "yes", "text": "💥 被卷出局！"}}
            return None

        if card_id in ("the_boxer", "deep_one"):
            if actor_id == "human" or target_id == "human":
                opp_id = target_id if actor_id == "human" else actor_id
                pre_opp = engine.get_player(pre_state, opp_id)
                if pre_opp["hand"]:
                    rc = engine.card_info(pre_opp["hand"][0], tid)
                    tag = "内卷卡" if rc["is_insane"] else "普通卡"
                    return {
                        opp_id: {
                            "kind": "card-other_world" if rc["is_insane"] else "card-arkham",
                            "text": f"🃏 {rc['value']}: {rc['name']} ({tag})",
                        }
                    }
            target_lost = pre_target["active"] and not post_target["active"]
            actor_lost = pre_actor["active"] and not post_actor["active"]
            if target_lost and post_target["discards"]:
                rc = engine.card_info(post_target["discards"][-1], tid)
                return {
                    target_id: {
                        "kind": "card-other_world" if rc["is_insane"] else "card-arkham",
                        "text": f"🃏 {rc['value']}: {rc['name']} (出局)",
                    }
                }
            if actor_lost and post_actor["discards"]:
                rc = engine.card_info(post_actor["discards"][-1], tid)
                return {
                    actor_id: {
                        "kind": "card-other_world" if rc["is_insane"] else "card-arkham",
                        "text": f"🃏 {rc['value']}: {rc['name']} (出局)",
                    }
                }
            return {target_id: {"kind": "secret", "text": "🤝 平局！"}}

        return None

    async def _apply_move_paced(
        self,
        state: dict[str, Any],
        player_id: str,
        move: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate & apply a move with clean visual beats: Play -> Target -> Resolve -> Next."""
        if state["phase"] != "awaiting_move":
            res = engine.apply_move(state, player_id, move)
            if not res.get("ok"):
                return res
            is_end = state["phase"] in ("round_over", "match_over")
            self._publish_beat(
                state,
                {"interactive": False, "hide_result_overlay": False},
                commit=True,
            )
            if not is_end:
                await self._pause(1.8)
                await self._advance_until_input_paced(state)
            return res

        # Pre-validate on a clone so illegal moves never publish bogus beats
        check_state = copy.deepcopy(state)
        check_res = engine.apply_move(check_state, player_id, move)
        if not check_res.get("ok"):
            return check_res

        tid = engine.state_theme(state)
        card_id = move["card_id"]
        mode = move.get("mode", "sane")
        target_id = move.get("target")
        guess = move.get("guess")

        legal = engine.compute_legal_moves(state, player_id)
        matched = [m for m in legal if m["card_id"] == card_id and m["mode"] == mode]
        if matched and not matched[0]["valid_targets"]:
            target_id = None

        c_info = engine.card_info(card_id, tid)
        actor = engine.get_player(state, player_id)

        # Beat 5: Card Played (card moves from hand to discard; target NOT highlighted yet)
        play_preview = copy.deepcopy(state)
        p_actor = engine.get_player(play_preview, player_id)
        p_actor["hand"].remove(card_id)
        p_actor["discards"].append(card_id)
        play_line = f"{actor['name']} 打出 {c_info['name']} ({c_info['value']})"
        play_preview["status_banner"] = f"{play_line}..."
        self._publish_beat(
            play_preview,
            {
                "interactive": False,
                "hide_result_overlay": True,
                "active_actor_id": player_id,
                "target_highlight_id": None,
                "turn_ribbon": "★ 行动中",
                "spotlight": {"tag": "打出卡牌", "text": f"{play_line}...", "card": c_info},
            },
        )
        await self._pause(1.6)

        # Beat 6: Target Highlighted + Ask Dialog Bubble (if targeted)
        if target_id:
            target_player = engine.get_player(state, target_id)
            ask_dialogs = self._build_ask_dialogs(player_id, card_id, mode, guess)
            target_line = f"{actor['name']} 对 {target_player['name']} 打出 {c_info['name']} ({c_info['value']})..."
            play_preview["status_banner"] = target_line
            self._publish_beat(
                play_preview,
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": player_id,
                    "target_highlight_id": target_id,
                    "turn_ribbon": "★ 行动中",
                    "seat_dialogs": ask_dialogs,
                    "spotlight": {
                        "tag": f"{actor['name']} → {target_player['name']}",
                        "text": target_line,
                        "card": c_info,
                    },
                },
            )
            await self._pause(2.0)

        # Beat 7: Resolution (apply real engine state)
        pre_state = copy.deepcopy(state)
        pre_log_len = len(state["public_log"])
        res = engine.apply_move(state, player_id, move)
        new_logs = state["public_log"][pre_log_len:]
        had_elim = any(e["kind"] == "elimination" for e in new_logs)
        is_end = state["phase"] in ("round_over", "match_over")
        res_dialogs = self._build_resolution_dialogs(pre_state, state, player_id, target_id, card_id, mode)

        # Show resolution beat BEFORE revealing Round Over tokens/overlay or next player!
        res_preview = copy.deepcopy(state)
        if is_end:
            for p_cur in res_preview["players"]:
                p_pre = engine.get_player(pre_state, p_cur["id"])
                p_cur["sane_tokens"] = p_pre["sane_tokens"]
                p_cur["insane_tokens"] = p_pre["insane_tokens"]
        # Pick the primary resolution log entry for spotlight
        res_log = next((e for e in reversed(new_logs) if e["kind"] in ("elimination", "action")), None)
        res_text = res_log["text"] if res_log else play_line
        swap_pair = (
            [player_id, target_id]
            if card_id in ("the_sailor", "randall_tillinghast") and mode == "sane" and target_id and target_id != player_id
            else None
        )
        deck_to_discard_target = (
            target_id
            if (card_id == "tommy_gun" or (card_id == "rlyeh" and mode == "sane")) and target_id
            else None
        )
        forced_redraw_target = None
        redraw_from_aside = False
        if (card_id == "the_musician" or (card_id == "stowaway" and mode == "sane")) and target_id:
            t_post = engine.get_player(state, target_id)
            if t_post["active"] and len(t_post["hand"]) >= 1:
                forced_redraw_target = target_id
                redraw_from_aside = len(state["deck"]) == len(pre_state["deck"])

        self._publish_beat(
            res_preview,
            {
                "interactive": False,
                "hide_result_overlay": True,
                "active_actor_id": player_id,
                "target_highlight_id": target_id,
                "turn_ribbon": "★ 行动中",
                "seat_dialogs": res_dialogs,
                "swap_pair": swap_pair,
                "deck_to_discard_target": deck_to_discard_target,
                "forced_redraw_target": forced_redraw_target,
                "redraw_from_aside": redraw_from_aside,
                "spotlight": {
                    "tag": "出局！" if had_elim else "结算结果",
                    "text": res_text,
                    "card": c_info,
                    "is_elim": had_elim,
                },
            },
            commit=False,
        )
        # Beat 7 resolution preview (do NOT overwrite committed_state with preview!)
        await self._pause(2.8 if had_elim else 2.0)

        if is_end:
            self._publish_beat(
                state,
                {"interactive": False, "hide_result_overlay": False},
                commit=True,
            )
            return res

        if res.get("extra_turn") or res.get("needs_followup"):
            cur = state["players"][state["current_player_idx"]]
            self._publish_beat(
                state,
                {
                    "interactive": bool(cur["is_human"]),
                    "hide_result_overlay": False,
                    "turn_ribbon": "★ 轮到你了" if cur["is_human"] else "★ 行动中",
                },
                commit=True,
            )
            return res

        # Beat 8: Advance to next player!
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

            # Beat 4: Show "Thinking..." BEFORE calling the model!
            state["status_banner"] = themes.t(self.theme_id, "cpu_thinking_banner", name=cpu_player["name"])
            self._publish_beat(
                state,
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": cpu_id,
                    "turn_ribbon": "💭 思考中...",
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

        # Ensure authoritative state is committed whenever we stop waiting for human input
        if state["phase"] in (
            "awaiting_move",
            "awaiting_rlyeh_decision",
            "awaiting_tillinghast_redistribute",
            "round_over",
            "match_over",
        ):
            cur = state["players"][state["current_player_idx"]]
            is_end = state["phase"] in ("round_over", "match_over")
            self._publish_beat(
                state,
                {
                    "interactive": bool(cur["is_human"]) and not is_end,
                    "hide_result_overlay": False,
                    "turn_ribbon": "★ 轮到你了" if (cur["is_human"] and not is_end) else None,
                },
                commit=True,
            )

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
            try:
                if self.state is None:
                    self.session.publish_error("No active match")
                    return {"ok": False, "error": "No active match"}
                state = self.state
                res = await self._apply_move_paced(state, "human", payload)
                if not res.get("ok"):
                    err = res.get("error", "Illegal move")
                    self.log(f"[Referee] Rejected human_move: {err}")
                    self.session.publish_error(err)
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

                done, pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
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
                            self.session.publish_error("Opponents are still acting; please wait for your turn.")
                        continue
                    self._drive_task = asyncio.create_task(self._run_event_safe(event))
        finally:
            await self._cancel_drive_task()
