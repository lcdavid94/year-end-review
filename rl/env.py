#!/usr/bin/env python3
"""
Fast in-memory RL environment wrapping engine.py (zero disk I/O during training)
plus random-legal and heuristic opponent baselines for benchmarking.
"""

from __future__ import annotations

import random
from typing import Any, Callable

import engine
from rl.encoding import (
    ACTION_TABLE,
    ACTION_TO_IDX,
    NUM_ACTIONS,
    action_idx_to_move,
    choose_tillinghast_redistribution,
    encode_observation,
    legal_action_mask,
)

# PolicyFn(obs, mask, state, player_id) -> action_idx
PolicyFn = Callable[[list[float], list[bool], dict[str, Any], str], int]


def random_legal_policy(
    _obs: list[float],
    mask: list[bool],
    _state: dict[str, Any],
    _player_id: str,
    rng: random.Random | None = None,
) -> int:
    legal_indices = [i for i, ok in enumerate(mask) if ok]
    r = rng or random
    return r.choice(legal_indices)


def heuristic_policy(
    _obs: list[float],
    mask: list[bool],
    state: dict[str, Any],
    player_id: str,
    rng: random.Random | None = None,
) -> int:
    """Strong hand-crafted baseline bot (avoids self-elim, uses shoggoth/cthulhu wins, snipes high threats)."""
    legal_indices = [i for i, ok in enumerate(mask) if ok]
    if len(legal_indices) == 1:
        return legal_indices[0]

    me = engine.get_player(state, player_id)
    my_ins = engine.insane_discard_count(me)
    hand = list(me["hand"])

    # R'lyeh decision: end round if holding 7 or 8
    if state["phase"] == "awaiting_rlyeh_decision":
        my_val = engine.card_info(hand[0])["value"] if hand else 0
        want_end = my_val >= 7
        idx = ACTION_TO_IDX[("rlyeh", want_end)]
        return idx if mask[idx] else legal_indices[0]

    best_score = -1e9
    best_actions: list[int] = []

    for idx in legal_indices:
        spec = ACTION_TABLE[idx]
        if spec[0] != "play":
            continue
        _, cid, mode, rel_target, guess = spec
        other_cards = list(hand)
        if cid in other_cards:
            other_cards.remove(cid)
        rem_id = other_cards[0] if other_cards else None
        rem_val = engine.card_info(rem_id)["value"] if rem_id else 0

        score = 0.0
        # Instant win plays
        if cid == "cthulhu" and mode == "insane" and my_ins >= 2:
            score += 100.0
        elif cid == "shoggoth" and mode == "insane" and rem_val >= 5:
            score += 80.0
        # Avoid self-elimination
        elif cid in ("the_dilettante", "stowaway_eggs"):
            score -= 100.0
        elif cid == "cthulhu":
            score -= 100.0
        elif cid in ("the_musician", "stowaway") and mode == "sane" and rel_target == 0 and rem_id in ("the_dilettante", "cthulhu"):
            score -= 95.0
        else:
            # Prefer insane effects when available
            if mode == "insane":
                score += 6.0
            # Prefer playing lower value cards to keep higher card in hand
            score += (8 - engine.card_info(cid)["value"]) * 0.6
            # Card 3 compare: only compare when holding >= 5
            if cid in ("the_boxer", "deep_one") and mode == "sane":
                score += (rem_val - 4) * 2.0
            # Card 1 guesses: prefer guessing higher/common values (5, 4, 3, 2, 6, 8)
            if guess is not None:
                if guess in (2, 3, 4, 5):
                    score += 1.5
                elif guess in (6, 8):
                    score += 1.0
            # Prefer targeting opponents (not self) when possible
            if rel_target == 0:
                score -= 2.5

        if score > best_score + 1e-6:
            best_score = score
            best_actions = [idx]
        elif abs(score - best_score) <= 1e-6:
            best_actions.append(idx)

    r = rng or random
    return r.choice(best_actions) if best_actions else legal_indices[0]


class YearEndReviewEnv:
    """
    In-memory multi-round match environment for self-play PPO training.

    All 4 seats share the same engine state; at each decision point for `current_player_id`:
    - `awaiting_tillinghast_redistribute` is resolved automatically via choose_tillinghast_redistribution().
    - `round_over` automatically starts the next round until `match_over`.
    - Tracks per-player rewards across rounds and final match outcome.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.state: dict[str, Any] = {}
        self.player_ids: list[str] = ["human", "cpu-1", "cpu-2", "cpu-3"]

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        s = seed if seed is not None else self.rng.randint(0, 10**9)
        self.state = engine.create_match({"theme": "zh", "enable_banter": False}, seed=s)
        self._advance_auto()
        return self.state

    def _advance_auto(self) -> tuple[bool, dict[str, float]]:
        """Advance turn_start, rare tillinghast redistributions, and round_over transitions.
        Returns (match_done, round_rewards_by_player_id).
        """
        rewards = {pid: 0.0 for pid in self.player_ids}
        guard = 0
        while guard < 64:
            guard += 1
            phase = self.state["phase"]
            if phase == "turn_start":
                engine.advance_until_input(self.state)
                continue
            if phase == "awaiting_tillinghast_redistribute":
                cur_id = self.state["players"][self.state["current_player_idx"]]["id"]
                mv = choose_tillinghast_redistribution(self.state, cur_id)
                engine.apply_move(self.state, cur_id, mv)
                engine.advance_until_input(self.state)
                continue
            if phase == "round_over":
                rr = self.state.get("round_result") or {}
                winners = set(rr.get("winner_ids") or [])
                for p in self.state["players"]:
                    if p["id"] in winners:
                        rewards[p["id"]] += 0.3
                    elif not p["active"]:
                        rewards[p["id"]] -= 0.08
                engine.start_new_round(self.state, seed=self.rng.randint(0, 10**9))
                engine.advance_until_input(self.state)
                continue
            if phase == "match_over":
                mw = set((self.state.get("match_winner") or {}).get("ids") or [])
                for pid in self.player_ids:
                    rewards[pid] += 1.0 if pid in mw else -1.0
                return True, rewards
            # Waiting for awaiting_move or awaiting_rlyeh_decision
            return False, rewards
        return True, rewards

    def current_player_id(self) -> str:
        return self.state["players"][self.state["current_player_idx"]]["id"]

    def observe(self, player_id: str | None = None) -> tuple[list[float], list[bool]]:
        pid = player_id or self.current_player_id()
        return encode_observation(self.state, pid), legal_action_mask(self.state, pid)

    def step(self, action_idx: int) -> tuple[bool, dict[str, float]]:
        """Apply action_idx for current_player_id and advance to next decision or match_over."""
        pid = self.current_player_id()
        mv = action_idx_to_move(self.state, pid, action_idx)
        res = engine.apply_move(self.state, pid, mv)
        if not res.get("ok"):
            raise RuntimeError(f"Illegal action {action_idx} ({mv}) for {pid}: {res}")
        return self._advance_auto()
