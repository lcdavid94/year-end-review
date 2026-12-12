#!/usr/bin/env python3
"""
Fast in-memory RL environment wrapping engine.py (zero disk I/O during training)
plus random-legal and heuristic opponent baselines for benchmarking.
"""

from __future__ import annotations

import random
from typing import Any, Callable

import engine
from rl import rule_policy
from rl.encoding import (
    TABLE_SIZES,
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
    """Hand-crafted baseline bot (rl/rule_policy.py) as an action index, for training and evaluation."""
    legal_indices = [i for i, ok in enumerate(mask) if ok]
    if len(legal_indices) == 1:
        return legal_indices[0]
    move = rule_policy.choose_move(state, player_id, rng)
    idx = rule_policy.move_to_action_idx(state, player_id, move)
    if idx is None or not mask[idx]:
        return (rng or random).choice(legal_indices)  # the action table can't express this move
    return idx


class YearEndReviewEnv:
    """
    In-memory multi-round match environment for self-play PPO training.

    Each match picks a table size from `table_sizes` (weighted by `size_weights`, uniform by default) and, with
    `random_seating`, a shuffled seat order and a random first player, so a model practises every table size
    and position. Seats are "p1".."pN" (`player_ids`, set on every reset).

    All seats share the same engine state; at each decision point for `current_player_id`:
    - `awaiting_tillinghast_redistribute` is resolved automatically via choose_tillinghast_redistribution().
    - `round_over` automatically starts the next round until `match_over`.
    - Tracks per-player rewards across rounds and final match outcome.
    """

    def __init__(
        self,
        *,
        seed: int | None = None,
        table_sizes: tuple[int, ...] = TABLE_SIZES,
        size_weights: tuple[float, ...] | None = None,
        random_seating: bool = True,
    ) -> None:
        if not table_sizes or any(n not in TABLE_SIZES for n in table_sizes):
            raise ValueError(f"table_sizes must be drawn from {TABLE_SIZES}, got {table_sizes}")
        if size_weights is not None and len(size_weights) != len(table_sizes):
            raise ValueError("size_weights needs one weight per table size")
        self.rng = random.Random(seed)
        self.table_sizes = tuple(table_sizes)
        self.size_weights = tuple(size_weights) if size_weights is not None else None
        self.random_seating = random_seating
        self.state: dict[str, Any] = {}
        self.player_ids: list[str] = []

    def reset(self, *, seed: int | None = None, table_size: int | None = None) -> dict[str, Any]:
        """Start a new match. `table_size` overrides the random pick (e.g. for per-size evaluation)."""
        s = seed if seed is not None else self.rng.randint(0, 10**9)
        # Its own random stream: drawing from random.Random(s) would share the start of the deck shuffle's
        # stream (create_match seeds the deck with the same s), tying the dealt cards to the table size.
        pick = random.Random(f"table-size:{s}")
        n = table_size or pick.choices(self.table_sizes, weights=self.size_weights)[0]
        seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": "rl"} for i in range(1, n + 1)]
        self.state = engine.create_match(
            {"theme": "zh", "seats": seats, "shuffle_seats": self.random_seating, "random_start": self.random_seating},
            seed=s,
        )
        self.player_ids = [seat["id"] for seat in seats]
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
