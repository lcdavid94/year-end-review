#!/usr/bin/env python3
"""
Leak-proof state observation encoder and masked discrete action space
for 《年终述职》 (27-card workplace deduction game).

Guarantees:
- encode_observation(state, player_id) NEVER reads other players' hidden hands.
- legal_action_mask(state, player_id) aligns 1-to-1 with engine.compute_legal_moves().
- Seat-relative rotation (0=self, 1=next, 2=opposite, 3=prev) makes the MLP seat-invariant.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import engine
import themes

CARD_IDS: list[str] = [
    "tommy_gun",
    "rlyeh",
    "stowaway_eggs",
    "investigators",
    "cultists",
    "the_fed",
    "nightgaunt",
    "the_boxer",
    "deep_one",
    "the_urchin",
    "necronomicon",
    "the_musician",
    "stowaway",
    "the_sailor",
    "randall_tillinghast",
    "the_entertainer",
    "shoggoth",
    "the_dilettante",
    "cthulhu",
]
NUM_CARDS = len(CARD_IDS)
CARD_TO_IDX: dict[str, int] = {cid: i for i, cid in enumerate(CARD_IDS)}

GUESS_VALUES: list[int] = [0, 2, 3, 4, 5, 6, 7, 8]

# Pre-compute total copies per value (including stowaway_eggs) for normalization
_CATALOG = themes.get_catalog(themes.DEFAULT_THEME)
_VALUE_MAX_COUNTS: dict[int, int] = Counter()
for _cid, _info in _CATALOG.items():
    _VALUE_MAX_COUNTS[_info["value"]] += _info["count"]

# Build fixed discrete action table:
#   ("play", card_id, mode, rel_target_or_None, guess_or_None)
#   ("rlyeh", end_round_bool)
ActionSpec = tuple[Any, ...]


def _build_action_table() -> list[ActionSpec]:
    actions: list[ActionSpec] = []
    for cid in CARD_IDS:
        info = _CATALOG[cid]
        modes = ["sane"]
        if info.get("insane_text"):
            modes.append("insane")
        for mode in modes:
            # Always include no-target slot (covers no-target cards and all-opponents-protected edge case)
            actions.append(("play", cid, mode, None, None))
            t_rule = info.get(f"needs_target_{mode}", "none")
            g_rule = info.get(f"needs_guess_{mode}", False)
            if t_rule == "none":
                continue
            rel_targets = [0, 1, 2, 3] if t_rule == "any_unprotected_or_self" else [1, 2, 3]
            if g_rule == "non_one":
                for rt in rel_targets:
                    for g in GUESS_VALUES:
                        actions.append(("play", cid, mode, rt, g))
            else:
                for rt in rel_targets:
                    actions.append(("play", cid, mode, rt, None))
    actions.append(("rlyeh", True))
    actions.append(("rlyeh", False))
    return actions


ACTION_TABLE: list[ActionSpec] = _build_action_table()
ACTION_TO_IDX: dict[ActionSpec, int] = {spec: i for i, spec in enumerate(ACTION_TABLE)}
NUM_ACTIONS: int = len(ACTION_TABLE)

# Observation vector dimension:
#   19 (my hand)
# + 4 * (8 flags/tokens + 19 discards) = 108
# + 5 (global scalars)
# + 19 (deck top card if face-up)
# + 9 (unseen_by_val)
# + 2 (phase one-hot)
# + 1 (my sanity fail prob)
# + 3 * 19 (private known card for each relative opponent) = 57
OBS_DIM: int = 19 + 4 * (8 + NUM_CARDS) + 5 + NUM_CARDS + 9 + 2 + 1 + 3 * NUM_CARDS


def _player_idx(state: dict[str, Any], player_id: str) -> int:
    for i, p in enumerate(state["players"]):
        if p["id"] == player_id:
            return i
    raise ValueError(f"Unknown player_id: {player_id}")


def _sanity_fail_prob(unseen_total: int, unseen_ow: int, draw_k: int) -> float:
    if draw_k <= 0 or unseen_total <= 0 or unseen_ow <= 0:
        return 0.0
    unseen_sane = max(0, unseen_total - unseen_ow)
    k = min(draw_k, unseen_total)
    if k > unseen_sane:
        return 1.0
    p_pass = math.comb(unseen_sane, k) / math.comb(unseen_total, k)
    return max(0.0, min(1.0, 1.0 - p_pass))


def encode_observation(state: dict[str, Any], player_id: str) -> list[float]:
    """Encode the strictly leak-proof player view into a fixed-length float vector of size OBS_DIM."""
    my_idx = _player_idx(state, player_id)
    players = state["players"]
    n_players = len(players)
    viewer = players[my_idx]
    tid = engine.state_theme(state)

    obs: list[float] = []

    # 1. My hand (19)
    my_hand_vec = [0.0] * NUM_CARDS
    for cid in viewer["hand"]:
        my_hand_vec[CARD_TO_IDX[cid]] += 1.0
    obs.extend(my_hand_vec)

    # 2. All 4 players rotated relative to my_idx (4 * 27 = 108)
    for rel in range(4):
        if rel < n_players:
            p = players[(my_idx + rel) % n_players]
            ins_cnt = engine.insane_discard_count(p)
            obs.extend(
                [
                    1.0 if p["active"] else 0.0,
                    1.0 if p["protected"] else 0.0,
                    1.0 if p["elimination_immune"] else 0.0,
                    1.0 if ins_cnt >= 1 else 0.0,
                    min(ins_cnt, 4) / 4.0,
                    min(p["sane_tokens"], 2) / 2.0,
                    min(p["insane_tokens"], 3) / 3.0,
                    1.0 if state.get("rlyeh_owner") == p["id"] else 0.0,
                ]
            )
            disc_vec = [0.0] * NUM_CARDS
            for cid in p["discards"]:
                c_idx = CARD_TO_IDX[cid]
                disc_vec[c_idx] += 1.0 / max(1, _CATALOG[cid]["count"])
            obs.extend(disc_vec)
        else:
            obs.extend([0.0] * (8 + NUM_CARDS))

    # 3. Global table scalars (5)
    obs.extend(
        [
            len(state["deck"]) / 26.0,
            1.0 if state["stowaway_eggs_available"] else 0.0,
            1.0 if state["deck_face_up"] else 0.0,
            min(state["round"], 10) / 10.0,
            min(state["turn_number"], 20) / 20.0,
        ]
    )

    # 4. Deck top card one-hot if face-up (19)
    top_vec = [0.0] * NUM_CARDS
    if state["deck_face_up"] and state["deck"]:
        top_vec[CARD_TO_IDX[state["deck"][-1]]] = 1.0
    obs.extend(top_vec)

    # 5. Unseen counts by value 0..8 (strictly from public discards + own hand) (9)
    unseen_by_val: Counter[int] = Counter()
    unseen_total = 0
    unseen_ow = 0
    for cid, info in _CATALOG.items():
        if info.get("set_aside_special") and state["stowaway_eggs_available"]:
            continue
        unseen_by_val[info["value"]] += info["count"]
        unseen_total += info["count"]
        if info["is_insane"]:
            unseen_ow += info["count"]
    for p in players:
        for cid in p["discards"]:
            info = engine.card_info(cid, tid)
            unseen_by_val[info["value"]] -= 1
            unseen_total -= 1
            if info["is_insane"]:
                unseen_ow -= 1
    for cid in viewer["hand"]:
        info = engine.card_info(cid, tid)
        unseen_by_val[info["value"]] -= 1
        unseen_total -= 1
        if info["is_insane"]:
            unseen_ow -= 1

    for v in range(9):
        obs.append(max(0, unseen_by_val[v]) / max(1, _VALUE_MAX_COUNTS[v]))

    # 6. Phase one-hot (2)
    phase = state["phase"]
    obs.append(1.0 if phase == "awaiting_move" else 0.0)
    obs.append(1.0 if phase == "awaiting_rlyeh_decision" else 0.0)

    # 7. Viewer's next Sanity Check fail probability (1)
    my_ins = engine.insane_discard_count(viewer)
    obs.append(_sanity_fail_prob(max(0, unseen_total), max(0, unseen_ow), my_ins))

    # 8. Private peek/trade memory for relative opponents 1..3 (3 * 19 = 57)
    # Extracted strictly from viewer's own private_notes (no cheating!)
    known_by_name: dict[str, str] = {}
    for note in viewer.get("private_notes", []):
        for ref in note.get("cards") or []:
            lbl = ref.get("label") or ""
            cid = ref.get("id")
            if cid in CARD_TO_IDX:
                # Match opponent name inside label (exact name or "抢自 <name>" / "换给 <name>")
                for rel in range(1, min(4, n_players)):
                    opp = players[(my_idx + rel) % n_players]
                    if opp["name"] and opp["name"] in lbl:
                        known_by_name[opp["id"]] = cid

    for rel in range(1, 4):
        opp_known = [0.0] * NUM_CARDS
        if rel < n_players:
            opp = players[(my_idx + rel) % n_players]
            k_cid = known_by_name.get(opp["id"])
            if k_cid and opp["active"] and k_cid not in opp["discards"]:
                opp_known[CARD_TO_IDX[k_cid]] = 1.0
        obs.extend(opp_known)

    assert len(obs) == OBS_DIM, f"Expected OBS_DIM={OBS_DIM}, got {len(obs)}"
    return obs


def legal_action_mask(state: dict[str, Any], player_id: str) -> list[bool]:
    """Return a boolean mask of length NUM_ACTIONS matching engine.compute_legal_moves()."""
    mask = [False] * NUM_ACTIONS
    legal = engine.compute_legal_moves(state, player_id)
    if not legal:
        return mask

    my_idx = _player_idx(state, player_id)
    players = state["players"]
    n_players = len(players)
    id_to_rel = {players[(my_idx + rel) % n_players]["id"]: rel for rel in range(n_players)}

    for m in legal:
        act = m.get("action")
        if act == "rlyeh_decision":
            idx = ACTION_TO_IDX[("rlyeh", bool(m["end_round"]))]
            mask[idx] = True
        elif act == "play_card":
            cid = m["card_id"]
            mode = m["mode"]
            targets = m.get("valid_targets") or []
            guesses = m.get("guess_options") or []
            if not targets:
                mask[ACTION_TO_IDX[("play", cid, mode, None, None)]] = True
            elif guesses:
                for tid in targets:
                    rt = id_to_rel[tid]
                    for g in guesses:
                        mask[ACTION_TO_IDX[("play", cid, mode, rt, g)]] = True
            else:
                for tid in targets:
                    rt = id_to_rel[tid]
                    mask[ACTION_TO_IDX[("play", cid, mode, rt, None)]] = True
    return mask


def action_idx_to_move(state: dict[str, Any], player_id: str, action_idx: int) -> dict[str, Any]:
    """Convert a discrete action index back into an engine.apply_move() dict."""
    spec = ACTION_TABLE[action_idx]
    if spec[0] == "rlyeh":
        return {"end_round": spec[1], "banter": ""}

    _, cid, mode, rel_target, guess = spec
    target_id = None
    if rel_target is not None:
        my_idx = _player_idx(state, player_id)
        players = state["players"]
        target_id = players[(my_idx + rel_target) % len(players)]["id"]
    return {
        "card_id": cid,
        "mode": mode,
        "target": target_id,
        "guess": guess,
        "banter": "",
    }


def choose_tillinghast_redistribution(state: dict[str, Any], player_id: str) -> dict[str, Any]:
    """Smart deterministic helper for the rare 空降 VP (Randall Tillinghast) Insane redistribution."""
    pt = state.get("pending_tillinghast") or {}
    targets = pt.get("targets") or []
    pool = list(pt.get("pool") or [])
    if not targets or not pool:
        return {"assignments": {}, "banter": ""}

    me = engine.get_player(state, player_id)
    my_ins = engine.insane_discard_count(me)

    def keep_score(cid: str) -> float:
        info = _CATALOG[cid]
        if cid == "stowaway_eggs":
            return -10.0  # Give the scapegoat away!
        if cid == "cthulhu":
            return 20.0 if my_ins >= 2 else 7.5
        if cid == "the_dilettante":
            return 8.5
        if cid == "shoggoth" and my_ins >= 1:
            return 7.8
        return float(info["value"])

    # Keep the best card for ourselves
    best_keep_idx = max(range(len(pool)), key=lambda i: keep_score(pool[i]))
    remaining = [pool[i] for i in range(len(pool)) if i != best_keep_idx]

    # Sort opponents by threat (most tokens / insane count first) and give them the worst cards
    def opp_threat(t_meta: dict[str, Any]) -> tuple[int, int]:
        p = engine.get_player(state, t_meta["player_id"])
        return (max(p["sane_tokens"] * 3, p["insane_tokens"] * 2), engine.insane_discard_count(p))

    sorted_targets = sorted(targets, key=opp_threat, reverse=True)
    # Give stowaway_eggs / lowest values to the highest threats
    remaining_sorted = sorted(remaining, key=keep_score)
    assignments = {
        t_meta["player_id"]: remaining_sorted[i]
        for i, t_meta in enumerate(sorted_targets)
    }
    return {"assignments": assignments, "banter": ""}
