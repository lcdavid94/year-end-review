#!/usr/bin/env python3
"""
Rule-based policy for 《年终述职》: the hand-written baseline bot.

It picks straight from engine.compute_legal_moves(), so it works at any table size (3-6 players), and it
only reads what its player could know: its hand, everyone's public discards and tokens, and its own
private notes (cards it has peeked at or traded for).

Used as the training opponent and yardstick (rl/env.py `heuristic_policy`, via move_to_action_idx; also
rl/calibrate_difficulty.py), and for nn_agent's self-knockout block (is_self_defeating). Not a game AI option.
"""

from __future__ import annotations

from collections import Counter
import random
from typing import Any

import engine
import themes
from rl.encoding import ACTION_TO_IDX, choose_tillinghast_redistribution

# Cards that knock their holder out when played or discarded.
_SELF_ELIMINATING = {"the_dilettante", "stowaway_eggs"}


def _value(cid: str | None, tid: str) -> int:
    return engine.card_info(cid, tid)["value"] if cid else 0


def _known_cards(state: dict[str, Any], me: dict[str, Any]) -> dict[str, str]:
    """player_id -> the card this player last saw in their hand (from my private notes), if still plausible."""
    known: dict[str, str] = {}
    for note in me.get("private_notes", []):
        for ref in note.get("cards") or []:
            pid, cid = ref.get("player_id"), ref.get("id")
            if pid and pid != me["id"] and cid:
                known[pid] = cid
    result = {}
    for pid, cid in known.items():
        p = engine.get_player(state, pid)
        if p["active"] and cid not in p["discards"]:
            result[pid] = cid
    return result


def _unseen_by_value(state: dict[str, Any], me: dict[str, Any], tid: str) -> Counter[int]:
    """How many copies of each value I haven't seen yet (public discards and my own hand count as seen)."""
    unseen: Counter[int] = Counter()
    for cid, info in themes.get_catalog(tid).items():
        if info.get("set_aside_special") and state.get("stowaway_eggs_available"):
            continue
        unseen[info["value"]] += info["count"]
    for p in state["players"]:
        for cid in p["discards"]:
            unseen[_value(cid, tid)] -= 1
    for cid in me["hand"]:
        unseen[_value(cid, tid)] -= 1
    return Counter({v: n for v, n in unseen.items() if n > 0})


def _threat(p: dict[str, Any], tid: str) -> float:
    """How close an opponent is to winning the match: tokens first, then insanity progress."""
    return max(p["sane_tokens"] * 3, p["insane_tokens"] * 2) + engine.insane_discard_count(p, tid) * 0.3


def _rlyeh_decision(me: dict[str, Any], tid: str) -> dict[str, Any]:
    return {"end_round": bool(me["hand"]) and _value(me["hand"][0], tid) >= 7}


def choose_move(state: dict[str, Any], player_id: str, rng: random.Random | None = None) -> dict[str, Any]:
    """Pick a legal move for `player_id` in the current state."""
    r = rng or random
    tid = engine.state_theme(state)
    me = engine.get_player(state, player_id)
    phase = state["phase"]

    if phase == "awaiting_rlyeh_decision":
        return _rlyeh_decision(me, tid)
    if phase == "awaiting_tillinghast_redistribute":
        return choose_tillinghast_redistribution(state, player_id)

    legal = engine.compute_legal_moves(state, player_id)
    if not legal:
        return {"card_id": "", "mode": "sane", "target": None, "guess": None}

    my_ins = engine.insane_discard_count(me, tid)
    known = _known_cards(state, me)
    unseen = _unseen_by_value(state, me, tid)
    likely_guesses = sorted(unseen, key=lambda v: (-unseen[v], -v))

    best_score = float("-inf")
    best: list[dict[str, Any]] = []

    for m in legal:
        cid, mode = m["card_id"], m["mode"]
        rest = list(me["hand"])
        if cid in rest:
            rest.remove(cid)
        kept = rest[0] if rest else None
        kept_val = _value(kept, tid)
        targets = m.get("valid_targets") or [None]
        guesses = m.get("guess_options") or [None]

        for target in targets:
            for guess in guesses:
                score = _score(cid, mode, kept, kept_val, my_ins, target, guess, player_id,
                               state, known, likely_guesses, tid)
                move = {"card_id": cid, "mode": mode, "target": target, "guess": guess}
                if score > best_score + 1e-6:
                    best_score, best = score, [move]
                elif abs(score - best_score) <= 1e-6:
                    best.append(move)

    return r.choice(best)


def _score(
    cid: str,
    mode: str,
    kept: str | None,
    kept_val: int,
    my_ins: int,
    target: str | None,
    guess: int | None,
    player_id: str,
    state: dict[str, Any],
    known: dict[str, str],
    likely_guesses: list[int],
    tid: str,
) -> float:
    # Instant wins first, self-elimination last.
    if cid == "cthulhu":
        return 100.0 if mode == "insane" and my_ins >= 2 else -100.0
    if cid == "shoggoth" and mode == "insane" and kept_val >= 5:
        return 80.0
    if cid in _SELF_ELIMINATING:
        return -100.0

    targets_self = target == player_id
    if targets_self and cid in ("the_musician", "stowaway") and kept in ("the_dilettante", "cthulhu"):
        return -95.0  # would discard my own losing card

    score = 0.0
    if mode == "insane":
        score += 6.0
    # Keep the higher card for the showdown.
    score += (8 - _value(cid, tid)) * 0.6

    target_p = engine.get_player(state, target) if target and not targets_self else None
    target_known = known.get(target) if target_p else None
    if target_p:
        score += _threat(target_p, tid) * 0.8

    if guess is not None:
        if target_known is not None:
            score += 30.0 if _value(target_known, tid) == guess else -5.0
        elif likely_guesses:
            # Favour the values with the most unseen copies.
            rank = likely_guesses.index(guess) if guess in likely_guesses else len(likely_guesses)
            score += max(0.0, 3.0 - rank * 0.6)
        else:
            score -= 1.0

    if cid in ("the_boxer", "deep_one") and mode == "sane" and target_p:
        if target_known is not None:
            score += 25.0 if kept_val > _value(target_known, tid) else -25.0
        else:
            score += (kept_val - 4) * 2.0

    if cid == "deep_one" and mode == "insane" and target_p:
        score += 20.0  # knocks out a sane player outright

    if cid in ("the_sailor", "randall_tillinghast") and mode == "sane" and target_p:
        # Swap only when it's likely to help: trade a low card for a known higher one.
        if target_known is not None:
            score += (_value(target_known, tid) - kept_val) * 2.0
        else:
            score -= 1.5

    if cid in ("the_musician", "stowaway") and mode == "sane" and target_p and target_known in ("the_dilettante", "cthulhu"):
        score += 30.0  # forcing that discard knocks them out

    if cid in ("the_fed", "nightgaunt") and target_p and target_known is not None:
        score -= 2.0  # already know their card

    if targets_self:
        score -= 2.5
    return score


def is_self_defeating(state: dict[str, Any], player_id: str, move: dict[str, Any]) -> bool:
    """True if `move` knocks its own player out (the same cases `_score` rates -95/-100):
    playing 老板的亲戚 or 锅, playing 辞职信 without the insane win, or making yourself discard one of those
    by targeting yourself with 产品经理 / 抢功劳的同事. Never true while the player can't be knocked out
    (after playing 老板的把柄 insane), since every knockout goes through engine.eliminate_player's check."""
    cid = move.get("card_id")
    if not cid:
        return False  # R'lyeh decisions and the like
    me = engine.get_player(state, player_id)
    if me.get("elimination_immune"):
        return False
    if cid == "cthulhu":
        return not (move.get("mode") == "insane" and engine.insane_discard_count(me, engine.state_theme(state)) >= 2)
    if cid in _SELF_ELIMINATING:
        return True
    if move.get("target") == player_id and cid in ("the_musician", "stowaway"):
        rest = list(me["hand"])
        if cid in rest:
            rest.remove(cid)
        return bool(rest) and rest[0] in ("the_dilettante", "cthulhu")
    return False


def move_to_action_idx(state: dict[str, Any], player_id: str, move: dict[str, Any]) -> int | None:
    """Convert an engine move into its index in rl.encoding.ACTION_TABLE (None if the table can't express it,
    e.g. a target more seats away than the table covers)."""
    if "end_round" in move:
        return ACTION_TO_IDX.get(("rlyeh", bool(move["end_round"])))
    rel_target = None
    if move.get("target") is not None:
        players = state["players"]
        my_idx = next(i for i, p in enumerate(players) if p["id"] == player_id)
        target_idx = next(i for i, p in enumerate(players) if p["id"] == move["target"])
        rel_target = (target_idx - my_idx) % len(players)
    return ACTION_TO_IDX.get(("play", move["card_id"], move["mode"], rel_target, move.get("guess")))
