#!/usr/bin/env python3
"""
Deterministic Game Engine for 《年终述职》 (Year-End Review 27-card workplace game).

Owns hidden state in state/game_state.json and writes strict human-safe projections
to state/human_view.json so CPU hands are never exposed to the browser UI.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import themes

ROOT_DIR = Path(__file__).resolve().parent
STATE_DIR = ROOT_DIR / "state"
GAME_STATE_PATH = STATE_DIR / "game_state.json"
HUMAN_VIEW_PATH = STATE_DIR / "human_view.json"

# Note: Stowaway Eggs only eliminates if PLAYED, NOT if discarded!
ELIMINATION_ON_DISCARD_IDS = {"the_dilettante", "cthulhu"}

DEFAULT_CPUS = themes.load_theme(themes.DEFAULT_THEME)["meta"]["default_cpus"]


def load_card_catalog(theme_id: str | None = None) -> dict[str, dict[str, Any]]:
    return themes.get_catalog(theme_id)


def state_theme(state: dict[str, Any] | None) -> str:
    if not state:
        return themes.DEFAULT_THEME
    return themes.normalize_theme(state.get("theme"))


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    for attempt in range(25):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 24:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            time.sleep(0.015)


def read_game_state(state_path: Path = GAME_STATE_PATH) -> dict[str, Any]:
    with state_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_game_state(
    state: dict[str, Any],
    state_path: Path = GAME_STATE_PATH,
    human_view_path: Path = HUMAN_VIEW_PATH,
) -> None:
    state["updated_at"] = time.time()
    write_json_atomic(state_path, state)
    write_json_atomic(human_view_path, build_player_view(state, "human"))


def card_info(card_id: str, theme_id: str | None = None) -> dict[str, Any]:
    return themes.get_catalog(theme_id)[card_id]


def insane_discard_count(player: dict[str, Any], theme_id: str | None = None) -> int:
    return sum(1 for cid in player["discards"] if card_info(cid, theme_id)["is_insane"])


def is_player_insane(player: dict[str, Any], theme_id: str | None = None) -> bool:
    return insane_discard_count(player, theme_id) >= 1


def discard_value_sum(player: dict[str, Any], theme_id: str | None = None) -> int:
    return sum(card_info(cid, theme_id)["value"] for cid in player["discards"])


def active_players(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in state["players"] if p["active"]]


def get_player(state: dict[str, Any], player_id: str) -> dict[str, Any]:
    for p in state["players"]:
        if p["id"] == player_id:
            return p
    raise ValueError(f"Unknown player_id: {player_id}")


def add_log(state: dict[str, Any], text: str, kind: str = "action", actor: str | None = None) -> None:
    state["public_log"].append(
        {
            "seq": len(state["public_log"]) + 1,
            "round": state["round"],
            "kind": kind,
            "actor": actor,
            "text": text,
        }
    )


def fmt_card_label(cid: str, theme_id: str | None = None) -> str:
    c = card_info(cid, theme_id)
    tag = themes.t(theme_id, "card_tag_insane" if c["is_insane"] else "card_tag_sane")
    return f"{c['name']} ({c['value']} — {tag})"


def note_card_ref(
    cid: str,
    label: str | None = None,
    theme_id: str | None = None,
    player_id: str | None = None,
) -> dict[str, Any]:
    c = card_info(cid, theme_id)
    ref: dict[str, Any] = {
        "id": c["id"],
        "value": c["value"],
        "name": c["name"],
        "type": c["type"],
        "is_insane": c["is_insane"],
    }
    if label:
        ref["label"] = label
    if player_id:
        ref["player_id"] = player_id
    return ref


def add_private_note(
    player: dict[str, Any],
    round_num: int,
    text: str,
    cards: list[dict[str, Any]] | None = None,
) -> None:
    entry: dict[str, Any] = {"round": round_num, "text": text}
    if cards:
        entry["cards"] = cards
    player["private_notes"].append(entry)


def build_deck(rng: random.Random, theme_id: str | None = None) -> tuple[list[str], str]:
    """Build and shuffle the 27-card deck (minus set-aside Stowaway Eggs); returns (deck, set_aside_card_id)."""
    catalog = themes.get_catalog(theme_id)
    cards: list[str] = []
    for cid, info in catalog.items():
        if info.get("set_aside_special"):
            continue
        cards.extend([cid] * info["count"])
    rng.shuffle(cards)
    set_aside = cards.pop()
    return cards, set_aside


def init_lobby_view(
    human_view_path: Path = HUMAN_VIEW_PATH,
    theme_id: str | None = None,
) -> dict[str, Any]:
    tid = themes.normalize_theme(theme_id)
    theme_data = themes.load_theme(tid)
    view = {
        "phase": "lobby",
        "theme": tid,
        "themes": themes.get_all_themes_payload(),
        "status_banner": themes.t(tid, "lobby_banner"),
        "round": 0,
        "catalog": themes.get_catalog(tid),
        "default_cpus": theme_data["meta"]["default_cpus"],
        "players": [],
        "public_log": [],
        "updated_at": time.time(),
    }
    write_json_atomic(human_view_path, view)
    return view


def create_match(config: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    tid = themes.normalize_theme(config.get("theme"))
    theme_meta = themes.load_theme(tid)["meta"]
    default_human = theme_meta["default_human_name"]
    default_cpus = theme_meta["default_cpus"]

    human_name = (config.get("human_name") or default_human).strip() or default_human
    cpus_cfg = config.get("cpus") or default_cpus
    players: list[dict[str, Any]] = [
        {
            "id": "human",
            "name": human_name,
            "is_human": True,
            "model": "human",
            "sane_tokens": 0,
            "insane_tokens": 0,
            "hand": [],
            "discards": [],
            "active": True,
            "protected": False,
            "elimination_immune": False,
            "private_notes": [],
        }
    ]
    for i, c in enumerate(cpus_cfg[:3], start=1):
        cid = c.get("id") or f"cpu-{i}"
        players.append(
            {
                "id": cid,
                "name": (c.get("name") or f"CPU {i}").strip(),
                "is_human": False,
                "model": c.get("model") or "nn_easy",
                "sane_tokens": 0,
                "insane_tokens": 0,
                "hand": [],
                "discards": [],
                "active": True,
                "protected": False,
                "elimination_immune": False,
                "private_notes": [],
            }
        )

    state: dict[str, Any] = {
        "match_id": f"match_{int(time.time())}_{random.randint(1000, 9999)}",
        "theme": tid,
        "sanity_check_stop_on_insane": bool(config.get("sanity_check_stop_on_insane", True)),
        "round": 0,
        "phase": "round_ready",
        "status_banner": themes.t(tid, "match_init_banner"),
        "players": players,
        "current_player_idx": 0,
        "starting_player_idx": 0,
        "deck": [],
        "set_aside_card": None,
        "stowaway_eggs_available": True,
        "deck_face_up": False,
        "rlyeh_owner": None,
        "pending_tillinghast": None,
        "public_log": [],
        "round_result": None,
        "match_winner": None,
        "turn_number": 0,
        "seed": seed,
        "updated_at": time.time(),
    }
    start_new_round(state, seed=seed)
    return state


def start_new_round(state: dict[str, Any], seed: int | None = None) -> None:
    tid = state_theme(state)
    state["round"] += 1
    if seed is not None:
        rng = random.Random(seed)
    elif state.get("seed") is not None:
        rng = random.Random(int(state["seed"]) * 1009 + state["round"])
    else:
        rng = random.Random()
    state["turn_number"] = 0
    deck, set_aside = build_deck(rng, tid)
    state["deck"] = deck
    state["set_aside_card"] = set_aside
    state["stowaway_eggs_available"] = True
    state["deck_face_up"] = False
    state["rlyeh_owner"] = None
    state["pending_tillinghast"] = None
    state["round_result"] = None

    for p in state["players"]:
        p["hand"] = [state["deck"].pop()]
        p["discards"] = []
        p["active"] = True
        p["protected"] = False
        p["elimination_immune"] = False
        p["private_notes"] = []

    state["current_player_idx"] = state["starting_player_idx"]
    state["phase"] = "turn_start"
    starter = state["players"][state["current_player_idx"]]
    state["status_banner"] = themes.t(tid, "round_start_banner", round=state["round"], starter=starter["name"])
    add_log(
        state,
        themes.t(tid, "round_start_log", round=state["round"], starter=starter["name"]),
        kind="system",
    )


def _emit(events: list[dict[str, Any]] | None, kind: str, **fields: Any) -> None:
    if events is not None:
        events.append({"event": kind, **fields})


def eliminate_player(
    state: dict[str, Any],
    player: dict[str, Any],
    reason: str,
    *,
    events: list[dict[str, Any]] | None = None,
) -> bool:
    """Eliminate player unless shielded by Necronomicon (Insane). Returns True if eliminated."""
    tid = state_theme(state)
    if not player["active"]:
        return False
    if player["elimination_immune"]:
        add_log(
            state,
            themes.t(tid, "immune_saved_log", name=player["name"], reason=reason),
            kind="action",
            actor=player["id"],
        )
        _emit(events, "immune_saved", player_id=player["id"], reason=reason)
        return False
    player["active"] = False
    player["protected"] = False
    player["elimination_immune"] = False
    revealed = []
    revealed_ids = []
    while player["hand"]:
        cid = player["hand"].pop()
        player["discards"].append(cid)
        revealed_ids.append(cid)
        ci = card_info(cid, tid)
        revealed.append(f"{ci['name']} ({ci['value']})")
    rev_str = themes.t(tid, "eliminated_reveal_suffix", revealed=", ".join(revealed)) if revealed else ""
    add_log(
        state,
        themes.t(tid, "eliminated_log", name=player["name"], reason=reason, rev_str=rev_str),
        kind="elimination",
        actor=player["id"],
    )
    _emit(events, "eliminated", player_id=player["id"], reason=reason, revealed=revealed_ids)
    return True


def draw_from_deck_or_aside(state: dict[str, Any]) -> str | None:
    tid = state_theme(state)
    if state["deck"]:
        return state["deck"].pop()
    if state["set_aside_card"] is not None:
        c = state["set_aside_card"]
        state["set_aside_card"] = None
        add_log(state, themes.t(tid, "draw_aside_log"), kind="system")
        return c
    return None


def next_active_idx(state: dict[str, Any], after_idx: int) -> int:
    n = len(state["players"])
    for offset in range(1, n + 1):
        idx = (after_idx + offset) % n
        if state["players"][idx]["active"]:
            return idx
    return after_idx


def resolve_round_end(
    state: dict[str, Any],
    reason: str,
    forced_winner_id: str | None = None,
    instant_match_win: bool = False,
    *,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tid = state_theme(state)
    survivors = active_players(state)
    winners: list[dict[str, Any]] = []

    if forced_winner_id is not None:
        winners = [get_player(state, forced_winner_id)]
    elif len(survivors) == 1:
        winners = survivors
    elif len(survivors) > 1:
        def hand_val(p: dict[str, Any]) -> int:
            return card_info(p["hand"][0], tid)["value"] if p["hand"] else -1

        best = max(hand_val(p) for p in survivors)
        winners = [p for p in survivors if hand_val(p) == best]

    showdown = []
    for p in state["players"]:
        showdown.append(
            {
                "id": p["id"],
                "name": p["name"],
                "active": p["active"],
                "hand": [card_info(c, tid) for c in p["hand"]],
                "hand_value": card_info(p["hand"][0], tid)["value"] if p["hand"] else None,
                "discard_sum": discard_value_sum(p),
                "is_insane": is_player_insane(p),
            }
        )

    tokens_awarded = []
    match_winner_ids: list[str] = []

    for w in winners:
        if instant_match_win:
            w["insane_tokens"] = max(w["insane_tokens"] + 1, 3)
            tokens_awarded.append({"id": w["id"], "name": w["name"], "token": "insane_cthulhu"})
            match_winner_ids.append(w["id"])
        else:
            if is_player_insane(w):
                w["insane_tokens"] += 1
                tokens_awarded.append({"id": w["id"], "name": w["name"], "token": "insane"})
            else:
                w["sane_tokens"] += 1
                tokens_awarded.append({"id": w["id"], "name": w["name"], "token": "sane"})
            if w["sane_tokens"] >= 2 or w["insane_tokens"] >= 3:
                match_winner_ids.append(w["id"])

    if winners:
        state["starting_player_idx"] = next(
            i for i, p in enumerate(state["players"]) if p["id"] == winners[0]["id"]
        )

    winner_names = ", ".join(w["name"] for w in winners) if winners else "—"
    token_parts = []
    for tok in tokens_awarded:
        if tok["token"] == "insane_cthulhu":
            label = themes.t(tid, "token_instant_match")
        elif "insane" in tok["token"]:
            label = themes.t(tid, "token_insane")
        else:
            label = themes.t(tid, "token_sane")
        token_parts.append(f"{tok['name']} ({label})")
    token_desc = ", ".join(token_parts)
    add_log(
        state,
        themes.t(tid, "round_end_log", round=state["round"], reason=reason, winners=winner_names, token_desc=token_desc),
        kind="round_end",
    )

    state["round_result"] = {
        "round": state["round"],
        "reason": reason,
        "winner_ids": [w["id"] for w in winners],
        "winner_names": [w["name"] for w in winners],
        "tokens_awarded": tokens_awarded,
        "showdown": showdown,
        "instant_match_win": instant_match_win,
    }

    if match_winner_ids:
        state["phase"] = "match_over"
        mw_names = [get_player(state, wid)["name"] for wid in match_winner_ids]
        mw_str = ", ".join(mw_names)
        state["match_winner"] = {"ids": match_winner_ids, "names": mw_names, "reason": reason}
        state["status_banner"] = themes.t(tid, "match_over_banner", winners=mw_str)
        add_log(state, themes.t(tid, "match_over_log", winners=mw_str), kind="match_end")
        _emit(events, "match_ended", winner_ids=list(match_winner_ids), instant=instant_match_win)
    else:
        state["phase"] = "round_over"
        state["status_banner"] = themes.t(tid, "round_over_banner", round=state["round"], winners=winner_names)
        _emit(events, "round_ended", winner_ids=[w["id"] for w in winners], instant=bool(forced_winner_id))

    return state["round_result"]


def check_round_end(state: dict[str, Any], *, events: list[dict[str, Any]] | None = None) -> bool:
    tid = state_theme(state)
    survivors = active_players(state)
    if len(survivors) <= 1:
        resolve_round_end(state, themes.t(tid, "reason_last_standing"), events=events)
        return True
    if len(state["deck"]) == 0:
        resolve_round_end(state, themes.t(tid, "reason_deck_exhausted"), events=events)
        return True
    return False


def _run_sanity_check_and_draw(
    state: dict[str, Any],
    player: dict[str, Any],
    *,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Sanity Check (if Insane) and draw 1 card for player."""
    tid = state_theme(state)
    if events is None:
        events = []
    n_insane = insane_discard_count(player, tid)
    sanity_check_result = None
    if n_insane > 0:
        _emit(events, "sanity_check", player_id=player["id"], required=n_insane)
        flipped = []
        revealed_other_world = False
        stop_on_insane = state.get("sanity_check_stop_on_insane", True)
        for idx in range(n_insane):
            if not state["deck"]:
                break
            c = state["deck"].pop()
            player["discards"].append(c)
            flipped.append(c)
            c_insane = bool(card_info(c, tid)["is_insane"])
            _emit(
                events,
                "sanity_flip",
                player_id=player["id"],
                card_id=c,
                is_insane=c_insane,
                index=idx + 1,
                required=n_insane,
                immune=bool(player["elimination_immune"]),
            )
            if c_insane:
                revealed_other_world = True
                if stop_on_insane and not player["elimination_immune"]:
                    break
        flipped_str = (
            ", ".join(f"{card_info(c, tid)['name']} ({card_info(c, tid)['value']})" for c in flipped)
            or themes.t(tid, "sanity_empty_cards")
        )
        plural = "" if n_insane == 1 else "s"
        sanity_check_result = {
            "required": n_insane,
            "flipped": flipped,
            "failed": revealed_other_world and not player["elimination_immune"],
        }
        if revealed_other_world:
            if player["elimination_immune"]:
                add_log(
                    state,
                    themes.t(tid, "sanity_immune_log", name=player["name"], needed=n_insane, drawn=flipped_str),
                    kind="sanity_pass",
                    actor=player["id"],
                )
                _emit(events, "sanity_result", player_id=player["id"], passed=True, immune_saved=True)
            else:
                add_log(
                    state,
                    themes.t(
                        tid,
                        "sanity_fail_log",
                        name=player["name"],
                        needed=n_insane,
                        plural=plural,
                        drawn=flipped_str,
                    ),
                    kind="sanity_fail",
                    actor=player["id"],
                )
                _emit(events, "sanity_result", player_id=player["id"], passed=False, immune_saved=False)
                eliminate_player(state, player, themes.t(tid, "reason_failed_sanity"), events=events)
                if check_round_end(state, events=events):
                    return {
                        "ok": True,
                        "player_id": player["id"],
                        "sanity_check": sanity_check_result,
                        "phase": state["phase"],
                        "round_ended": True,
                        "events": events,
                    }
                state["current_player_idx"] = next_active_idx(state, state["current_player_idx"])
                state["phase"] = "turn_start"
                next_p = state["players"][state["current_player_idx"]]
                state["status_banner"] = themes.t(
                    tid, "sanity_fail_banner", name=player["name"], next_name=next_p["name"]
                )
                return {
                    "ok": True,
                    "player_id": player["id"],
                    "sanity_check": sanity_check_result,
                    "eliminated_on_sanity_check": True,
                    "next_player_id": next_p["id"],
                    "phase": state["phase"],
                    "events": events,
                }
        else:
            add_log(
                state,
                themes.t(
                    tid,
                    "sanity_pass_log",
                    name=player["name"],
                    needed=n_insane,
                    plural=plural,
                    drawn=flipped_str,
                ),
                kind="sanity_pass",
                actor=player["id"],
            )
            _emit(events, "sanity_result", player_id=player["id"], passed=True, immune_saved=False)

    if not state["deck"]:
        resolve_round_end(state, themes.t(tid, "reason_deck_after_sanity"), events=events)
        return {
            "ok": True,
            "player_id": player["id"],
            "sanity_check": sanity_check_result,
            "phase": state["phase"],
            "round_ended": True,
            "events": events,
        }

    drawn = state["deck"].pop()
    player["hand"].append(drawn)
    _emit(events, "card_drawn", player_id=player["id"], source="deck", card_id=drawn)
    state["phase"] = "awaiting_move"
    state["status_banner"] = (
        themes.t(tid, "your_turn_banner")
        if player["is_human"]
        else themes.t(tid, "cpu_thinking_banner", name=player["name"])
    )
    return {
        "ok": True,
        "player_id": player["id"],
        "sanity_check": sanity_check_result,
        "phase": state["phase"],
        "events": events,
    }


def start_turn(state: dict[str, Any]) -> dict[str, Any]:
    """Start current player's turn: clear protection, check R'lyeh BEFORE Sanity Check, then Sanity Check + draw."""
    tid = state_theme(state)
    events: list[dict[str, Any]] = []
    if state["phase"] != "turn_start":
        return {"ok": False, "error": f"Cannot start turn in phase '{state['phase']}'", "events": events}

    if check_round_end(state, events=events):
        return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events}

    player = state["players"][state["current_player_idx"]]
    if not player["active"]:
        state["current_player_idx"] = next_active_idx(state, state["current_player_idx"])
        player = state["players"][state["current_player_idx"]]

    state["turn_number"] += 1
    player["protected"] = False
    _emit(events, "turn_started", player_id=player["id"])

    # R'lyeh Insane: at the start of your next turn (BEFORE Sanity Check), you may end the round!
    if state["rlyeh_owner"] == player["id"]:
        state["phase"] = "awaiting_rlyeh_decision"
        state["status_banner"] = themes.t(tid, "rlyeh_prompt_banner", name=player["name"])
        _emit(events, "rlyeh_prompt", player_id=player["id"])
        return {
            "ok": True,
            "player_id": player["id"],
            "phase": state["phase"],
            "events": events,
        }

    return _run_sanity_check_and_draw(state, player, events=events)


def apply_rlyeh_decision(state: dict[str, Any], player_id: str, end_round: bool) -> dict[str, Any]:
    tid = state_theme(state)
    events: list[dict[str, Any]] = []
    if state["phase"] != "awaiting_rlyeh_decision":
        return {"ok": False, "error": f"Not awaiting R'lyeh decision (phase={state['phase']})", "events": events}
    player = state["players"][state["current_player_idx"]]
    if player["id"] != player_id:
        return {"ok": False, "error": f"It is {player['id']}'s turn, not {player_id}", "events": events}

    state["rlyeh_owner"] = None
    if end_round:
        add_log(state, themes.t(tid, "rlyeh_end_log", name=player["name"]), kind="action", actor=player["id"])
        resolve_round_end(state, themes.t(tid, "reason_rlyeh_end", name=player["name"]), events=events)
        return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events}

    add_log(state, themes.t(tid, "rlyeh_decline_log", name=player["name"]), kind="action", actor=player["id"])
    return _run_sanity_check_and_draw(state, player, events=events)


def get_valid_targets(state: dict[str, Any], actor_id: str, target_rule: str) -> list[str]:
    if target_rule == "none":
        return []
    tid = state_theme(state)
    others = [
        p
        for p in state["players"]
        if p["active"] and p["id"] != actor_id and not p["protected"] and p["hand"]
    ]
    if target_rule == "other_unprotected":
        return [p["id"] for p in others]
    if target_rule == "other_unprotected_sane":
        return [p["id"] for p in others if not is_player_insane(p, tid)]
    if target_rule == "any_unprotected_or_self":
        return [p["id"] for p in others] + [actor_id]
    return []


def compute_legal_moves(state: dict[str, Any], player_id: str) -> list[dict[str, Any]]:
    tid = state_theme(state)
    player = get_player(state, player_id)
    phase = state["phase"]
    if state["players"][state["current_player_idx"]]["id"] != player_id:
        return []

    if phase == "awaiting_rlyeh_decision":
        return [
            {"action": "rlyeh_decision", "end_round": True},
            {"action": "rlyeh_decision", "end_round": False},
        ]

    if phase == "awaiting_tillinghast_redistribute":
        pt = state.get("pending_tillinghast") or {}
        return [
            {
                "action": "tillinghast_redistribute",
                "targets": [t["player_id"] for t in pt.get("targets", [])],
                "pool": pt.get("pool", []),
            }
        ]

    if phase != "awaiting_move":
        return []

    hand = player["hand"]
    already_insane = is_player_insane(player, tid)

    # Forced 7 rule (The Entertainer / Shoggoth):
    # If holding a 7 AND another card with value 5 or higher (5, 6, 7, or 8), you MUST play a 7.
    # If holding BOTH The Entertainer and Shoggoth, you may choose either.
    sevens_in_hand = [c for c in hand if c in ("the_entertainer", "shoggoth")]
    forced_cards: set[str] | None = None
    if len(hand) == 2 and sevens_in_hand:
        if len(sevens_in_hand) == 2:
            forced_cards = {"the_entertainer", "shoggoth"}
        else:
            seven_card = sevens_in_hand[0]
            other_card = hand[1] if hand[0] == seven_card else hand[0]
            if card_info(other_card, tid)["value"] >= 5:
                forced_cards = {seven_card}

    moves: list[dict[str, Any]] = []
    seen_cards = list(dict.fromkeys(hand))
    for cid in seen_cards:
        if forced_cards is not None and cid not in forced_cards:
            continue
        info = card_info(cid, tid)
        modes = ["sane"]
        if already_insane and info.get("insane_text"):
            modes.append("insane")

        for mode in modes:
            t_rule = info.get(f"needs_target_{mode}", "none")
            g_rule = info.get(f"needs_guess_{mode}", False)
            valid_targets = get_valid_targets(state, player_id, t_rule)

            if t_rule == "none":
                moves.append(
                    {
                        "action": "play_card",
                        "card_id": cid,
                        "mode": mode,
                        "valid_targets": [],
                        "guess_options": [],
                    }
                )
            elif not valid_targets:
                moves.append(
                    {
                        "action": "play_card",
                        "card_id": cid,
                        "mode": mode,
                        "valid_targets": [],
                        "guess_options": [],
                        "no_valid_targets": True,
                    }
                )
            else:
                guesses = [0, 2, 3, 4, 5, 6, 7, 8] if g_rule == "non_one" else []
                moves.append(
                    {
                        "action": "play_card",
                        "card_id": cid,
                        "mode": mode,
                        "valid_targets": valid_targets,
                        "guess_options": guesses,
                    }
                )
    return moves


def apply_move(state: dict[str, Any], player_id: str, move: dict[str, Any]) -> dict[str, Any]:
    """Validate and apply a move for player_id."""
    tid = state_theme(state)
    events: list[dict[str, Any]] = []
    if state["players"][state["current_player_idx"]]["id"] != player_id:
        return {"ok": False, "error": f"Not {player_id}'s turn.", "events": events}

    player = get_player(state, player_id)

    phase = state["phase"]

    if phase == "awaiting_rlyeh_decision":
        if "end_round" not in move:
            return {"ok": False, "error": "Expected 'end_round' boolean for R'lyeh decision."}
        return apply_rlyeh_decision(state, player_id, bool(move["end_round"]))

    if phase == "awaiting_tillinghast_redistribute":
        pt = state.get("pending_tillinghast") or {}
        targets = pt.get("targets", [])
        pool = list(pt.get("pool", []))
        assignments = move.get("assignments")
        if not isinstance(assignments, dict):
            return {"ok": False, "error": "Expected 'assignments' dict mapping each target player_id to a card_id."}
        expected_ids = {tgt["player_id"] for tgt in targets}
        if set(assignments.keys()) != expected_ids:
            return {"ok": False, "error": f"Assignments keys must be exactly {sorted(expected_ids)}."}
        assigned_cards = list(assignments.values())
        pool_counter = Counter(pool)
        assign_counter = Counter(assigned_cards)
        if not all(assign_counter[c] <= pool_counter[c] for c in assign_counter):
            return {"ok": False, "error": f"Assigned cards {assigned_cards} are not a valid subset of pool {pool}."}
        remaining = list((pool_counter - assign_counter).elements())
        if len(remaining) != 1:
            return {"ok": False, "error": "Must leave exactly 1 card in your own hand."}

        player["hand"] = [remaining[0]]
        given_refs = []
        given_strs = []
        for tgt in targets:
            target_pid = tgt["player_id"]
            cid = assignments[target_pid]
            tp = get_player(state, target_pid)
            tp["hand"] = [cid]
            given_refs.append(note_card_ref(cid, themes.t(tid, "note_label_given_to", name=tp["name"]), tid, player_id=tp["id"]))
            given_strs.append(f"{tp['name']}: {fmt_card_label(cid, tid)}")
            add_private_note(
                tp,
                state["round"],
                themes.t(tid, "tillinghast_target_note", name=player["name"], card=fmt_card_label(cid, tid)),
                cards=[note_card_ref(cid, themes.t(tid, "note_label_received"), tid, player_id=tp["id"])],
            )
        given_refs.append(note_card_ref(remaining[0], themes.t(tid, "note_label_kept"), tid, player_id=player["id"]))
        add_private_note(
            player,
            state["round"],
            themes.t(tid, "tillinghast_actor_note", kept=fmt_card_label(remaining[0], tid), given="; ".join(given_strs)),
            cards=given_refs,
        )
        state["pending_tillinghast"] = None
        add_log(
            state,
            themes.t(tid, "tillinghast_complete_log", name=player["name"]),
            kind="action",
            actor=player["id"],
        )
        _emit(events, "tillinghast_done", actor=player["id"], targets=[tgt["player_id"] for tgt in targets])
        return _finish_turn(state, events=events)

    if phase != "awaiting_move":
        return {"ok": False, "error": f"Cannot apply move in phase '{phase}'."}

    card_id = move.get("card_id")
    mode = move.get("mode", "sane")
    target_id = move.get("target")
    guess = move.get("guess")

    legal = compute_legal_moves(state, player_id)
    matched = [m for m in legal if m["card_id"] == card_id and m["mode"] == mode]
    if not matched:
        return {
            "ok": False,
            "error": f"Illegal card/mode: card_id={card_id}, mode={mode}. Legal options: {legal}",
        }
    rule_entry = matched[0]

    if rule_entry["valid_targets"]:
        if target_id not in rule_entry["valid_targets"]:
            return {
                "ok": False,
                "error": f"Invalid target '{target_id}'. Must be one of {rule_entry['valid_targets']}.",
            }
    else:
        target_id = None

    if rule_entry["guess_options"]:
        # Reject bools and non-integral numbers (e.g. 5.7) instead of silently truncating them.
        if guess is None or isinstance(guess, bool) or (isinstance(guess, float) and not guess.is_integer()):
            return {
                "ok": False,
                "error": f"Invalid guess '{guess}'. Must be one of {rule_entry['guess_options']}.",
            }
        try:
            guess_int = int(guess)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": f"Invalid guess '{guess}'. Must be one of {rule_entry['guess_options']}.",
            }
        if guess_int not in rule_entry["guess_options"]:
            return {
                "ok": False,
                "error": f"Invalid guess '{guess}'. Must be one of {rule_entry['guess_options']}.",
            }
        guess = guess_int
    else:
        guess = None

    # Record prior Other World discard count BEFORE playing this card (Cthulhu itself doesn't count!)
    prior_insane_count = insane_discard_count(player, tid)

    # Play card into discard zone
    player["hand"].remove(card_id)
    player["discards"].append(card_id)
    _emit(events, "card_played", player_id=player["id"], card_id=card_id, mode=mode, target_id=target_id, guess=guess)
    info = card_info(card_id, tid)
    mode_tag = themes.t(tid, "mode_tag_insane" if mode == "insane" else "mode_tag_sane")

    target = get_player(state, target_id) if target_id else None

    # --- 0: “@所有人” / 裁员名单泄露 ---
    if card_id == "tommy_gun" or (card_id == "rlyeh" and mode == "sane"):
        if target is None:
            add_log(
                state,
                themes.t(tid, "tommy_gun_no_target", name=player["name"], card=info["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        else:
            pulled = []
            pulled_ids = []
            for _ in range(2):
                if state["deck"]:
                    c = state["deck"].pop()
                    target["discards"].append(c)
                    pulled_ids.append(c)
                    ci = card_info(c, tid)
                    pulled.append(f"{ci['name']} ({ci['value']})")
            _emit(events, "deck_to_discard", target=target["id"], card_ids=pulled_ids)
            pulled_str = ", ".join(pulled) if pulled else themes.t(tid, "tommy_gun_empty")
            add_log(
                state,
                themes.t(
                    tid,
                    "tommy_gun_log",
                    name=player["name"],
                    card=info["name"],
                    mode_tag=mode_tag,
                    target=target["name"],
                    drawn=pulled_str,
                ),
                kind="action",
                actor=player["id"],
            )

    elif card_id == "rlyeh" and mode == "insane":
        state["deck"].reverse()
        state["deck_face_up"] = True
        state["rlyeh_owner"] = player["id"]
        add_log(
            state,
            themes.t(tid, "rlyeh_insane_log", name=player["name"], mode_tag=mode_tag),
            kind="action",
            actor=player["id"],
        )

    # --- 0: Stowaway Eggs (Other World) ---
    elif card_id == "stowaway_eggs":
        add_log(state, themes.t(tid, "eggs_play_log", name=player["name"]), kind="action", actor=player["id"])
        eliminate_player(state, player, themes.t(tid, "reason_played_eggs"), events=events)

    # --- 1: 八卦同事 / 狼性文化信徒 ---
    elif card_id in ("investigators", "cultists"):
        if target is None:
            add_log(
                state,
                themes.t(tid, "card1_no_target", name=player["name"], card=info["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        else:
            t_card = card_info(target["hand"][0], tid)
            t_val = t_card["value"]
            t_card_str = f"{t_card['name']} ({t_val})"
            if card_id == "cultists" and mode == "insane":
                if t_val == 1:
                    add_log(
                        state,
                        themes.t(tid, "cultists_hit_one_log", name=player["name"], mode_tag=mode_tag, target=target["name"], t_card=t_card_str),
                        kind="action",
                        actor=player["id"],
                    )
                    _emit(events, "guess_result", actor=player["id"], target=target["id"], guess=guess, hit=True, hit_on_one=True)
                    eliminate_player(state, target, themes.t(tid, "reason_cultists_one", name=player["name"]), events=events)
                elif t_val == guess:
                    add_log(
                        state,
                        themes.t(tid, "cultists_hit_guess_log", name=player["name"], mode_tag=mode_tag, target=target["name"], guess=guess, t_card=t_card_str),
                        kind="action",
                        actor=player["id"],
                    )
                    _emit(events, "guess_result", actor=player["id"], target=target["id"], guess=guess, hit=True, hit_on_one=False)
                    eliminate_player(state, target, themes.t(tid, "reason_cultists_guess", name=player["name"], guess=guess), events=events)
                else:
                    add_log(
                        state,
                        themes.t(tid, "cultists_miss_log", name=player["name"], mode_tag=mode_tag, target=target["name"], guess=guess),
                        kind="action",
                        actor=player["id"],
                    )
                    _emit(events, "guess_result", actor=player["id"], target=target["id"], guess=guess, hit=False, hit_on_one=False)
            else:
                if t_val == guess:
                    add_log(
                        state,
                        themes.t(tid, "card1_hit_log", name=player["name"], card=info["name"], target=target["name"], guess=guess, t_card=t_card_str),
                        kind="action",
                        actor=player["id"],
                    )
                    _emit(events, "guess_result", actor=player["id"], target=target["id"], guess=guess, hit=True, hit_on_one=False)
                    eliminate_player(state, target, themes.t(tid, "reason_guessed", name=player["name"], guess=guess), events=events)
                else:
                    add_log(
                        state,
                        themes.t(tid, "card1_miss_log", name=player["name"], card=info["name"], target=target["name"], guess=guess),
                        kind="action",
                        actor=player["id"],
                    )
                    _emit(events, "guess_result", actor=player["id"], target=target["id"], guess=guess, hit=False, hit_on_one=False)

    # --- 2: IT 网管 / 凌晨两点的咖啡 ---
    elif card_id in ("the_fed", "nightgaunt"):
        if target is None:
            add_log(
                state,
                themes.t(tid, "card2_no_target", name=player["name"], card=info["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        else:
            t_card = card_info(target["hand"][0], tid)
            _emit(events, "peek", actor=player["id"], target=target["id"], card_id=t_card["id"])
            add_log(
                state,
                themes.t(tid, "card2_peek_log", name=player["name"], card=info["name"], mode_tag=mode_tag, target=target["name"]),
                kind="action",
                actor=player["id"],
            )
            add_private_note(
                player,
                state["round"],
                themes.t(tid, "card2_peek_note", target=target["name"], card=fmt_card_label(t_card["id"], tid)),
                cards=[note_card_ref(t_card["id"], target["name"], tid, player_id=target["id"])],
            )
            if card_id == "nightgaunt" and mode == "insane":
                if not state["deck"]:
                    resolve_round_end(state, themes.t(tid, "reason_deck_before_nightgaunt"), events=events)
                    return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events}
                drawn = state["deck"].pop()
                player["hand"].append(drawn)
                _emit(events, "extra_turn", player_id=player["id"])
                _emit(events, "card_drawn", player_id=player["id"], source="deck", card_id=drawn)
                add_log(
                    state,
                    themes.t(tid, "nightgaunt_extra_log", name=player["name"]),
                    kind="action",
                    actor=player["id"],
                )
                state["phase"] = "awaiting_move"
                state["status_banner"] = (
                    themes.t(tid, "nightgaunt_extra_human_banner")
                    if player["is_human"]
                    else themes.t(tid, "nightgaunt_extra_cpu_banner", name=player["name"])
                )
                return {"ok": True, "phase": state["phase"], "extra_turn": True, "events": events}

    # --- 3: 绩效面谈 / 卷王 ---
    elif card_id in ("the_boxer", "deep_one"):
        if target is None:
            add_log(
                state,
                themes.t(tid, "card3_no_target", name=player["name"], card=info["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        elif card_id == "deep_one" and mode == "insane":
            if not is_player_insane(target, tid):
                add_log(
                    state,
                    themes.t(tid, "deep_one_hit_log", name=player["name"], mode_tag=mode_tag, target=target["name"]),
                    kind="action",
                    actor=player["id"],
                )
                eliminate_player(state, target, themes.t(tid, "reason_deep_one", name=player["name"]), events=events)
            else:
                add_log(
                    state,
                    themes.t(tid, "deep_one_immune_log", name=player["name"], mode_tag=mode_tag, target=target["name"]),
                    kind="action",
                    actor=player["id"],
                )
        else:
            p_card = card_info(player["hand"][0], tid)
            t_card = card_info(target["hand"][0], tid)
            add_private_note(
                player,
                state["round"],
                themes.t(tid, "compare_note_actor", other=target["name"], mine=fmt_card_label(p_card["id"], tid), theirs=fmt_card_label(t_card["id"], tid)),
                cards=[
                    note_card_ref(t_card["id"], target["name"], tid, player_id=target["id"]),
                    note_card_ref(p_card["id"], themes.t(tid, "note_label_yours"), tid, player_id=player["id"]),
                ],
            )
            add_private_note(
                target,
                state["round"],
                themes.t(tid, "compare_note_target", other=player["name"], mine=fmt_card_label(t_card["id"], tid), theirs=fmt_card_label(p_card["id"], tid)),
                cards=[
                    note_card_ref(p_card["id"], player["name"], tid, player_id=player["id"]),
                    note_card_ref(t_card["id"], themes.t(tid, "note_label_yours"), tid, player_id=target["id"]),
                ],
            )
            if p_card["value"] > t_card["value"]:
                _emit(events, "compare", actor=player["id"], target=target["id"], actor_card=p_card["id"], target_card=t_card["id"], loser=target["id"])
                add_log(state, themes.t(tid, "compare_target_lower_log", name=player["name"], target=target["name"], card=info["name"]), kind="action", actor=player["id"])
                eliminate_player(state, target, themes.t(tid, "reason_lost_compare", name=player["name"]), events=events)
            elif t_card["value"] > p_card["value"]:
                _emit(events, "compare", actor=player["id"], target=target["id"], actor_card=p_card["id"], target_card=t_card["id"], loser=player["id"])
                add_log(state, themes.t(tid, "compare_actor_lower_log", name=player["name"], target=target["name"], card=info["name"]), kind="action", actor=player["id"])
                eliminate_player(state, player, themes.t(tid, "reason_lost_compare", name=target["name"]), events=events)
            else:
                _emit(events, "compare", actor=player["id"], target=target["id"], actor_card=p_card["id"], target_card=t_card["id"], loser=None)
                add_log(state, themes.t(tid, "compare_tie_log", name=player["name"], target=target["name"], card=info["name"]), kind="action", actor=player["id"])

    # --- 4: 年假申请 / 老板的把柄 ---
    elif card_id in ("the_urchin", "necronomicon"):
        if card_id == "necronomicon" and mode == "insane":
            player["elimination_immune"] = True
            _emit(events, "immune_granted", player_id=player["id"])
            add_log(
                state,
                themes.t(tid, "necronomicon_insane_log", name=player["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        else:
            player["protected"] = True
            _emit(events, "protected", player_id=player["id"])
            add_log(
                state,
                themes.t(tid, "card4_sane_log", name=player["name"], card=info["name"]),
                kind="action",
                actor=player["id"],
            )

    # --- 5: 产品经理 / 抢功劳的同事 ---
    elif card_id in ("the_musician", "stowaway"):
        if target is None:
            add_log(
                state,
                themes.t(tid, "card5_no_target", name=player["name"], card=info["name"], mode_tag=mode_tag),
                kind="action",
                actor=player["id"],
            )
        elif card_id == "stowaway" and mode == "insane":
            stolen_id = target["hand"].pop()
            player["hand"].append(stolen_id)
            _emit(events, "steal", actor=player["id"], target=target["id"], card_id=stolen_id)
            gave_eggs = bool(state["stowaway_eggs_available"])
            if gave_eggs:
                state["stowaway_eggs_available"] = False
                target["hand"].append("stowaway_eggs")
                _emit(events, "eggs_given", actor=player["id"], target=target["id"], card_id="stowaway_eggs")
                egg_msg = themes.t(tid, "stowaway_egg_msg", target=target["name"])
            else:
                had_deck = bool(state["deck"])
                rep = draw_from_deck_or_aside(state)
                if rep:
                    target["hand"].append(rep)
                    _emit(events, "redraw", target=target["id"], card_id=rep, source="deck" if had_deck else "aside")
                egg_msg = themes.t(tid, "stowaway_draw_msg", target=target["name"])
            add_log(
                state,
                themes.t(tid, "stowaway_insane_log", name=player["name"], mode_tag=mode_tag, target=target["name"], egg_msg=egg_msg),
                kind="action",
                actor=player["id"],
            )
            # Only record the eggs as known when they were actually handed over; otherwise the
            # target's replacement card is hidden from the actor.
            stowaway_refs = [
                note_card_ref(stolen_id, themes.t(tid, "note_label_stolen_from", name=target["name"]), tid, player_id=player["id"]),
            ]
            if gave_eggs:
                stowaway_refs.append(note_card_ref("stowaway_eggs", target["name"], tid, player_id=target["id"]))
            add_private_note(
                player,
                state["round"],
                themes.t(
                    tid,
                    "stowaway_insane_note" if gave_eggs else "stowaway_insane_note_no_eggs",
                    target=target["name"],
                    stolen=fmt_card_label(stolen_id, tid),
                ),
                cards=stowaway_refs,
            )
            state["phase"] = "awaiting_move"
            state["status_banner"] = (
                themes.t(tid, "stowaway_human_banner")
                if player["is_human"]
                else themes.t(tid, "stowaway_cpu_banner", name=player["name"])
            )
            return {"ok": True, "phase": state["phase"], "extra_turn": True, "events": events}
        else:
            discarded = target["hand"].pop()
            target["discards"].append(discarded)
            d_info = card_info(discarded, tid)
            _emit(events, "forced_discard", target=target["id"], card_id=discarded)
            add_log(
                state,
                themes.t(
                    tid,
                    "card5_discard_log",
                    name=player["name"],
                    card=info["name"],
                    target=target["name"],
                    d_card=d_info["name"],
                    d_val=d_info["value"],
                ),
                kind="action",
                actor=player["id"],
            )
            # Note: Stowaway Eggs does NOT eliminate when discarded!
            if discarded in ELIMINATION_ON_DISCARD_IDS:
                eliminated = eliminate_player(state, target, themes.t(tid, "reason_discarded_fatal", card_name=d_info["name"]), events=events)
                if not eliminated:
                    had_deck = bool(state["deck"])
                    rep = draw_from_deck_or_aside(state)
                    if rep:
                        target["hand"].append(rep)
                        _emit(events, "redraw", target=target["id"], card_id=rep, source="deck" if had_deck else "aside")
            else:
                had_deck = bool(state["deck"])
                rep = draw_from_deck_or_aside(state)
                if rep:
                    target["hand"].append(rep)
                    _emit(events, "redraw", target=target["id"], card_id=rep, source="deck" if had_deck else "aside")

    # --- 6: HR / 空降 VP ---
    elif card_id in ("the_sailor", "randall_tillinghast"):
        if card_id == "randall_tillinghast" and mode == "insane":
            others = [p for p in state["players"] if p["active"] and p["id"] != player["id"] and p["hand"]]
            if not others:
                add_log(
                    state,
                    themes.t(tid, "tillinghast_no_others_log", name=player["name"], mode_tag=mode_tag),
                    kind="action",
                    actor=player["id"],
                )
            else:
                pool = [player["hand"][0]]
                targets_meta = []
                notes = []
                card_refs = [note_card_ref(player["hand"][0], themes.t(tid, "note_label_your_card"), tid, player_id=player["id"])]
                for o in others:
                    oc_id = o["hand"][0]
                    pool.append(oc_id)
                    targets_meta.append({"player_id": o["id"], "name": o["name"], "original_card": card_info(oc_id, tid)})
                    notes.append(f"{o['name']}: {fmt_card_label(oc_id, tid)}")
                    card_refs.append(note_card_ref(oc_id, o["name"], tid, player_id=o["id"]))
                state["pending_tillinghast"] = {
                    "targets": targets_meta,
                    "pool": pool,
                    "pool_cards": [card_info(c, tid) for c in pool],
                }
                _emit(events, "tillinghast_collect", actor=player["id"], targets=[o["id"] for o in others])
                add_private_note(
                    player,
                    state["round"],
                    themes.t(tid, "tillinghast_collect_note", notes="; ".join(notes)),
                    cards=card_refs,
                )
                add_log(
                    state,
                    themes.t(tid, "tillinghast_collect_log", name=player["name"], mode_tag=mode_tag),
                    kind="action",
                    actor=player["id"],
                )
                state["phase"] = "awaiting_tillinghast_redistribute"
                state["status_banner"] = (
                    themes.t(tid, "tillinghast_human_banner")
                    if player["is_human"]
                    else themes.t(tid, "tillinghast_cpu_banner", name=player["name"])
                )
                return {"ok": True, "phase": state["phase"], "needs_followup": True, "events": events}
        else:
            if target is None:
                add_log(state, themes.t(tid, "card6_no_target", name=player["name"], card=info["name"]), kind="action", actor=player["id"])
            else:
                player["hand"], target["hand"] = target["hand"], player["hand"]
                given_id = target["hand"][0]
                received_id = player["hand"][0]
                _emit(events, "swap", a=player["id"], b=target["id"])
                add_log(
                    state,
                    themes.t(tid, "card6_trade_log", name=player["name"], card=info["name"], target=target["name"]),
                    kind="action",
                    actor=player["id"],
                )
                add_private_note(
                    player,
                    state["round"],
                    themes.t(
                        tid,
                        "card6_trade_actor_note",
                        target=target["name"],
                        given=fmt_card_label(given_id, tid),
                        received=fmt_card_label(received_id, tid),
                    ),
                    cards=[
                        note_card_ref(given_id, themes.t(tid, "note_label_given_to", name=target["name"]), tid, player_id=target["id"]),
                        note_card_ref(received_id, themes.t(tid, "note_label_received"), tid, player_id=player["id"]),
                    ],
                )
                add_private_note(
                    target,
                    state["round"],
                    themes.t(tid, "card6_trade_target_note", name=player["name"], given=fmt_card_label(given_id, tid)),
                    cards=[note_card_ref(given_id, themes.t(tid, "note_label_received"), tid, player_id=target["id"])],
                )

    # --- 7: 摸鱼搭子 / 通宵赶出的 PPT ---
    elif card_id == "the_entertainer":
        add_log(state, themes.t(tid, "entertainer_log", name=player["name"]), kind="action", actor=player["id"])

    elif card_id == "shoggoth":
        if mode == "insane":
            rem_id = player["hand"][0]
            rem_info = card_info(rem_id, tid)
            if rem_info["value"] >= 5:
                add_log(
                    state,
                    themes.t(tid, "shoggoth_win_log", name=player["name"], mode_tag=mode_tag, rem_card=rem_info["name"], rem_val=rem_info["value"]),
                    kind="round_end",
                    actor=player["id"],
                )
                resolve_round_end(
                    state,
                    themes.t(tid, "shoggoth_win_reason", name=player["name"], rem_card=rem_info["name"], rem_val=rem_info["value"]),
                    forced_winner_id=player["id"],
                    events=events,
                )
                return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events}
            else:
                add_log(
                    state,
                    themes.t(tid, "shoggoth_miss_log", name=player["name"], mode_tag=mode_tag),
                    kind="action",
                    actor=player["id"],
                )
        else:
            add_log(state, themes.t(tid, "shoggoth_sane_log", name=player["name"]), kind="action", actor=player["id"])

    # --- 8: 老板的亲戚 / 辞职信 ---
    elif card_id == "the_dilettante":
        add_log(state, themes.t(tid, "dilettante_play_log", name=player["name"]), kind="action", actor=player["id"])
        eliminate_player(state, player, themes.t(tid, "reason_played_dilettante"), events=events)

    elif card_id == "cthulhu":
        if mode == "insane" and prior_insane_count >= 2:
            add_log(
                state,
                themes.t(tid, "cthulhu_win_log", name=player["name"], mode_tag=mode_tag, count=prior_insane_count),
                kind="match_end",
                actor=player["id"],
            )
            resolve_round_end(
                state,
                themes.t(tid, "cthulhu_win_reason", name=player["name"]),
                forced_winner_id=player["id"],
                instant_match_win=True,
                events=events,
            )
            return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events}
        else:
            add_log(state, themes.t(tid, "cthulhu_early_log", name=player["name"]), kind="action", actor=player["id"])
            eliminate_player(state, player, themes.t(tid, "reason_played_cthulhu_early"), events=events)

    return _finish_turn(state, events=events)


def _finish_turn(state: dict[str, Any], *, events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    tid = state_theme(state)
    if check_round_end(state, events=events):
        return {"ok": True, "phase": state["phase"], "round_ended": True, "events": events or []}
    state["current_player_idx"] = next_active_idx(state, state["current_player_idx"])
    state["phase"] = "turn_start"
    next_p = state["players"][state["current_player_idx"]]
    state["status_banner"] = themes.t(tid, "next_player_banner", next_name=next_p["name"])
    return {"ok": True, "phase": state["phase"], "next_player_id": next_p["id"], "events": events or []}


def build_player_view(state: dict[str, Any], viewer_id: str) -> dict[str, Any]:
    """Build a strict, leak-proof view for viewer_id."""
    tid = state_theme(state)
    theme_data = themes.load_theme(tid)
    reveal_all = state["phase"] in ("round_over", "match_over")
    players_view = []
    viewer_obj = None
    for idx, p in enumerate(state["players"]):
        is_self = p["id"] == viewer_id
        if is_self:
            viewer_obj = p
        p_view: dict[str, Any] = {
            "id": p["id"],
            "name": p["name"],
            "is_human": p["is_human"],
            "model": p["model"],
            "sane_tokens": p["sane_tokens"],
            "insane_tokens": p["insane_tokens"],
            "active": p["active"],
            "protected": p["protected"],
            "elimination_immune": p["elimination_immune"],
            "is_insane": is_player_insane(p),
            "insane_discard_count": insane_discard_count(p),
            "discards": [card_info(c, tid) for c in p["discards"]],
            "discard_sum": discard_value_sum(p),
            "hand_count": len(p["hand"]),
            "is_current_turn": idx == state["current_player_idx"] and not reveal_all,
        }
        if is_self or reveal_all:
            p_view["hand"] = [card_info(c, tid) for c in p["hand"]]
        players_view.append(p_view)

    current_player = state["players"][state["current_player_idx"]]
    is_my_turn = current_player["id"] == viewer_id and state["phase"] in (
        "awaiting_move",
        "awaiting_rlyeh_decision",
        "awaiting_tillinghast_redistribute",
    )

    view: dict[str, Any] = {
        "match_id": state["match_id"],
        "theme": tid,
        "themes": themes.get_all_themes_payload(),
        "viewer_id": viewer_id,
        "sanity_check_stop_on_insane": state.get("sanity_check_stop_on_insane", True),
        "round": state["round"],
        "turn_number": state["turn_number"],
        "phase": state["phase"],
        "status_banner": state["status_banner"],
        "current_player_id": current_player["id"],
        "current_player_name": current_player["name"],
        "is_your_turn": is_my_turn,
        "deck_count": len(state["deck"]),
        "deck_face_up": state["deck_face_up"],
        "deck_top_card": card_info(state["deck"][-1], tid) if (state["deck_face_up"] and state["deck"]) else None,
        "stowaway_eggs_available": state["stowaway_eggs_available"],
        "rlyeh_owner": state["rlyeh_owner"],
        "players": players_view,
        "your_hand": [card_info(c, tid) for c in viewer_obj["hand"]] if viewer_obj else [],
        "your_private_notes": viewer_obj["private_notes"] if viewer_obj else [],
        "legal_moves": compute_legal_moves(state, viewer_id) if is_my_turn else [],
        "pending_tillinghast": state["pending_tillinghast"]
        if (is_my_turn and state["phase"] == "awaiting_tillinghast_redistribute")
        else None,
        "public_log": state["public_log"][-40:],
        "round_result": state["round_result"],
        "match_winner": state["match_winner"],
        "presentation": state.get("presentation"),
        "catalog": themes.get_catalog(tid),
        "default_cpus": theme_data["meta"]["default_cpus"],
        "updated_at": state["updated_at"],
    }
    return view


def build_compact_cpu_view(state: dict[str, Any], viewer_id: str) -> dict[str, Any]:
    """Ultra-compact (~150-250 token), strictly leak-proof view for CPU subagents."""
    tid = state_theme(state)
    viewer = get_player(state, viewer_id)
    current = state["players"][state["current_player_idx"]]
    is_my_turn = current["id"] == viewer_id and state["phase"] in (
        "awaiting_move",
        "awaiting_rlyeh_decision",
        "awaiting_tillinghast_redistribute",
    )

    players_compact = []
    for p in state["players"]:
        discards_short = [f"{card_info(c, tid)['value']}:{c}" for c in p["discards"]]
        flags = []
        if not p["active"]:
            flags.append("OUT")
        if p["protected"]:
            flags.append("PROT")
        if p["elimination_immune"]:
            flags.append("IMMUNE")
        if is_player_insane(p):
            flags.append(f"INSANE({insane_discard_count(p)})")
        if state["rlyeh_owner"] == p["id"]:
            flags.append("RLYEH")
        players_compact.append(
            {
                "id": p["id"],
                "name": p["name"],
                "tok": f"S{p['sane_tokens']}/I{p['insane_tokens']}",
                "flags": flags,
                "discards": discards_short,
            }
        )

    hand_compact = []
    for cid in viewer["hand"]:
        info = card_info(cid, tid)
        entry: dict[str, Any] = {
            "id": cid,
            "val": info["value"],
            "name": info["name"],
            "insane_card": info["is_insane"],
            "sane": info["sane_summary"],
        }
        if info.get("insane_summary") and is_player_insane(viewer):
            entry["insane"] = info["insane_summary"]
        hand_compact.append(entry)

    # Pre-compute unseen card counts by value (strictly from public discards + viewer's own hand; zero leakage!)
    unseen_counts: Counter[int] = Counter()
    for cid, info in themes.get_catalog(tid).items():
        if info.get("set_aside_special") and state["stowaway_eggs_available"]:
            continue
        unseen_counts[info["value"]] += info["count"]
    for p in state["players"]:
        for cid in p["discards"]:
            unseen_counts[card_info(cid, tid)["value"]] -= 1
    for cid in viewer["hand"]:
        unseen_counts[card_info(cid, tid)["value"]] -= 1
    unseen_by_val = {str(v): max(0, unseen_counts[v]) for v in range(9)}

    compact: dict[str, Any] = {
        "you": viewer_id,
        "round": state["round"],
        "phase": state["phase"],
        "deck_left": len(state["deck"]),
        "top_card": f"{card_info(state['deck'][-1], tid)['value']}:{state['deck'][-1]}"
        if (state["deck_face_up"] and state["deck"])
        else None,
        "eggs_avail": state["stowaway_eggs_available"],
        "unseen_by_val": unseen_by_val,
        "players": players_compact,
        "your_hand": hand_compact,
        "notes": [n["text"] for n in viewer["private_notes"]],
        "recent_log": [
            e["text"]
            for e in state["public_log"]
            if e.get("round") == state["round"] and e.get("kind") != "banter"
        ],
        "legal_moves": compute_legal_moves(state, viewer_id) if is_my_turn else [],
    }
    if is_my_turn and state["phase"] == "awaiting_tillinghast_redistribute" and state["pending_tillinghast"]:
        pt = state["pending_tillinghast"]
        compact["tillinghast"] = {
            "targets": [{"id": t["player_id"], "name": t["name"], "had": f"{t['original_card']['value']}:{t['original_card']['id']}"} for t in pt["targets"]],
            "pool": [f"{card_info(c, tid)['value']}:{c}" for c in pt["pool"]],
        }
    return compact


def advance_until_input(state: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    guard = 0
    while state["phase"] == "turn_start" and guard < 16:
        guard += 1
        steps.append(start_turn(state))
    return steps


def _build_step_response(state: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    cur = state["players"][state["current_player_idx"]]
    waiting_phases = (
        "awaiting_move",
        "awaiting_rlyeh_decision",
        "awaiting_tillinghast_redistribute",
    )
    resp: dict[str, Any] = {
        "ok": True,
        "round": state["round"],
        "phase": state["phase"],
        "current_player_id": cur["id"],
        "awaiting": (
            "cpu"
            if (state["phase"] in waiting_phases and not cur["is_human"])
            else "human"
        ),
    }
    if resp["awaiting"] == "cpu":
        resp["next_cpu_view"] = build_compact_cpu_view(state, cur["id"])
    if extra:
        resp.update(extra)
    return resp


def main() -> None:
    parser = argparse.ArgumentParser(description="《年终述职》 (Year-End Review) Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-lobby")

    p_new = sub.add_parser("new-match")
    p_new.add_argument("--config", default=None, help="JSON config string")
    p_new.add_argument("--config-file", default=None, help="Path to JSON config file")
    p_new.add_argument("--seed", type=int, default=None)

    sub.add_parser("start-turn")

    p_view = sub.add_parser("get-view")
    p_view.add_argument("--player", required=True)
    p_view.add_argument("--full", action="store_true")

    p_step = sub.add_parser("step", help="Apply a move, advance turns, and return compact next CPU view in one call")
    p_step.add_argument("--player", required=True)
    p_step.add_argument("--move", default=None, help="JSON move string")
    p_step.add_argument("--move-file", default=None, help="Path to JSON move file")
    p_step.add_argument("--move-b64", default=None, help="Base64-encoded UTF-8 JSON move string")

    sub.add_parser("next-round")

    p_status = sub.add_parser("set-status")
    p_status.add_argument("--text", required=True)

    args = parser.parse_args()

    if args.cmd == "init-lobby":
        res = init_lobby_view()
        print(json.dumps({"ok": True, "phase": res["phase"]}))
        return

    if args.cmd == "new-match":
        if args.config_file:
            cfg = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
        else:
            cfg = json.loads(args.config or "{}")
        state = create_match(cfg, seed=args.seed)
        advance_until_input(state)
        save_game_state(state)
        print(
            json.dumps(
                _build_step_response(
                    state,
                    {
                        "match_id": state["match_id"],
                        "players": [
                            {"id": p["id"], "name": p["name"], "model": p["model"]}
                            for p in state["players"]
                        ],
                    },
                ),
                separators=(",", ":"),
                ensure_ascii=False,
            )
        )
        return

    state = read_game_state()

    if args.cmd == "start-turn":
        res = start_turn(state)
        save_game_state(state)
        print(json.dumps(res, indent=2))
    elif args.cmd == "get-view":
        if args.full:
            view = build_player_view(state, args.player)
            out = {k: v for k, v in view.items() if k not in ("catalog", "default_cpus")}
            print(json.dumps(out, indent=2))
        else:
            print(json.dumps(build_compact_cpu_view(state, args.player), separators=(",", ":"), ensure_ascii=False))
    elif args.cmd == "step":
        if args.move_b64:
            move = json.loads(base64.b64decode(args.move_b64).decode("utf-8"))
        elif args.move_file:
            move = json.loads(Path(args.move_file).read_text(encoding="utf-8"))
        elif args.move:
            move = json.loads(args.move)
        else:
            print(json.dumps({"ok": False, "error": "Provide --move, --move-file, or --move-b64"}))
            sys.exit(1)
        res = apply_move(state, args.player, move)
        if not res.get("ok"):
            print(json.dumps(res, separators=(",", ":"), ensure_ascii=False))
            return
        advance_until_input(state)
        save_game_state(state)
        print(json.dumps(_build_step_response(state), separators=(",", ":"), ensure_ascii=False))
    elif args.cmd == "next-round":
        if state["phase"] != "round_over":
            print(json.dumps({"ok": False, "error": f"Cannot start next round in phase '{state['phase']}'"}))
            sys.exit(1)
        start_new_round(state)
        advance_until_input(state)
        save_game_state(state)
        print(json.dumps(_build_step_response(state), separators=(",", ":"), ensure_ascii=False))
    elif args.cmd == "set-status":
        state["status_banner"] = args.text
        save_game_state(state)
        print(json.dumps({"ok": True}))


if __name__ == "__main__":
    main()
