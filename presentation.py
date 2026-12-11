#!/usr/bin/env python3
"""
Pure visual-beat projector & privacy filter for 《年终述职》.

Converts (pre_state, post_state, engine_events) into a list of paced visual beats:
    (beat_state, presentation_dict, pause_seconds, commit_flag)

Guarantees:
- Zero rule logic: only projects cosmetic previews from structured engine events.
- Strict privacy: never leaks hidden cards in speech bubbles or intermediate views.
- Viewer-aware: a beat's shared fields are what a bystander may see; anything only one player may see
  (a peeked card, "your turn") lives under `by_viewer[player_id]` and is merged in by `resolve_for_viewer`
  when that player's view is built. Never put private data in the shared fields.
- All text comes from themes/zh.json (no hardcoded UI strings).
"""

from __future__ import annotations

import copy
from typing import Any

import engine
import themes


def _card_bubble(card_id: str, tid: str, suffix: str = "") -> dict[str, str]:
    c = engine.card_info(card_id, tid)
    kind = "card-other_world" if c["is_insane"] else "card-arkham"
    if suffix:
        return {"kind": kind, "text": f"🃏 {c['value']}: {c['name']} ({suffix})"}
    tag = themes.load_theme(tid)["ui"]["type_other_world" if c["is_insane"] else "type_arkham"]
    return {"kind": kind, "text": f"🃏 {c['value']}: {c['name']} ({tag})"}


Dialogs = dict[str, dict[str, str]]


def resolve_for_viewer(pres: dict[str, Any] | None, viewer_id: str) -> dict[str, Any] | None:
    """Collapse a beat's presentation into what `viewer_id` may see."""
    if pres is None:
        return None
    out = {k: v for k, v in pres.items() if k != "by_viewer"}
    out.update((pres.get("by_viewer") or {}).get(viewer_id) or {})
    return out


def input_beat_pres(tid: str, player: dict[str, Any]) -> dict[str, Any]:
    """Beat that waits for `player` to act. The UI also gates input on the viewer's own is_your_turn,
    so `interactive` is safe to share; only the acting player gets the "your turn" ribbon."""
    pid = player["id"]
    pres: dict[str, Any] = {
        "interactive": bool(player["is_human"]),
        "hide_result_overlay": False,
        "active_actor_id": pid,
        "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
    }
    if player["is_human"]:
        pres["by_viewer"] = {pid: {"turn_ribbon": themes.t(tid, "beat_ribbon_your_turn")}}
    return pres


def _build_ask_dialogs(
    tid: str,
    actor_id: str,
    card_id: str,
    mode: str,
    guess: int | None,
) -> dict[str, dict[str, str]] | None:
    if card_id in ("investigators", "cultists"):
        if card_id == "cultists" and mode == "insane":
            txt = (
                themes.t(tid, "bubble_cultists_both", guess=guess)
                if guess is not None
                else themes.t(tid, "bubble_cultists_one")
            )
        else:
            txt = themes.t(tid, "bubble_guess", guess=guess)
        return {actor_id: {"kind": "ask", "text": txt}}
    if card_id in ("the_fed", "nightgaunt"):
        return {actor_id: {"kind": "ask", "text": themes.t(tid, "bubble_peek")}}
    if card_id == "deep_one" and mode == "insane":
        return {actor_id: {"kind": "ask", "text": themes.t(tid, "bubble_deep_one")}}
    if card_id == "the_boxer" or (card_id == "deep_one" and mode == "sane"):
        return {actor_id: {"kind": "ask", "text": themes.t(tid, "bubble_compare")}}
    return None


def _build_resolution_dialogs(
    tid: str,
    events: list[dict[str, Any]],
) -> tuple[Dialogs | None, dict[str, Dialogs]]:
    """Return (dialogs every bystander sees, {player_id: dialogs that player sees instead})."""
    immune_ids = {e["player_id"] for e in events if e["event"] == "immune_saved"}

    # Card 1: Guess
    guess_ev = next((e for e in events if e["event"] == "guess_result"), None)
    if guess_ev:
        target_id = guess_ev["target"]
        if target_id in immune_ids:
            return {target_id: {"kind": "secret", "text": themes.t(tid, "bubble_immune")}}, {}
        if guess_ev["hit"]:
            return {target_id: {"kind": "yes", "text": themes.t(tid, "bubble_hit")}}, {}
        return {target_id: {"kind": "no", "text": themes.t(tid, "bubble_miss")}}, {}

    # Card 2: Peek (strict privacy: ONLY the peeking player sees the actual card)
    peek_ev = next((e for e in events if e["event"] == "peek"), None)
    if peek_ev:
        target_id = peek_ev["target"]
        shared = {target_id: {"kind": "secret", "text": themes.t(tid, "bubble_peeked")}}
        return shared, {peek_ev["actor"]: {target_id: _card_bubble(peek_ev["card_id"], tid)}}

    # Card 3: Compare (strict privacy: each participant sees the other's card; bystanders only see the
    # loser's card, and only if the loser was actually eliminated (not immune-saved!))
    cmp_ev = next((e for e in events if e["event"] == "compare"), None)
    if cmp_ev:
        actor_id = cmp_ev["actor"]
        target_id = cmp_ev["target"]
        loser = cmp_ev["loser"]
        private = {
            actor_id: {target_id: _card_bubble(cmp_ev["target_card"], tid)},
            target_id: {actor_id: _card_bubble(cmp_ev["actor_card"], tid)},
        }
        out_label = themes.load_theme(tid)["ui"]["badge_out"]
        if loser and loser not in immune_ids:
            loser_card = cmp_ev["target_card"] if loser == target_id else cmp_ev["actor_card"]
            return {loser: _card_bubble(loser_card, tid, suffix=out_label)}, private
        if loser and loser in immune_ids:
            return {loser: {"kind": "secret", "text": themes.t(tid, "bubble_immune")}}, private
        return {target_id: {"kind": "secret", "text": themes.t(tid, "bubble_tie")}}, private

    # Card 3 (Insane Deep One): eliminates a Sane target outright, no cards revealed in the bubble.
    play_ev = next((e for e in events if e["event"] == "card_played"), None)
    if play_ev and play_ev["card_id"] == "deep_one" and play_ev["mode"] == "insane" and play_ev["target_id"]:
        target_id = play_ev["target_id"]
        if target_id in immune_ids:
            return {target_id: {"kind": "secret", "text": themes.t(tid, "bubble_immune")}}, {}
        if any(e["event"] == "eliminated" and e["player_id"] == target_id for e in events):
            return {target_id: {"kind": "yes", "text": themes.t(tid, "bubble_deep_one_out")}}, {}

    return None, {}


def project_turn_start_beats(
    pre_state: dict[str, Any],
    post_state: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any], float, bool]]:
    """Build paced visual beats for a single `engine.start_turn()` or `apply_rlyeh_decision()` call."""
    tid = engine.state_theme(post_state)
    beats: list[tuple[dict[str, Any], dict[str, Any], float, bool]] = []
    if not events:
        if post_state["phase"] in ("round_over", "match_over"):
            beats.append((post_state, {"interactive": False, "hide_result_overlay": False}, 0.0, True))
        return beats

    working = copy.deepcopy(pre_state)
    is_end = post_state["phase"] in ("round_over", "match_over")

    # 1. Turn started beat
    turn_ev = next((e for e in events if e["event"] == "turn_started"), None)
    if turn_ev:
        pid = turn_ev["player_id"]
        p = engine.get_player(working, pid)
        p["protected"] = False
        working["status_banner"] = themes.t(tid, "beat_turn_start", name=p["name"])
        beats.append(
            (
                copy.deepcopy(working),
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": pid,
                    "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
                },
                1.2,
                False,
            )
        )

    # 2. R'lyeh prompt beat (stops immediately waiting for player's decision)
    rlyeh_ev = next((e for e in events if e["event"] == "rlyeh_prompt"), None)
    if rlyeh_ev:
        pid = rlyeh_ev["player_id"]
        p = engine.get_player(post_state, pid)
        beats.append((post_state, input_beat_pres(tid, p), 0.0, True))
        return beats

    # 3. Sanity check warning + card-by-card flips + result
    sc_ev = next((e for e in events if e["event"] == "sanity_check"), None)
    if sc_ev:
        pid = sc_ev["player_id"]
        req = sc_ev["required"]
        p = engine.get_player(working, pid)
        working["status_banner"] = themes.t(tid, "beat_sanity_warn", name=p["name"], required=req)
        beats.append(
            (
                copy.deepcopy(working),
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": None,
                    "sanity_check_id": pid,
                    "turn_ribbon": themes.t(tid, "beat_ribbon_sanity"),
                },
                1.6,
                False,
            )
        )

        for ev in events:
            if ev["event"] == "sanity_flip":
                cid = ev["card_id"]
                if working["deck"]:
                    working["deck"].pop()
                p["discards"].append(cid)
                ci = engine.card_info(cid, tid)
                if ev["is_insane"]:
                    tag_key = "beat_sanity_flip_immune" if ev["immune"] else "beat_sanity_flip_fail"
                else:
                    tag_key = "beat_sanity_flip_safe"
                working["status_banner"] = themes.t(
                    tid,
                    "beat_sanity_flip",
                    name=p["name"],
                    card=ci["name"],
                    val=ci["value"],
                    kind_tag=themes.t(tid, tag_key),
                )
                beats.append(
                    (
                        copy.deepcopy(working),
                        {
                            "interactive": False,
                            "hide_result_overlay": True,
                            "active_actor_id": None,
                            "sanity_check_id": pid,
                            "turn_ribbon": themes.t(tid, "beat_ribbon_sanity"),
                        },
                        1.6,
                        False,
                    )
                )

        sc_res = next((e for e in events if e["event"] == "sanity_result"), None)
        if sc_res and not sc_res["passed"]:
            # Reveal hand & eliminate (without showing round-end tokens/overlay yet!)
            elim_preview = copy.deepcopy(post_state)
            if is_end:
                for p_cur in elim_preview["players"]:
                    p_pre = engine.get_player(pre_state, p_cur["id"])
                    p_cur["sane_tokens"] = p_pre["sane_tokens"]
                    p_cur["insane_tokens"] = p_pre["insane_tokens"]
            elim_preview["status_banner"] = themes.t(tid, "beat_sanity_fail_elim", name=p["name"])
            beats.append(
                (
                    elim_preview,
                    {"interactive": False, "hide_result_overlay": True, "sanity_check_id": None},
                    2.4,
                    False,
                )
            )
            if is_end:
                beats.append((post_state, {"interactive": False, "hide_result_overlay": False}, 0.0, True))
            return beats
        elif sc_res and sc_res["passed"]:
            working["public_log"] = list(post_state["public_log"])
            working["status_banner"] = themes.t(tid, "beat_sanity_pass", name=p["name"])
            beats.append(
                (
                    copy.deepcopy(working),
                    {
                        "interactive": False,
                        "hide_result_overlay": True,
                        "active_actor_id": pid,
                        "sanity_check_id": pid,
                    },
                    1.2,
                    False,
                )
            )

    # 4. Round ended before draw (e.g. deck exhausted after sanity check)
    if is_end:
        beats.append((post_state, {"interactive": False, "hide_result_overlay": False}, 0.0, True))
        return beats

    # 5. Card drawn beat -> ready for human input or CPU think
    draw_ev = next((e for e in events if e["event"] == "card_drawn"), None)
    if draw_ev:
        pid = draw_ev["player_id"]
        p = engine.get_player(post_state, pid)
        if p["is_human"]:
            beats.append((post_state, input_beat_pres(tid, p), 0.0, True))
        else:
            draw_preview = copy.deepcopy(post_state)
            draw_preview["status_banner"] = themes.t(tid, "beat_draw", name=p["name"])
            beats.append(
                (
                    draw_preview,
                    {
                        "interactive": False,
                        "hide_result_overlay": True,
                        "active_actor_id": pid,
                        "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
                    },
                    1.0,
                    False,
                )
            )
    return beats


def project_move_beats(
    pre_state: dict[str, Any],
    post_state: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any], float, bool]]:
    """Build paced visual beats for a single `engine.apply_move()` call."""
    tid = engine.state_theme(post_state)
    beats: list[tuple[dict[str, Any], dict[str, Any], float, bool]] = []
    is_end = post_state["phase"] in ("round_over", "match_over")

    play_ev = next((e for e in events if e["event"] == "card_played"), None)
    if not play_ev:
        # Non-card phase (e.g., R'lyeh decision or Tillinghast redistribution)
        if any(e["event"] in ("sanity_check", "card_drawn") for e in events):
            return project_turn_start_beats(pre_state, post_state, events)
        beats.append((post_state, {"interactive": False, "hide_result_overlay": False}, 0.0 if is_end else 1.4, True))
        return beats

    actor_id = play_ev["player_id"]
    card_id = play_ev["card_id"]
    mode = play_ev["mode"]
    target_id = play_ev["target_id"]
    guess = play_ev["guess"]

    actor = engine.get_player(pre_state, actor_id)
    c_info = engine.card_info(card_id, tid)

    # Beat 1: Card played into discard zone (target not highlighted yet)
    play_preview = copy.deepcopy(pre_state)
    p_actor = engine.get_player(play_preview, actor_id)
    if card_id in p_actor["hand"]:
        p_actor["hand"].remove(card_id)
    p_actor["discards"].append(card_id)
    play_preview["status_banner"] = themes.t(tid, "beat_play", name=actor["name"], card=c_info["name"], val=c_info["value"])
    beats.append(
        (
            copy.deepcopy(play_preview),
            {
                "interactive": False,
                "hide_result_overlay": True,
                "active_actor_id": actor_id,
                "target_highlight_id": None,
                "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
            },
            1.4,
            False,
        )
    )

    # Beat 2: Target highlighted + Ask dialog bubble (if targeted)
    if target_id:
        target_player = engine.get_player(pre_state, target_id)
        ask_dialogs = _build_ask_dialogs(tid, actor_id, card_id, mode, guess)
        play_preview["status_banner"] = themes.t(
            tid,
            "beat_target",
            name=actor["name"],
            target=target_player["name"],
            card=c_info["name"],
            val=c_info["value"],
        )
        beats.append(
            (
                copy.deepcopy(play_preview),
                {
                    "interactive": False,
                    "hide_result_overlay": True,
                    "active_actor_id": actor_id,
                    "target_highlight_id": target_id,
                    "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
                    "seat_dialogs": ask_dialogs,
                },
                1.8,
                False,
            )
        )

    # Beat 3: Resolution beat (with structured animation triggers & privacy-filtered dialogs)
    had_elim = any(e["event"] == "eliminated" for e in events)
    res_dialogs, private_dialogs = _build_resolution_dialogs(tid, events)
    swap_ev = next((e for e in events if e["event"] == "swap"), None)
    d2d_ev = next((e for e in events if e["event"] == "deck_to_discard"), None)
    fd_ev = next((e for e in events if e["event"] == "forced_discard"), None)
    redraw_ev = next((e for e in events if e["event"] == "redraw"), None)

    res_preview = copy.deepcopy(post_state)
    if is_end:
        for p_cur in res_preview["players"]:
            p_pre = engine.get_player(pre_state, p_cur["id"])
            p_cur["sane_tokens"] = p_pre["sane_tokens"]
            p_cur["insane_tokens"] = p_pre["insane_tokens"]

    res_pres: dict[str, Any] = {
        "interactive": False,
        "hide_result_overlay": True,
        "active_actor_id": actor_id,
        "target_highlight_id": target_id,
        "turn_ribbon": themes.t(tid, "beat_ribbon_active"),
        "seat_dialogs": res_dialogs,
        "swap_pair": [swap_ev["a"], swap_ev["b"]] if swap_ev else None,
        "deck_to_discard_target": d2d_ev["target"] if d2d_ev else None,
        "forced_redraw_target": redraw_ev["target"] if (fd_ev and redraw_ev) else None,
        "redraw_from_aside": bool(redraw_ev and redraw_ev["source"] == "aside"),
    }
    if private_dialogs:
        res_pres["by_viewer"] = {pid: {"seat_dialogs": d} for pid, d in private_dialogs.items()}
    beats.append((res_preview, res_pres, 2.6 if had_elim else 1.8, False))

    if is_end:
        beats.append((post_state, {"interactive": False, "hide_result_overlay": False}, 0.0, True))
    elif post_state["phase"] in ("awaiting_move", "awaiting_tillinghast_redistribute"):
        cur = post_state["players"][post_state["current_player_idx"]]
        beats.append((post_state, input_beat_pres(tid, cur), 0.0, True))

    return beats
