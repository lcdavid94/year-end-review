"""Per-viewer privacy: with several human seats, no published view may show a player anything that
belongs to someone else (hands, peeked/compared cards, "your turn" prompts)."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine
from game_session import GameSession
import presentation
import referee_runner as rr
import themes

TID = themes.DEFAULT_THEME
SELF_BANNER_KEYS = (
    "your_turn_banner",
    "nightgaunt_extra_human_banner",
    "stowaway_human_banner",
    "tillinghast_human_banner",
)
SELF_BANNERS = {themes.t(TID, k) for k in SELF_BANNER_KEYS}
YOUR_TURN_RIBBON = themes.t(TID, "beat_ribbon_your_turn")
OUT_LABEL = themes.load_theme(TID)["ui"]["badge_out"]
WAITING = ("awaiting_move", "awaiting_rlyeh_decision", "awaiting_tillinghast_redistribute")


def _all_human_match(seed: int) -> dict:
    state = engine.create_match({"cpus": engine.DEFAULT_CPUS}, seed=seed)
    for p in state["players"]:
        p["is_human"] = True
    return state


# Every (card, mode) the rules allow, plus the input phases that carry private prompts. The seeded random
# matches below must reach all of them, so a coverage gap fails loudly instead of passing vacuously.
REQUIRED_PLAYS = {(c["id"], "sane") for c in themes.load_theme(TID)["cards"]} | {
    (c["id"], "insane") for c in themes.load_theme(TID)["cards"] if c.get("insane_text")
}
REQUIRED_PHASES = {"awaiting_move", "awaiting_rlyeh_decision", "awaiting_tillinghast_redistribute"}
PRIVACY_SEEDS = range(40)


def _random_move(state: dict, pid: str, rng: random.Random) -> dict:
    """Uniformly random legal move (any card, either mode, any target/guess)."""
    legal = engine.compute_legal_moves(state, pid)
    phase = state["phase"]
    if phase == "awaiting_rlyeh_decision":
        return {"end_round": rng.random() < 0.5}
    if phase == "awaiting_tillinghast_redistribute":
        spec = legal[0]
        pool = list(spec["pool"])
        rng.shuffle(pool)
        return {"assignments": {t: pool[i] for i, t in enumerate(spec["targets"]) if i < len(pool)}}
    m = rng.choice(legal)
    return {
        "card_id": m["card_id"],
        "mode": m["mode"],
        "target": rng.choice(m.get("valid_targets") or [None]),
        "guess": rng.choice(m.get("guess_options") or [None]),
    }


def _allowed_card_bubbles(viewer: str, events: list[dict]) -> set[str]:
    """Seats whose real card `viewer` may see in a bubble because of this step's events."""
    allowed: set[str] = set()
    for e in events:
        if e["event"] == "peek" and e["actor"] == viewer:
            allowed.add(e["target"])
        if e["event"] == "compare" and viewer in (e["actor"], e["target"]):
            allowed.add(e["target"] if viewer == e["actor"] else e["actor"])
    return allowed


class TestPerViewerPrivacy(unittest.TestCase):
    def _check_views(self, session: GameSession, beat_state: dict, events: list[dict], stats: dict) -> None:
        ids = [p["id"] for p in beat_state["players"]]
        reveal_all = beat_state["phase"] in ("round_over", "match_over")
        self.assertEqual(set(session.views), set(ids))
        for viewer in ids:
            view = session.get_view(viewer)
            self.assertEqual(view["viewer_id"], viewer)
            me = engine.get_player(beat_state, viewer)
            self.assertEqual([c["id"] for c in view["your_hand"]], me["hand"])
            for pv in view["players"]:
                if pv["id"] != viewer and not reveal_all:
                    self.assertNotIn("hand", pv, f"{viewer} sees {pv['id']}'s hand")

            if view["status_banner"] in SELF_BANNERS:
                cur = beat_state["players"][beat_state["current_player_idx"]]
                self.assertEqual(cur["id"], viewer, f"{viewer} got another player's 'your turn' banner")
                stats["self_banners"].add(view["status_banner"])

            pres = view.get("presentation") or {}
            self.assertNotIn("by_viewer", pres, "unresolved per-viewer data leaked into a view")
            if pres.get("turn_ribbon") == YOUR_TURN_RIBBON:
                self.assertEqual(pres.get("active_actor_id"), viewer)

            allowed = _allowed_card_bubbles(viewer, events)
            for seat, bubble in (pres.get("seat_dialogs") or {}).items():
                if not bubble["text"].startswith("🃏") or OUT_LABEL in bubble["text"]:
                    continue  # not a card, or a public elimination reveal
                self.assertIn(seat, allowed, f"{viewer} sees {seat}'s card: {bubble['text']}")
                stats["private_bubbles"] += 1

        # The waiting player's own view, and only theirs, offers moves.
        if beat_state["phase"] in WAITING:
            cur_id = beat_state["players"][beat_state["current_player_idx"]]["id"]
            for viewer in ids:
                self.assertEqual(bool(session.get_view(viewer)["legal_moves"]), viewer == cur_id)

    def test_seeded_matches_never_leak_across_viewers(self) -> None:
        stats = {"self_banners": set(), "private_bubbles": 0, "beats": 0}
        plays: set[tuple[str, str]] = set()
        phases: set[str] = set()
        for seed in PRIVACY_SEEDS:
            rng = random.Random(seed)
            state = _all_human_match(seed)
            session = GameSession()
            for _ in range(600):
                phase = state["phase"]
                phases.add(phase)
                if phase == "match_over":
                    break
                if phase == "round_over":
                    engine.start_new_round(state)
                    continue
                pre = copy.deepcopy(state)
                if phase == "turn_start":
                    res = engine.start_turn(state)
                    beats = presentation.project_turn_start_beats(pre, state, res.get("events") or [])
                else:
                    pid = state["players"][state["current_player_idx"]]["id"]
                    res = engine.apply_move(state, pid, _random_move(state, pid, rng))
                    self.assertTrue(res.get("ok"), res)
                    beats = presentation.project_move_beats(pre, state, res.get("events") or [])
                events = res.get("events") or []
                plays.update((e["card_id"], e["mode"]) for e in events if e["event"] == "card_played")
                for beat_state, pres, _pause, _commit in beats:
                    session.publish(beat_state, pres)
                    self._check_views(session, beat_state, events, stats)
                    stats["beats"] += 1
            self.assertEqual(state["phase"], "match_over", f"seed {seed} did not finish")
        # Guard against a vacuous pass: the scenarios must actually exercise every private path.
        self.assertEqual(REQUIRED_PLAYS - plays, set(), "cards/modes never played")
        self.assertEqual(REQUIRED_PHASES - phases, set(), "input phases never reached")
        self.assertEqual(SELF_BANNERS - stats["self_banners"], set(), "private prompts never shown")
        self.assertGreater(stats["private_bubbles"], 0, stats)


class TestPeekAndCompareBubbles(unittest.TestCase):
    def test_peek_card_only_for_peeker(self) -> None:
        events = [{"event": "peek", "actor": "a", "target": "b", "card_id": "the_boxer"}]
        shared, private = presentation._build_resolution_dialogs(TID, events)
        self.assertFalse(shared["b"]["text"].startswith("🃏"))
        self.assertEqual(set(private), {"a"})
        self.assertTrue(private["a"]["b"]["text"].startswith("🃏"))

    def test_compare_cards_only_for_participants(self) -> None:
        events = [
            {"event": "compare", "actor": "a", "target": "b", "actor_card": "the_boxer",
             "target_card": "the_urchin", "loser": None},
        ]
        shared, private = presentation._build_resolution_dialogs(TID, events)
        self.assertFalse(any(d["text"].startswith("🃏") for d in shared.values()))
        self.assertEqual(set(private), {"a", "b"})
        self.assertIn("b", private["a"])
        self.assertIn("a", private["b"])

    def test_resolve_for_viewer_merges_only_own_overrides(self) -> None:
        pres = {"turn_ribbon": "x", "by_viewer": {"a": {"turn_ribbon": "mine"}}}
        self.assertEqual(presentation.resolve_for_viewer(pres, "a"), {"turn_ribbon": "mine"})
        self.assertEqual(presentation.resolve_for_viewer(pres, "b"), {"turn_ribbon": "x"})
        self.assertIsNone(presentation.resolve_for_viewer(None, "a"))


class TestSessionPerViewer(unittest.TestCase):
    def _two_human_state(self) -> dict:
        state = engine.create_match({"cpus": engine.DEFAULT_CPUS}, seed=7)
        state["players"][2]["is_human"] = True  # cpu-2 becomes a second human seat
        engine.advance_until_input(state)
        return state

    def test_views_exist_only_for_humans_and_unknown_viewer_gets_none(self) -> None:
        session = GameSession()
        self.assertEqual(session.get_view("anyone")["phase"], "lobby")
        state = self._two_human_state()
        session.publish(state, None)
        self.assertEqual(set(session.views), {"human", "cpu-2"})
        self.assertIsNone(session.get_view("cpu-1"))
        self.assertIsNone(session.get_view("stranger"))
        self.assertEqual(session.get_view("human")["viewer_id"], "human")

    def test_moves_only_from_the_current_human(self) -> None:
        session = GameSession()
        state = self._two_human_state()
        session.set_live_state(state)
        session.publish(state, None, commit=True)
        cur = state["players"][state["current_player_idx"]]["id"]
        self.assertEqual(cur, "human")
        move = rr.build_fallback_move(state, "human")
        ok, err = session.validate_human_move(move, "cpu-2")
        self.assertFalse(ok)
        self.assertIn("not your turn", err)
        ok, err = session.validate_human_move(move, "human")
        self.assertTrue(ok, err)

    def test_waiting_player_is_told_it_is_not_their_turn_even_while_a_move_is_pending(self) -> None:
        session = GameSession()
        state = self._two_human_state()
        session.set_live_state(state)
        session.publish(state, None, commit=True)
        ok, err = session.validate_human_move(rr.build_fallback_move(state, "human"), "human")
        self.assertTrue(ok, err)
        ok, err = session.validate_human_move(rr.build_fallback_move(state, "human"), "cpu-2")
        self.assertFalse(ok)
        self.assertIn("not your turn", err)

    def test_referee_drops_moves_without_a_player_id(self) -> None:
        ctrl = rr.RefereeController(agent_factory=lambda *_: None, log_fn=lambda _m: None, pace_scale=0.0)
        ctrl.state = self._two_human_state()
        coro = ctrl.handle_event({"type": "human_move", "payload": {"card_id": "x"}})
        with self.assertRaises(StopIteration) as stop:
            coro.send(None)
        self.assertFalse(stop.exception.value["ok"])
        self.assertIn("player_id", stop.exception.value["error"])

    def test_errors_only_shown_to_their_player(self) -> None:
        session = GameSession()
        session.publish(self._two_human_state(), None)
        v_before = session.get_view("human")["state_version"]
        session.publish_error("bad move", "cpu-2")
        self.assertEqual(session.get_view("cpu-2")["last_error"], "bad move")
        self.assertIsNone(session.get_view("human")["last_error"])
        self.assertGreater(session.get_view("human")["state_version"], v_before)


if __name__ == "__main__":
    unittest.main()
