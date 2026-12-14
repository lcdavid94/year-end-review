import random
import unittest

import engine
import referee_runner as rr
from rl import rule_policy
from game_session import GameSession, SeatError
from test_referee_runner import _invoke_handler, _seated_game


def _seats(n: int, model: str = "nn_easy") -> list[dict]:
    return [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": model} for i in range(1, n + 1)]


def _play_out(state: dict, rng: random.Random, max_steps: int = 5000) -> None:
    """Play a match to the end with the rule bot in every seat, failing on any rejected move."""
    for _ in range(max_steps):
        if state["phase"] == "match_over":
            return
        if state["phase"] == "round_over":
            engine.start_new_round(state)
            continue
        engine.advance_until_input(state)
        if state["phase"] in ("round_over", "match_over"):
            continue
        pid = state["players"][state["current_player_idx"]]["id"]
        move = rule_policy.choose_move(state, pid, rng)
        res = engine.apply_move(state, pid, move)
        if not res.get("ok"):
            raise AssertionError(f"rule bot move rejected: {move} -> {res}")
    raise AssertionError("match did not finish")


class TestEngineTableSizes(unittest.TestCase):
    def test_three_to_six_seats_are_accepted_and_others_refused(self) -> None:
        for n in range(engine.MIN_SEATS, engine.MAX_SEATS + 1):
            state = engine.create_match({"seats": _seats(n)}, seed=n)
            self.assertEqual(len(state["players"]), n)
            self.assertTrue(all(len(p["hand"]) == 1 for p in state["players"]))
            self.assertEqual(len(state["deck"]), 26 - 1 - n)
        for n in (2, 7):
            with self.assertRaises(ValueError):
                engine.create_match({"seats": _seats(n)}, seed=1)

    def test_rule_bot_finishes_matches_at_every_table_size(self) -> None:
        for n in range(engine.MIN_SEATS, engine.MAX_SEATS + 1):
            for seed in range(4):
                state = engine.create_match({"seats": _seats(n), "shuffle_seats": True, "random_start": True}, seed=seed)
                _play_out(state, random.Random(seed))
                self.assertTrue(state["match_winner"]["ids"])


class TestAIModels(unittest.TestCase):
    def test_only_the_nn_difficulties_are_ai_seat_options(self) -> None:
        # The temporary rule-bot seat option is gone; an old "rule" value falls back to the default difficulty.
        self.assertEqual(rr.normalize_model("rule"), "nn_easy")
        session = GameSession()
        session.fill_open_seats_with_ai()
        with self.assertRaises(SeatError):
            session.configure_seat(1, model="rule")


class TestSessionPlayerCount(unittest.TestCase):
    def test_count_grows_with_open_seats_and_shrinks_removing_players(self) -> None:
        session = GameSession()
        self.assertEqual(len(session.seats), engine.DEFAULT_SEATS)
        token, pid = session.join("小李")
        self.assertEqual(pid, "p2")

        session.set_player_count(6)
        self.assertEqual([s["id"] for s in session.seats], ["p1", "p2", "p3", "p4", "p5", "p6"])
        self.assertEqual([s["kind"] for s in session.seats[4:]], ["open", "open"])

        session.set_player_count(3)
        self.assertEqual(len(session.seats), 3)
        self.assertEqual(session.player_id_for_token(token), "p2")
        session.set_player_count(engine.MIN_SEATS)

        # Shrinking past a friend's seat removes them.
        session2 = GameSession()
        session2.set_player_count(5)
        session2.fill_open_seats_with_ai()
        session2.configure_seat(4, "open")
        token5, pid5 = session2.join("小赵")
        self.assertEqual(pid5, "p5")
        session2.set_player_count(4)
        self.assertIsNone(session2.player_id_for_token(token5))
        session2.set_player_count(5)
        self.assertEqual(session2.seats[4]["kind"], "open")

    def test_invalid_counts_and_mid_match_changes_are_refused(self) -> None:
        session = GameSession()
        for bad in (2, 7, "5", True, None, 4.0):
            with self.assertRaises(SeatError):
                session.set_player_count(bad)
        session.fill_open_seats_with_ai()
        session.begin_match("zh")
        with self.assertRaises(SeatError):
            session.set_player_count(5)

    def test_ai_seats_keep_the_chosen_model_at_any_table_size(self) -> None:
        session = GameSession()
        session.set_player_count(5)
        session.fill_open_seats_with_ai()
        session.configure_seat(1, model="nn_hard")
        session.configure_seat(2, model="nn_medium")
        cfg = session.match_config("zh")
        self.assertEqual([s["model"] for s in cfg["seats"]], [None, "nn_hard", "nn_medium", "nn_easy", "nn_easy"])
        self.assertEqual([s["name"] for s in session.seats[1:]], ["张阿姨", "李哥", "赵总", "钱姐"])
        with self.assertRaises(SeatError):
            session.configure_seat(3, model="gpt")
        state = engine.create_match(cfg, seed=5)
        self.assertEqual([p["model"] for p in state["players"]], ["human", "nn_hard", "nn_medium", "nn_easy", "nn_easy"])

    def test_http_count_change_is_host_only(self) -> None:
        registry, gid, session, _queue = _seated_game()
        base = f"/api/games/{gid}"
        session.configure_seat(1, "open")
        guest = session.join("guest")[0]
        code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"count": 6}, guest)
        self.assertEqual(code, 403)
        code, body = _invoke_handler(registry, "POST", f"{base}/seats", {"count": 6}, session.host_token)
        self.assertEqual((code, body["ok"]), (200, True))
        code, view = _invoke_handler(registry, "GET", f"{base}/state", token=session.host_token)
        self.assertEqual(len(view["seats"]), 6)
        code, body = _invoke_handler(registry, "POST", f"{base}/seats", {"count": 9}, session.host_token)
        self.assertEqual(code, 409)


if __name__ == "__main__":
    unittest.main()
