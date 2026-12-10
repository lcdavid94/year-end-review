import json
from pathlib import Path
import tempfile
import unittest

import engine
import referee_runner as rr


def _run(coro):
    """Run a pure-Python coroutine without opening an OS socketpair event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestRefereeRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.state_path = self.tmp_dir / "game_state.json"
        self.human_view_path = self.tmp_dir / "human_view.json"
        self.inbox_path = self.tmp_dir / "event_inbox.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_controller(self, agent_factory) -> rr.RefereeController:
        return rr.RefereeController(
            agent_factory=agent_factory,
            log_fn=lambda _msg: None,
            state_path=self.state_path,
            human_view_path=self.human_view_path,
            inbox_path=self.inbox_path,
            cpu_timeout_s=None,
            poll_interval_s=0.01,
            pace_scale=0.0,
        )

    def test_new_game_spawns_cpus_and_preserves_privacy(self) -> None:
        spawned: list[tuple[str, str]] = []

        def factory(player_id: str, model: str):
            spawned.append((player_id, model))

            async def call_turn(view: dict):
                for p in view["players"]:
                    self.assertNotIn("hand", p)
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        resp = _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=42,
            )
        )

        self.assertEqual(len(spawned), 3)
        self.assertEqual(resp["awaiting"], "human")
        self.assertTrue(self.human_view_path.exists())
        hv = json.loads(self.human_view_path.read_text(encoding="utf-8"))
        self.assertEqual(hv["round"], 1)

    def test_human_move_drives_round_forward(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_new",
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=7,
            )
        )

        hv = json.loads(self.human_view_path.read_text(encoding="utf-8"))
        if hv["phase"] == "awaiting_move" and hv["is_your_turn"]:
            legal = hv["legal_moves"][0]
            human_move = {
                "card_id": legal["card_id"],
                "mode": legal["mode"],
                "target": legal["valid_targets"][0] if legal["valid_targets"] else None,
                "guess": legal["guess_options"][0] if legal["guess_options"] else None,
            }
            resp = _run(
                ctrl.handle_event(
                    {"event_id": "evt_hm", "type": "human_move", "payload": human_move}
                )
            )
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["awaiting"], "human")

    def test_never_auto_advances_round_over(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=11,
            )
        )

        state = engine.read_game_state(self.state_path)
        engine.resolve_round_end(state, "Test round end", forced_winner_id="human")
        engine.save_game_state(state, self.state_path, self.human_view_path)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["phase"], "round_over")
        self.assertEqual(resp["awaiting"], "human")
        self.assertEqual(resp["round"], 1)

        resp2 = _run(ctrl.handle_event({"event_id": "evt_2", "type": "next_round", "payload": {}}))
        self.assertEqual(resp2["round"], 2)
        self.assertEqual(resp2["awaiting"], "human")

    def test_return_lobby_clears_cpus_and_resets_view(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=5,
            )
        )
        self.assertEqual(len(ctrl.cpu_agents), 3)

        resp = _run(ctrl.handle_event({"event_id": "evt_lobby", "type": "return_lobby", "payload": {}}))
        self.assertEqual(resp["phase"], "lobby")
        self.assertEqual(len(ctrl.cpu_agents), 0)
        hv = json.loads(self.human_view_path.read_text(encoding="utf-8"))
        self.assertEqual(hv["phase"], "lobby")

    def test_illegal_move_falls_back_cleanly(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return {
                    "card_id": "nonexistent_card",
                    "mode": "sane",
                    "target": None,
                    "guess": None,
                }

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=3)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")

    def test_build_fallback_move_all_phases(self) -> None:
        rlyeh_mv = rr.build_fallback_move({"phase": "awaiting_rlyeh_decision", "legal_moves": []})
        self.assertIs(rlyeh_mv["end_round"], False)

        till_mv = rr.build_fallback_move(
            {
                "phase": "awaiting_tillinghast_redistribute",
                "legal_moves": [
                    {
                        "action": "tillinghast_redistribute",
                        "targets": ["cpu-2", "human"],
                        "pool": ["nurse", "investigator", "the_sailor"],
                    }
                ],
            }
        )
        self.assertEqual(till_mv["assignments"], {"cpu-2": "nurse", "human": "investigator"})

        move_mv = rr.build_fallback_move(
            {
                "phase": "awaiting_move",
                "legal_moves": [
                    {"card_id": "the_dilettante", "mode": "sane", "valid_targets": [], "guess_options": []},
                    {"card_id": "investigator", "mode": "sane", "valid_targets": ["human"], "guess_options": [0, 2, 5]},
                ],
            }
        )
        self.assertEqual(move_mv["card_id"], "investigator")
        self.assertEqual(move_mv["target"], "human")
        self.assertEqual(move_mv["guess"], 5)

    def test_poll_once_reads_inbox_and_deduplicates(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        self.assertIsNone(_run(ctrl.poll_once()))

        engine.write_json_atomic(
            self.inbox_path,
            {
                "event_id": "poll_1",
                "type": "new_game",
                "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
            },
        )
        res1 = _run(ctrl.poll_once())
        self.assertIsNotNone(res1)
        self.assertEqual(ctrl.last_event_id, "poll_1")
        self.assertEqual(len(ctrl.cpu_agents), 3)

        self.assertIsNone(_run(ctrl.poll_once()))

        engine.write_json_atomic(
            self.inbox_path,
            {"event_id": "poll_2", "type": "return_lobby", "payload": {}},
        )
        res2 = _run(ctrl.poll_once())
        self.assertEqual(res2["phase"], "lobby")
        self.assertEqual(ctrl.last_event_id, "poll_2")
        self.assertEqual(len(ctrl.cpu_agents), 0)

    def test_paced_targeted_move_publishes_exact_target_highlight_and_dialogs(self) -> None:
        published_beats: list[dict] = []

        def factory(player_id: str, model: str):
            async def call_turn(view: dict):
                return rr.build_fallback_move(view)

            return call_turn

        ctrl = self._make_controller(factory)
        orig_publish = ctrl._publish_beat

        def spy_publish(state, presentation, persist_game_state=False):
            published_beats.append(dict(presentation))
            return orig_publish(state, presentation, persist_game_state=persist_game_state)

        ctrl._publish_beat = spy_publish  # type: ignore[method-assign]

        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state["starting_player_idx"] = 0
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["investigators", "the_musician"]
        state["players"][3]["hand"] = ["the_boxer"]
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        res = _run(
            ctrl._apply_move_paced(
                state,
                "human",
                {"card_id": "investigators", "mode": "sane", "target": "cpu-3", "guess": 3},
            )
        )
        self.assertTrue(res["ok"])
        target_beats = [b for b in published_beats if b.get("target_highlight_id") is not None]
        self.assertGreaterEqual(len(target_beats), 2)
        for b in target_beats:
            self.assertEqual(b["target_highlight_id"], "cpu-3")
        self.assertTrue(any((b.get("seat_dialogs") or {}).get("human", {}).get("kind") == "ask" for b in target_beats))
        self.assertTrue(any((b.get("seat_dialogs") or {}).get("cpu-3", {}).get("kind") == "yes" for b in target_beats))


if __name__ == "__main__":
    unittest.main()
