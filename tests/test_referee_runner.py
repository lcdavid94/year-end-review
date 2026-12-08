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


def _pick_legal_move_from_prompt(prompt: str, banter: str = "Watch closely, investigator.") -> dict:
    """Parse the compact CPU view JSON embedded at the end of a turn prompt and pick a legal move."""
    json_str = prompt.splitlines()[-1]
    view = json.loads(json_str)
    move = rr.build_fallback_move(view)
    move["banter"] = banter
    return move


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
        )

    def test_new_game_spawns_cpus_and_preserves_privacy(self) -> None:
        spawned: list[tuple[str, str]] = []

        def factory(standing_prompt: str, role: str, model: str):
            spawned.append((role, model))

            async def call_turn(turn_prompt: str, schema: dict):
                view = json.loads(turn_prompt.splitlines()[-1])
                for p in view["players"]:
                    self.assertNotIn("hand", p)
                return _pick_legal_move_from_prompt(turn_prompt, banter="Proceeding cautiously.")

            return call_turn

        ctrl = self._make_controller(factory)
        resp = _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS},
                },
                seed=42,
            )
        )

        self.assertEqual(len(spawned), 3)
        self.assertEqual(resp["awaiting"], "human")
        self.assertTrue(self.human_view_path.exists())
        hv = json.loads(self.human_view_path.read_text(encoding="utf-8"))
        self.assertEqual(hv["round"], 1)

    def test_human_move_and_banter_preserved(self) -> None:
        expected_banter = "准点下班，绝不加班！"

        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                return _pick_legal_move_from_prompt(turn_prompt, banter=expected_banter)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_new",
                    "type": "new_game",
                    "payload": {"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS},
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

        hv_after = json.loads(self.human_view_path.read_text(encoding="utf-8"))
        log_texts = [entry["text"] for entry in hv_after["public_log"]]
        self.assertTrue(
            any(expected_banter in text for text in log_texts),
            f"Expected banter in public_log, got: {log_texts}",
        )

    def test_never_auto_advances_round_over(self) -> None:
        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                return _pick_legal_move_from_prompt(turn_prompt)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS},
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
        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                return _pick_legal_move_from_prompt(turn_prompt)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "event_id": "evt_1",
                    "type": "new_game",
                    "payload": {"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS},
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

    def test_illegal_move_retries_and_falls_back_cleanly(self) -> None:
        call_counts: dict[str, int] = {}

        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                call_counts[role] = call_counts.get(role, 0) + 1
                return {
                    "card_id": "nonexistent_card",
                    "mode": "sane",
                    "target": None,
                    "guess": None,
                    "banter": "Invalid move",
                }

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS}, seed=3)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")
        self.assertTrue(any(c >= 2 for c in call_counts.values()))

    def test_flash_error_falls_back_to_flash_lite(self) -> None:
        spawned_models: list[tuple[str, str]] = []

        def factory(standing_prompt: str, role: str, model: str):
            spawned_models.append((role, model))

            async def call_turn(turn_prompt: str, schema: dict):
                if model == "flash":
                    raise RuntimeError("503 No capacity available")
                return _pick_legal_move_from_prompt(turn_prompt, banter="Switching to a nimbler mind!")

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS}, seed=9)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")
        self.assertEqual(ctrl.cpu_configs["cpu-1"]["model"], "flash_lite")
        self.assertTrue(any(m == "flash_lite" for _, m in spawned_models))

    def test_timeout_nudges_same_agent_before_fallback(self) -> None:
        prompts_seen: list[tuple[str, str]] = []
        timed_out_once = {"cpu-1": False}

        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                prompts_seen.append((role, turn_prompt))
                if "cpu-1" in role and not timed_out_once["cpu-1"]:
                    timed_out_once["cpu-1"] = True
                    raise TimeoutError("simulated 10s timeout")
                return _pick_legal_move_from_prompt(turn_prompt, banter="Pardon the delay!")

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS}, seed=9)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")
        self.assertEqual(ctrl.cpu_configs["cpu-1"]["model"], "flash")
        cpu1_prompts = [p for r, p in prompts_seen if "cpu-1" in r]
        self.assertGreaterEqual(len(cpu1_prompts), 2)
        self.assertIn("10 seconds", cpu1_prompts[1])

    def test_missing_finish_retries_same_agent_without_downgrade(self) -> None:
        prompts_seen: list[tuple[str, str]] = []
        failed_once = {"cpu-1": False}

        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                prompts_seen.append((role, turn_prompt))
                if "cpu-1" in role and not failed_once["cpu-1"]:
                    failed_once["cpu-1"] = True
                    raise RuntimeError('agent "abc": the agent ended without calling finish')
                return _pick_legal_move_from_prompt(turn_prompt, banter="Calling finish now!")

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS}, seed=9)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        engine.save_game_state(state, self.state_path, self.human_view_path)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")
        # Stayed on flash — NOT downgraded to flash_lite
        self.assertEqual(ctrl.cpu_configs["cpu-1"]["model"], "flash")
        cpu1_prompts = [p for r, p in prompts_seen if "cpu-1" in r]
        self.assertGreaterEqual(len(cpu1_prompts), 2)
        self.assertIn("finish", cpu1_prompts[1].lower())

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
        def factory(standing_prompt: str, role: str, model: str):
            async def call_turn(turn_prompt: str, schema: dict):
                return _pick_legal_move_from_prompt(turn_prompt)

            return call_turn

        ctrl = self._make_controller(factory)
        self.assertIsNone(_run(ctrl.poll_once()))

        engine.write_json_atomic(
            self.inbox_path,
            {
                "event_id": "poll_1",
                "type": "new_game",
                "payload": {"human_name": "Investigator", "cpus": engine.DEFAULT_CPUS},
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


if __name__ == "__main__":
    unittest.main()
