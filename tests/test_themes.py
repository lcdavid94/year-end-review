import json
from pathlib import Path
import tempfile
import unittest

import engine
import referee_runner as rr
import themes


def _run(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestThemeAndRefereePrompts(unittest.TestCase):
    def test_zh_theme_completeness_and_27_cards(self) -> None:
        zh = themes.load_theme("zh")
        self.assertEqual(zh["id"], "zh")
        self.assertEqual(sum(c["count"] for c in zh["cards"]), 27)
        for c in zh["cards"]:
            self.assertTrue(c.get("name"), f"Missing name in card {c['id']}")
            self.assertTrue(c.get("flavor"), f"Missing flavor in card {c['id']}")
        self.assertTrue(zh["referee"].get("setting_intro"))
        self.assertTrue(zh["referee"].get("banter_instruction"))
        for cpu in zh["meta"]["default_cpus"]:
            self.assertGreaterEqual(len(cpu.get("voice_examples") or []), 2)

    def test_engine_uses_chinese_logs_and_catalog(self) -> None:
        st_zh = engine.create_match({}, seed=12)
        engine.advance_until_input(st_zh)
        view_zh = engine.build_player_view(st_zh, "human")
        self.assertEqual(view_zh["theme"], "zh")
        self.assertEqual(view_zh["catalog"]["cthulhu"]["name"], "辞职信")
        self.assertEqual(st_zh["players"][0]["name"], "老王")
        self.assertEqual(st_zh["players"][1]["name"], "张阿姨")
        self.assertIn("第 1 局开始", st_zh["public_log"][0]["text"])

    def test_referee_uses_english_prompts_with_chinese_banter_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            captured_standing: list[str] = []

            def factory(standing_prompt: str, role: str, model: str):
                captured_standing.append(standing_prompt)

                async def call_turn(turn_prompt: str, schema: dict):
                    self.assertIn("It is your turn", turn_prompt)
                    view = json.loads(turn_prompt.splitlines()[-1])
                    return rr.build_fallback_move(view, "zh")

                return call_turn

            ctrl = rr.RefereeController(
                agent_factory=factory,
                log_fn=lambda _m: None,
                state_path=tmp_dir / "state_zh.json",
                human_view_path=tmp_dir / "hv_zh.json",
                inbox_path=tmp_dir / "inbox_zh.json",
                cpu_timeout_s=None,
            )
            _run(
                ctrl.handle_event(
                    {
                        "event_id": "evt_zh",
                        "type": "new_game",
                        "payload": {"theme": "zh"},
                    },
                    seed=7,
                )
            )

            self.assertEqual(len(captured_standing), 3)
            self.assertIn("You are a CPU player", captured_standing[0])
            self.assertIn("Simplified Chinese", captured_standing[0])

    def test_standing_prompt_rules_flavors_voices_and_analysis_schema(self) -> None:
        zh_cpu = themes.load_theme("zh")["meta"]["default_cpus"][0]
        zh_prompt = rr.build_standing_prompt(zh_cpu, "zh")
        self.assertIn("GAME RULES (27-CARD DECK):", zh_prompt)
        self.assertIn("stowaway_eggs [锅]", zh_prompt)
        self.assertIn("cthulhu [辞职信]", zh_prompt)
        self.assertIn("Voice examples", zh_prompt)
        self.assertIn("up to 100 words", zh_prompt)

        for schema in (rr.MOVE_SCHEMA, rr.RLYEH_SCHEMA, rr.TILLINGHAST_SCHEMA):
            keys = list(schema["properties"].keys())
            self.assertEqual(keys[0], "analysis")
            self.assertEqual(sorted(keys)[0], "analysis")
            self.assertIn("analysis", schema["required"])

    def test_compact_view_unseen_by_val_and_current_round_log(self) -> None:
        state = engine.create_match({"theme": "zh"}, seed=19)
        engine.advance_until_input(state)
        view = engine.build_compact_cpu_view(state, "cpu-1")
        unseen = view["unseen_by_val"]
        self.assertEqual(set(unseen.keys()), {str(v) for v in range(9)})
        total_discards = sum(len(p["discards"]) for p in state["players"])
        my_hand_len = len(engine.get_player(state, "cpu-1")["hand"])
        self.assertEqual(sum(unseen.values()), 26 - total_discards - my_hand_len)

        state["public_log"].append({"seq": 99, "round": 0, "kind": "action", "actor": "human", "text": "OLD_ROUND_EVENT"})
        state["public_log"].append({"seq": 100, "round": state["round"], "kind": "banter", "actor": "cpu-1", "text": "BANTER_LINE"})
        state["public_log"].append({"seq": 101, "round": state["round"], "kind": "action", "actor": "cpu-2", "text": "MISSED_GUESS_4"})
        view2 = engine.build_compact_cpu_view(state, "cpu-1")
        self.assertNotIn("OLD_ROUND_EVENT", view2["recent_log"])
        self.assertNotIn("BANTER_LINE", view2["recent_log"])
        self.assertIn("MISSED_GUESS_4", view2["recent_log"])

    def test_enable_banter_off_omits_schema_flavor_voices_and_suppresses_logs(self) -> None:
        zh_cpu = themes.load_theme("zh")["meta"]["default_cpus"][0]
        quiet_prompt = rr.build_standing_prompt(zh_cpu, "zh", enable_banter=False)
        self.assertNotIn("Voice examples", quiet_prompt)
        self.assertNotIn("| Flavor:", quiet_prompt)
        self.assertIn("Banter is disabled", quiet_prompt)

        for phase in ("awaiting_move", "awaiting_rlyeh_decision", "awaiting_tillinghast_redistribute"):
            sch = rr.schema_for_phase(phase, enable_banter=False)
            self.assertNotIn("banter", sch["properties"])
            self.assertNotIn("banter", sch["required"])

        state = engine.create_match({"theme": "zh", "enable_banter": False}, seed=11)
        engine.advance_until_input(state)
        cur_id = state["players"][state["current_player_idx"]]["id"]
        legal = engine.compute_legal_moves(state, cur_id)[0]
        mv = {
            "card_id": legal["card_id"],
            "mode": legal["mode"],
            "target": legal["valid_targets"][0] if legal["valid_targets"] else None,
            "guess": legal["guess_options"][0] if legal["guess_options"] else None,
            "banter": "即使传了台词也不该显示",
        }
        res = engine.apply_move(state, cur_id, mv)
        self.assertTrue(res["ok"])
        self.assertEqual(engine.get_player(state, cur_id)["last_banter"], "")
        self.assertFalse(any(e["kind"] == "banter" for e in state["public_log"]))


if __name__ == "__main__":
    unittest.main()
