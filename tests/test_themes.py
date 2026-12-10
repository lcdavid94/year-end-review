import unittest

import engine
import themes


class TestThemeAndCatalog(unittest.TestCase):
    def test_zh_theme_completeness_and_27_cards(self) -> None:
        zh = themes.load_theme("zh")
        self.assertEqual(zh["id"], "zh")
        self.assertEqual(sum(c["count"] for c in zh["cards"]), 27)
        for c in zh["cards"]:
            self.assertTrue(c.get("name"), f"Missing name in card {c['id']}")
            self.assertNotIn("flavor", c)
        self.assertNotIn("referee", zh)
        for cpu in zh["meta"]["default_cpus"]:
            self.assertEqual(cpu["model"], "nn_easy")
            self.assertNotIn("personality", cpu)
            self.assertNotIn("voice_examples", cpu)

    def test_engine_uses_chinese_logs_and_catalog(self) -> None:
        st_zh = engine.create_match({}, seed=12)
        engine.advance_until_input(st_zh)
        view_zh = engine.build_player_view(st_zh, "human")
        self.assertEqual(view_zh["theme"], "zh")
        self.assertEqual(view_zh["catalog"]["cthulhu"]["name"], "辞职信")
        self.assertEqual(st_zh["players"][0]["name"], "老王")
        self.assertEqual(st_zh["players"][1]["name"], "张阿姨")
        self.assertIn("第 1 局开始", st_zh["public_log"][0]["text"])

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
        state["public_log"].append({"seq": 101, "round": state["round"], "kind": "action", "actor": "cpu-2", "text": "MISSED_GUESS_4"})
        view2 = engine.build_compact_cpu_view(state, "cpu-1")
        self.assertNotIn("OLD_ROUND_EVENT", view2["recent_log"])
        self.assertIn("MISSED_GUESS_4", view2["recent_log"])

    def test_normalize_theme_rejects_path_traversal(self) -> None:
        self.assertEqual(themes.normalize_theme("../state/game_state"), "zh")
        self.assertEqual(themes.normalize_theme("nonexistent"), "zh")
        self.assertEqual(themes.normalize_theme("zh"), "zh")


if __name__ == "__main__":
    unittest.main()
