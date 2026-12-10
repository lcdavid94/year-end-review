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
        self.assertNotIn("themes", view_zh)
        self.assertNotIn("catalog", view_zh)
        self.assertEqual(themes.get_catalog("zh")["cthulhu"]["name"], "辞职信")
        self.assertEqual(st_zh["players"][0]["name"], "老王")
        self.assertEqual(st_zh["players"][1]["name"], "张阿姨")
        self.assertIn("第 1 局开始", st_zh["public_log"][0]["text"])

    def test_normalize_theme_rejects_path_traversal(self) -> None:
        self.assertEqual(themes.normalize_theme("../state/game_state"), "zh")
        self.assertEqual(themes.normalize_theme("nonexistent"), "zh")
        self.assertEqual(themes.normalize_theme("zh"), "zh")


if __name__ == "__main__":
    unittest.main()
