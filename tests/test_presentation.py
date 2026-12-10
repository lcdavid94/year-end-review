import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine
import presentation
import themes


class TestPresentationDialogs(unittest.TestCase):
    def _insane_deep_one_state(self, target_immune: bool = False) -> dict:
        state = engine.create_match({}, seed=7)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        human, cpu1 = state["players"][0], state["players"][1]
        human["discards"] = ["cultists"]  # Insane, so the Insane mode is available
        human["hand"] = ["deep_one", "the_urchin"]
        cpu1["hand"] = ["the_boxer"]
        cpu1["discards"] = []  # Sane target
        cpu1["elimination_immune"] = target_immune
        return state

    def _dialogs(self, beats: list) -> list:
        return [pres.get("seat_dialogs") for _, pres, _, _ in beats if pres.get("seat_dialogs")]

    def test_insane_deep_one_shows_ask_and_eliminated_bubbles(self) -> None:
        state = self._insane_deep_one_state()
        pre = copy.deepcopy(state)
        res = engine.apply_move(state, "human", {"card_id": "deep_one", "mode": "insane", "target": "cpu-1"})
        self.assertTrue(res["ok"], res)
        self.assertFalse(state["players"][1]["active"])

        dialogs = self._dialogs(presentation.project_move_beats(pre, state, res["events"]))
        self.assertIn({"human": {"kind": "ask", "text": themes.t("zh", "bubble_deep_one")}}, dialogs)
        self.assertIn({"cpu-1": {"kind": "yes", "text": themes.t("zh", "bubble_deep_one_out")}}, dialogs)

    def test_insane_deep_one_on_immune_target_shows_immune_bubble(self) -> None:
        state = self._insane_deep_one_state(target_immune=True)
        pre = copy.deepcopy(state)
        res = engine.apply_move(state, "human", {"card_id": "deep_one", "mode": "insane", "target": "cpu-1"})
        self.assertTrue(res["ok"], res)
        self.assertTrue(state["players"][1]["active"])

        dialogs = self._dialogs(presentation.project_move_beats(pre, state, res["events"]))
        self.assertIn({"cpu-1": {"kind": "secret", "text": themes.t("zh", "bubble_immune")}}, dialogs)


if __name__ == "__main__":
    unittest.main()
