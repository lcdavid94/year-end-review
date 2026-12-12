import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine


class TestYearEndReviewEngine(unittest.TestCase):
    def make_state(self, seed=42):
        return engine.create_match({}, seed=seed)

    def test_exact_27_card_deck_composition(self):
        total = sum(c["count"] for c in engine.load_card_catalog().values())
        self.assertEqual(total, 27)
        state = self.make_state()
        # 27 total: 1 Stowaway Eggs set aside + 1 facedown set-aside + 4 dealt + 21 in deck
        self.assertEqual(len(state["deck"]), 21)
        self.assertIsNotNone(state["set_aside_card"])
        self.assertTrue(state["stowaway_eggs_available"])

    def test_privacy_view_never_leaks_cpu_hands(self):
        state = self.make_state()
        engine.start_turn(state)
        view = engine.build_player_view(state, "human")
        for p in view["players"]:
            if p["id"] == "human":
                self.assertIn("hand", p)
                self.assertEqual(len(p["hand"]), 2)
            else:
                self.assertNotIn("hand", p)
                self.assertEqual(p["hand_count"], 1)

    def test_tommy_gun_no_effects_even_on_dilettante_or_cthulhu(self):
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["hand"] = ["tommy_gun", "investigators"]
        state["deck"].extend(["cthulhu", "the_dilettante"])
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "tommy_gun", "mode": "sane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertTrue(p1["active"])  # Neither Dilettante nor Cthulhu eliminates via Tommy Gun!
        self.assertEqual(p1["discards"], ["the_dilettante", "cthulhu"])

    def test_rlyeh_sane_matches_tommy_gun(self):
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["hand"] = ["rlyeh", "investigators"]
        state["deck"].extend(["the_fed", "the_boxer"])
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "rlyeh", "mode": "sane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertEqual(p1["discards"], ["the_boxer", "the_fed"])
        self.assertFalse(state["deck_face_up"])

    def test_rlyeh_flips_deck_upside_down_and_triggers_before_sanity_check(self):
        state = self.make_state()
        p0 = state["players"][0]
        p0["discards"] = ["cultists"]  # Already insane
        p0["hand"] = ["rlyeh", "the_dilettante"]
        bottom_card = state["deck"][0]
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "rlyeh", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertTrue(state["deck_face_up"])
        self.assertEqual(state["deck"][-1], bottom_card)  # Bottom became top!
        self.assertEqual(state["rlyeh_owner"], "human")

        # Next human turn: put Other World cards on top so Sanity Check WOULD kill them,
        # but R'lyeh triggers BEFORE Sanity Check!
        state["current_player_idx"] = 0
        state["phase"] = "turn_start"
        state["deck"].extend(["cthulhu", "shoggoth"])
        res2 = engine.start_turn(state)
        self.assertEqual(res2["phase"], "awaiting_rlyeh_decision")
        self.assertTrue(p0["active"])

        res3 = engine.apply_move(state, "human", {"end_round": True})
        self.assertTrue(res3["ok"])
        self.assertEqual(state["phase"], "round_over")

    def test_stowaway_eggs_play_eliminates_but_discard_does_not(self):
        # Discarding Stowaway Eggs via The Musician does NOT eliminate!
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["hand"] = ["the_musician", "investigators"]
        p1["hand"] = ["stowaway_eggs"]
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "the_musician", "mode": "sane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertTrue(p1["active"])
        self.assertIn("stowaway_eggs", p1["discards"])

        # Playing Stowaway Eggs DOES eliminate!
        state2 = self.make_state()
        p0b = state2["players"][0]
        p0b["hand"] = ["stowaway_eggs", "investigators"]
        state2["phase"] = "awaiting_move"
        res2 = engine.apply_move(state2, "human", {"card_id": "stowaway_eggs", "mode": "sane"})
        self.assertTrue(res2["ok"])
        self.assertFalse(p0b["active"])

    def test_cultists_insane_checks_1_then_guess(self):
        # Case A: target holds a 1 -> eliminated even if guess was 5!
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["discards"] = ["rlyeh"]
        p0["hand"] = ["cultists", "the_fed"]
        p1["hand"] = ["investigators"]  # Value 1
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "cultists", "mode": "insane", "target": "cpu-1", "guess": 5})
        self.assertTrue(res["ok"])
        self.assertFalse(p1["active"])

        # Case B: target holds 5 -> eliminated by the non-1 guess!
        state2 = self.make_state()
        p0b, p1b = state2["players"][0], state2["players"][1]
        p0b["discards"] = ["rlyeh"]
        p0b["hand"] = ["cultists", "the_fed"]
        p1b["hand"] = ["the_musician"]  # Value 5
        state2["phase"] = "awaiting_move"
        res2 = engine.apply_move(state2, "human", {"card_id": "cultists", "mode": "insane", "target": "cpu-1", "guess": 5})
        self.assertTrue(res2["ok"])
        self.assertFalse(p1b["active"])

    def test_nightgaunt_insane_grants_full_extra_turn_and_counts_for_cthulhu(self):
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["discards"] = ["cultists"]  # 1 Other World card before playing Nightgaunt
        p0["hand"] = ["nightgaunt", "cthulhu"]
        p1["hand"] = ["the_boxer"]
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "nightgaunt", "mode": "insane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertEqual(state["phase"], "awaiting_move")
        self.assertEqual(state["current_player_idx"], 0)
        self.assertEqual(len(p0["hand"]), 2)
        # Now p0 has 2 Other World cards in discard (cultists + nightgaunt) -> Cthulhu wins match!
        res2 = engine.apply_move(state, "human", {"card_id": "cthulhu", "mode": "insane"})
        self.assertTrue(res2["ok"])
        self.assertEqual(state["phase"], "match_over")
        self.assertEqual(state["match_winner"]["ids"], ["human"])

    def test_deep_one_insane_only_targets_sane_players(self):
        state = self.make_state()
        p0, p1, p2, p3 = state["players"]
        p0["discards"] = ["rlyeh"]
        p0["hand"] = ["deep_one", "the_fed"]
        p1["discards"] = []           # Sane -> valid!
        p2["discards"] = ["cultists"] # Insane -> NOT valid!
        p3["discards"] = ["shoggoth"] # Insane -> NOT valid!
        state["phase"] = "awaiting_move"
        legal = engine.compute_legal_moves(state, "human")
        deep_insane = [m for m in legal if m["card_id"] == "deep_one" and m["mode"] == "insane"][0]
        self.assertEqual(deep_insane["valid_targets"], ["cpu-1"])
        res = engine.apply_move(state, "human", {"card_id": "deep_one", "mode": "insane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertFalse(p1["active"])

    def test_necronomicon_insane_prevents_all_eliminations_including_sanity_check_and_dilettante(self):
        state = self.make_state()
        p0 = state["players"][0]
        p0["discards"] = ["rlyeh"]
        p0["hand"] = ["necronomicon", "the_dilettante"]
        state["phase"] = "awaiting_move"
        engine.apply_move(state, "human", {"card_id": "necronomicon", "mode": "insane"})
        self.assertTrue(p0["elimination_immune"])

        # Sanity check with Other World cards on top -> still survives!
        state["current_player_idx"] = 0
        state["phase"] = "turn_start"
        state["deck"].extend(["the_fed", "cthulhu", "shoggoth"])
        res = engine.start_turn(state)
        self.assertTrue(res["ok"])
        self.assertTrue(p0["active"])
        self.assertEqual(state["phase"], "awaiting_move")

        # Playing The Dilettante -> STILL survives!
        res2 = engine.apply_move(state, "human", {"card_id": "the_dilettante", "mode": "sane"})
        self.assertTrue(res2["ok"])
        self.assertTrue(p0["active"])

    def test_stowaway_insane_steals_hand_gives_eggs_and_plays_followup(self):
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["discards"] = ["cultists"]
        p0["hand"] = ["stowaway", "investigators"]
        p1["hand"] = ["the_sailor"]
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "stowaway", "mode": "insane", "target": "cpu-1"})
        self.assertTrue(res["ok"])
        self.assertEqual(p1["hand"], ["stowaway_eggs"])
        self.assertFalse(state["stowaway_eggs_available"])
        self.assertEqual(sorted(p0["hand"]), ["investigators", "the_sailor"])
        self.assertEqual(state["phase"], "awaiting_move")
        self.assertEqual(state["current_player_idx"], 0)

    def test_randall_tillinghast_insane_collects_even_protected_and_redistributes(self):
        state = self.make_state()
        p0, p1, p2, p3 = state["players"]
        p0["discards"] = ["cultists"]
        p0["hand"] = ["randall_tillinghast", "investigators"]
        p1["hand"] = ["the_dilettante"]
        p1["protected"] = True  # Even protected players are affected by all-player Randall Tillinghast!
        p2["hand"] = ["the_fed"]
        p3["active"] = False
        state["phase"] = "awaiting_move"
        res = engine.apply_move(state, "human", {"card_id": "randall_tillinghast", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertEqual(state["phase"], "awaiting_tillinghast_redistribute")
        # Keep the_dilettante, give investigators to cpu-1 and the_fed to cpu-2
        res2 = engine.apply_move(
            state,
            "human",
            {"assignments": {"cpu-1": "investigators", "cpu-2": "the_fed"}},
        )
        self.assertTrue(res2["ok"])
        self.assertEqual(p0["hand"], ["the_dilettante"])
        self.assertEqual(p1["hand"], ["investigators"])
        self.assertEqual(p2["hand"], ["the_fed"])

    def test_forced_7_with_5_or_higher_and_shoggoth_insane_round_win(self):
        # Forced play of 7 with 8 (The Dilettante)
        state = self.make_state()
        p0 = state["players"][0]
        p0["discards"] = ["cultists"]
        p0["hand"] = ["shoggoth", "the_dilettante"]
        state["phase"] = "awaiting_move"
        legal = engine.compute_legal_moves(state, "human")
        self.assertTrue(all(m["card_id"] == "shoggoth" for m in legal))

        # Playing Shoggoth Insane while holding 5+ immediately wins the round!
        res = engine.apply_move(state, "human", {"card_id": "shoggoth", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertEqual(state["phase"], "round_over")
        self.assertEqual(state["round_result"]["winner_ids"], ["human"])

        # Holding BOTH The Entertainer and Shoggoth allows choosing either
        state2 = self.make_state()
        p0b = state2["players"][0]
        p0b["hand"] = ["the_entertainer", "shoggoth"]
        state2["phase"] = "awaiting_move"
        legal2 = engine.compute_legal_moves(state2, "human")
        self.assertEqual({m["card_id"] for m in legal2}, {"the_entertainer", "shoggoth"})

    def test_step_response_reports_awaiting_cpu(self):
        state = self.make_state()
        engine.advance_until_input(state)
        p0 = state["players"][0]
        p0["hand"] = ["the_urchin", "investigators"]
        res = engine.apply_move(state, "human", {"card_id": "the_urchin", "mode": "sane"})
        self.assertTrue(res["ok"])
        engine.advance_until_input(state)
        step_resp = engine._build_step_response(state)
        self.assertEqual(step_resp["awaiting"], "cpu")
        self.assertEqual(step_resp["current_player_id"], "cpu-1")

    def test_showdown_tie_shares_victory_regardless_of_discards(self) -> None:
        state = engine.create_match({}, seed=1)
        # Both human (Sane, low discards) and cpu-1 (Insane, high discards) hold a 5
        state["players"][0]["hand"] = ["the_musician"]
        state["players"][0]["discards"] = ["investigators"]
        state["players"][1]["hand"] = ["stowaway"]
        state["players"][1]["discards"] = ["shoggoth", "the_sailor"]
        state["players"][2]["active"] = False
        state["players"][3]["active"] = False

        res = engine.resolve_round_end(state, "Showdown tie test")
        self.assertEqual(set(res["winner_ids"]), {"human", "cpu-1"})
        self.assertEqual(state["players"][0]["sane_tokens"], 1)
        self.assertEqual(state["players"][1]["insane_tokens"], 1)

    def test_sanity_check_stop_on_insane_default_and_all_at_once(self):
        # Default (one_by_one / stop_on_insane=True): stops immediately when 1st card is Other World
        state = engine.create_match({}, seed=42)
        self.assertTrue(state["sanity_check_stop_on_insane"])
        p0 = state["players"][0]
        p0["discards"] = ["cultists", "rlyeh", "shoggoth"]  # 3 Other World cards -> up to 3 checks
        before_deck = len(state["deck"])
        state["deck"].extend(["the_fed", "the_boxer", "deep_one"])  # Top card is deep_one (Other World!)
        res = engine.start_turn(state)
        self.assertTrue(res["eliminated_on_sanity_check"])
        self.assertEqual(res["sanity_check"]["flipped"], ["deep_one"])  # Stopped after 1 card!
        self.assertEqual(len(state["deck"]), before_deck + 2)  # Other 2 cards untouched!

        # Optional (stop_on_insane=False): reveals all 3 cards even if 1st is Other World
        state2 = engine.create_match({"sanity_check_stop_on_insane": False}, seed=42)
        p0b = state2["players"][0]
        p0b["discards"] = ["cultists", "rlyeh", "shoggoth"]
        before_deck2 = len(state2["deck"])
        state2["deck"].extend(["the_fed", "the_boxer", "deep_one"])
        res2 = engine.start_turn(state2)
        self.assertTrue(res2["eliminated_on_sanity_check"])
        self.assertEqual(res2["sanity_check"]["flipped"], ["deep_one", "the_boxer", "the_fed"])
        self.assertEqual(len(state2["deck"]), before_deck2)

    def test_empty_hand_player_excluded_from_targets_and_tillinghast(self):
        state = engine.create_match({}, seed=10)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["discards"] = ["cultists"]
        state["players"][0]["hand"] = ["randall_tillinghast", "investigators"]
        state["players"][1]["hand"] = []  # active but empty hand (e.g., post-Stowaway empty deck)
        state["players"][2]["active"] = False
        state["players"][3]["active"] = False

        # Empty-handed cpu-1 must not be offered as a valid target for Investigators
        legal = engine.compute_legal_moves(state, "human")
        inv_moves = [m for m in legal if m["card_id"] == "investigators"]
        self.assertEqual(inv_moves[0]["valid_targets"], [])

        # Insane Tillinghast skips empty-handed cpu-1 instead of crashing on hand[0]
        res = engine.apply_move(state, "human", {"card_id": "randall_tillinghast", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertNotEqual(state["phase"], "awaiting_tillinghast_redistribute")

    def test_invalid_guess_values_rejected_without_raising(self):
        import copy

        state = engine.create_match({}, seed=15)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["investigators", "the_fed"]
        state["players"][1]["hand"] = ["the_boxer"]
        snapshot = copy.deepcopy(state)

        for bad_guess in ("abc", None, True, False, 1, 99, 5.7, 2.5):
            res = engine.apply_move(
                state,
                "human",
                {"card_id": "investigators", "mode": "sane", "target": "cpu-1", "guess": bad_guess},
            )
            self.assertFalse(res["ok"], f"Expected guess={bad_guess!r} to be rejected")
            self.assertEqual(state["players"][0]["hand"], snapshot["players"][0]["hand"])
            self.assertEqual(state["phase"], snapshot["phase"])

    def test_reproducible_seeding_across_multiple_rounds(self):
        s1 = engine.create_match({}, seed=2025)
        s2 = engine.create_match({}, seed=2025)
        for _ in range(3):
            self.assertEqual(s1["deck"], s2["deck"])
            self.assertEqual(s1["set_aside_card"], s2["set_aside_card"])
            engine.start_new_round(s1)
            engine.start_new_round(s2)

    def test_seating_options_shuffle_order_and_pick_starter(self):
        seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": i == 1, "model": "nn_easy"} for i in range(1, 5)]
        plain = engine.create_match({"seats": seats}, seed=3)
        self.assertEqual([p["id"] for p in plain["players"]], ["p1", "p2", "p3", "p4"])
        self.assertEqual(plain["current_player_idx"], 0)
        self.assertFalse(any("出牌顺序" in e["text"] for e in plain["public_log"]))

        orders, starters = set(), set()
        for seed in range(40):
            cfg = {"seats": seats, "shuffle_seats": True, "random_start": True}
            state = engine.create_match(cfg, seed=seed)
            again = engine.create_match(cfg, seed=seed)
            ids = tuple(p["id"] for p in state["players"])
            self.assertEqual(sorted(ids), ["p1", "p2", "p3", "p4"])
            self.assertEqual(ids, tuple(p["id"] for p in again["players"]))
            self.assertEqual(state["current_player_idx"], again["current_player_idx"])
            self.assertEqual(state["current_player_idx"], state["starting_player_idx"])
            # Seating has its own random stream: the seeded deck is the same as without it.
            self.assertEqual(state["deck"], engine.create_match({"seats": seats}, seed=seed)["deck"])
            starter = state["players"][state["current_player_idx"]]
            self.assertIn(starter["name"], state["status_banner"])
            orders.add(ids)
            starters.add(starter["id"])
        self.assertGreater(len(orders), 1)
        self.assertEqual(starters, {"p1", "p2", "p3", "p4"})

    def test_integral_float_guess_is_still_accepted(self):
        state = engine.create_match({}, seed=15)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["investigators", "the_fed"]
        state["players"][1]["hand"] = ["the_boxer"]
        res = engine.apply_move(
            state,
            "human",
            {"card_id": "investigators", "mode": "sane", "target": "cpu-1", "guess": 3.0},
        )
        self.assertTrue(res["ok"], res)
        self.assertFalse(state["players"][1]["active"])

    def test_stowaway_note_only_records_eggs_when_actually_given(self):
        # Eggs available: the note reveals the eggs in the target's hand.
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["discards"] = ["cultists"]
        p0["hand"] = ["stowaway", "investigators"]
        p1["hand"] = ["the_sailor"]
        state["phase"] = "awaiting_move"
        self.assertTrue(engine.apply_move(state, "human", {"card_id": "stowaway", "mode": "insane", "target": "cpu-1"})["ok"])
        refs = p0["private_notes"][-1]["cards"]
        self.assertIn(("stowaway_eggs", "cpu-1"), [(r["id"], r.get("player_id")) for r in refs])

        # Eggs already used: the target redraws a hidden card, so no eggs ref may be recorded.
        state = self.make_state()
        p0, p1 = state["players"][0], state["players"][1]
        p0["discards"] = ["cultists"]
        p0["hand"] = ["stowaway", "investigators"]
        p1["hand"] = ["the_sailor"]
        state["stowaway_eggs_available"] = False
        state["phase"] = "awaiting_move"
        self.assertTrue(engine.apply_move(state, "human", {"card_id": "stowaway", "mode": "insane", "target": "cpu-1"})["ok"])
        self.assertNotIn("stowaway_eggs", p1["hand"])
        refs = p0["private_notes"][-1]["cards"]
        self.assertEqual([r["id"] for r in refs], ["the_sailor"])
        self.assertNotIn("cpu-1", [r.get("player_id") for r in refs])


if __name__ == "__main__":
    unittest.main()
