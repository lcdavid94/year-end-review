import copy
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest

import engine
from rl.encoding import (
    CURRENT,
    LEGACY,
    NUM_ACTIONS,
    NUM_CARDS,
    OBS_DIM,
    TABLE_SIZES,
    action_idx_to_move,
    choose_tillinghast_redistribution,
    encode_observation,
    layout_for_dims,
    legal_action_mask,
)
from rl import rule_policy
from rl.env import YearEndReviewEnv, heuristic_policy, random_legal_policy

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestRLEncodingAndEnv(unittest.TestCase):
    def test_observation_is_strictly_leak_proof(self) -> None:
        state1 = engine.create_match({"theme": "zh"}, seed=42)
        engine.advance_until_input(state1)

        # Mutate all opponents' hidden hands while keeping human's hand and public state identical
        state2 = copy.deepcopy(state1)
        state2["players"][1]["hand"] = ["cthulhu"]
        state2["players"][2]["hand"] = ["shoggoth"]
        state2["players"][3]["hand"] = ["the_dilettante"]

        obs1 = encode_observation(state1, "human")
        obs2 = encode_observation(state2, "human")
        self.assertEqual(len(obs1), OBS_DIM)
        self.assertEqual(obs1, obs2)

    def test_legal_action_mask_matches_engine_across_full_random_matches(self) -> None:
        rng = random.Random(123)
        env = YearEndReviewEnv(seed=123)
        for m in range(5):
            env.reset(seed=1000 + m)
            done = False
            steps = 0
            while not done and steps < 300:
                steps += 1
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                self.assertEqual(len(obs), OBS_DIM)
                self.assertEqual(len(mask), NUM_ACTIONS)
                legal_indices = [i for i, ok in enumerate(mask) if ok]
                self.assertGreater(len(legal_indices), 0)
                act = random_legal_policy(obs, mask, env.state, pid, rng=rng)
                done, _ = env.step(act)
            self.assertTrue(done)
            self.assertEqual(env.state["phase"], "match_over")

    def test_heuristic_beats_random_over_matches(self) -> None:
        rng = random.Random(77)
        env = YearEndReviewEnv(seed=77, table_sizes=(4,))
        wins = 0
        total = 40
        for i in range(total):
            env.reset(seed=5000 + i)
            done = False
            while not done:
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                if pid == "p1":
                    act = heuristic_policy(obs, mask, env.state, pid, rng=rng)
                else:
                    act = random_legal_policy(obs, mask, env.state, pid, rng=rng)
                done, _ = env.step(act)
            winners = (env.state.get("match_winner") or {}).get("ids") or []
            if "p1" in winners:
                wins += 1
        # 4-player random baseline is 25%; heuristic should clearly beat it
        self.assertGreater(wins / total, 0.35)

    def test_heuristic_policy_plays_exactly_the_rule_policy_move(self) -> None:
        """heuristic_policy is rl.rule_policy converted to action indices: every move it picks must be
        legal and convert back to the very move the rule policy chose."""
        env = YearEndReviewEnv(seed=11)
        checked = 0
        for i in range(12):
            env.reset(seed=900 + i)
            done = False
            while not done:
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                move = rule_policy.choose_move(env.state, pid, random.Random(checked))
                act = heuristic_policy(obs, mask, env.state, pid, rng=random.Random(checked))
                self.assertTrue(mask[act])
                if sum(mask) > 1:
                    self.assertEqual(rule_policy.move_to_action_idx(env.state, pid, move), act)
                    self.assertEqual(action_idx_to_move(env.state, pid, act), move)
                    checked += 1
                done, _ = env.step(act)
        self.assertGreater(checked, 100)

    def test_tillinghast_helper_produces_valid_assignment(self) -> None:
        state = engine.create_match({"theme": "zh"}, seed=9)
        state["players"][0]["discards"] = ["cultists"]
        state["players"][0]["hand"] = ["randall_tillinghast", "stowaway_eggs"]
        state["players"][1]["hand"] = ["the_dilettante"]
        state["players"][2]["hand"] = ["investigators"]
        state["players"][3]["hand"] = ["the_musician"]
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"

        res = engine.apply_move(state, "human", {"card_id": "randall_tillinghast", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertEqual(state["phase"], "awaiting_tillinghast_redistribute")

        mv = choose_tillinghast_redistribution(state, "human")
        res2 = engine.apply_move(state, "human", mv)
        self.assertTrue(res2["ok"], f"Tillinghast helper move rejected: {res2}")
        # Should keep the_dilettante (8) and give stowaway_eggs away!
        self.assertEqual(state["players"][0]["hand"], ["the_dilettante"])

    def test_private_notes_match_by_player_id_even_with_prefix_names(self) -> None:
        from rl.encoding import CARD_TO_IDX, NUM_CARDS

        cpus = [
            {"id": "cpu-1", "name": "CPU 1", "model": "nn_easy"},
            {"id": "cpu-2", "name": "CPU 10", "model": "nn_easy"},
            {"id": "cpu-3", "name": "CPU 100", "model": "nn_easy"},
        ]
        state = engine.create_match({"human_name": "You", "cpus": cpus}, seed=17)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["the_fed", "the_boxer"]
        state["players"][1]["hand"] = ["the_urchin"]
        state["players"][2]["hand"] = ["cthulhu"]
        state["players"][3]["hand"] = ["the_sailor"]

        # Peek at cpu-2 ("CPU 10") holding cthulhu — must NOT bleed into cpu-1 ("CPU 1")!
        res = engine.apply_move(state, "human", {"card_id": "the_fed", "mode": "sane", "target": "cpu-2"})
        self.assertTrue(res["ok"])
        notes = state["players"][0]["private_notes"]
        self.assertEqual(notes[-1]["cards"][0]["player_id"], "cpu-2")

        for layout in (CURRENT, LEGACY):
            obs = encode_observation(state, "human", layout)
            opponents = layout.max_seats - 1
            priv_block = obs[-opponents * NUM_CARDS :]
            vecs = [priv_block[k * NUM_CARDS : (k + 1) * NUM_CARDS] for k in range(opponents)]
            self.assertEqual(vecs[1][CARD_TO_IDX["cthulhu"]], 1.0)  # opponent 2 seats away = cpu-2
            self.assertEqual(sum(vecs[1]), 1.0)
            # Nothing known about anyone else, and nothing in the empty seats of the 6-seat layout.
            self.assertTrue(all(sum(v) == 0.0 for k, v in enumerate(vecs) if k != 1))


class TestVariableTableSizes(unittest.TestCase):
    def test_layouts_have_the_expected_shapes(self) -> None:
        self.assertEqual((LEGACY.obs_dim, LEGACY.num_actions), (220, 146))  # the original checkpoints
        self.assertEqual((CURRENT.max_seats, CURRENT.obs_dim, CURRENT.num_actions), (6, OBS_DIM, NUM_ACTIONS))
        self.assertIs(layout_for_dims(220, 146), LEGACY)
        self.assertIs(layout_for_dims(OBS_DIM, NUM_ACTIONS), CURRENT)
        with self.assertRaises(ValueError):
            layout_for_dims(100, 10)
        # Targets reach 5 seats away; the legacy table stops at 3.
        self.assertIn(("play", "the_boxer", "sane", 5, None), CURRENT.action_to_idx)
        self.assertNotIn(("play", "the_boxer", "sane", 4, None), LEGACY.action_to_idx)

    def test_observation_marks_used_seats_and_table_size(self) -> None:
        for n in TABLE_SIZES:
            seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": "rl"} for i in range(1, n + 1)]
            state = engine.create_match({"seats": seats}, seed=n)
            obs = encode_observation(state, "p1")
            block = CURRENT.seat_fields + NUM_CARDS
            in_use = [obs[19 + k * block] for k in range(CURRENT.max_seats)]
            self.assertEqual(in_use, [1.0] * n + [0.0] * (CURRENT.max_seats - n))
            size_onehot = obs[19 + CURRENT.max_seats * block + 5 : 19 + CURRENT.max_seats * block + 5 + len(TABLE_SIZES)]
            self.assertEqual(size_onehot, [1.0 if size == n else 0.0 for size in TABLE_SIZES])

    def test_env_plays_every_table_size_with_shuffled_seating(self) -> None:
        env = YearEndReviewEnv(seed=3)
        sizes, starters = set(), set()
        rng = random.Random(3)
        for i in range(40):
            env.reset(seed=700 + i)
            n = len(env.state["players"])
            sizes.add(n)
            self.assertEqual(sorted(env.player_ids), sorted(p["id"] for p in env.state["players"]))
            starters.add(env.current_player_id())
            obs, mask = env.observe()
            self.assertEqual((len(obs), len(mask)), (OBS_DIM, NUM_ACTIONS))
        self.assertEqual(sizes, set(TABLE_SIZES))
        self.assertGreater(len(starters), 1)
        # A full 6-player match with random moves: the mask always matches what the engine allows.
        env.reset(seed=1, table_size=6)
        done = False
        while not done:
            pid = env.current_player_id()
            obs, mask = env.observe(pid)
            self.assertGreater(sum(mask), 0)
            done, _ = env.step(random_legal_policy(obs, mask, env.state, pid, rng=rng))
        with self.assertRaises(ValueError):
            YearEndReviewEnv(table_sizes=(2,))

    def test_dealt_cards_do_not_depend_on_the_table_size(self) -> None:
        # Regression: picking the table size from the deck's own seed tied the set-aside card to the size
        # (3-player games only ever set aside 4 different cards).
        import collections

        env = YearEndReviewEnv(seed=0)
        aside: dict[int, set[str]] = collections.defaultdict(set)
        for s in range(600):
            state = env.reset(seed=s)
            aside[len(state["players"])].add(state["set_aside_card"])
        for n in TABLE_SIZES:
            self.assertGreaterEqual(len(aside[n]), 14, (n, sorted(aside[n])))

    def test_self_defeating_moves_are_recognised_and_blocked_only_when_avoidable(self) -> None:
        from rl.nn_agent import block_self_defeating

        seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": "rl"} for i in range(1, 6)]
        state = engine.create_match({"seats": seats}, seed=4)
        engine.advance_until_input(state)
        pid = state["players"][state["current_player_idx"]]["id"]
        me = engine.get_player(state, pid)
        bad = rule_policy.is_self_defeating

        me["hand"] = ["the_dilettante", "the_urchin"]
        self.assertTrue(bad(state, pid, {"card_id": "the_dilettante", "mode": "sane"}))
        self.assertFalse(bad(state, pid, {"card_id": "the_urchin", "mode": "sane"}))
        mask = legal_action_mask(state, pid)
        blocked = block_self_defeating(state, pid, mask, CURRENT)
        kept = [action_idx_to_move(state, pid, i)["card_id"] for i, ok in enumerate(blocked) if ok]
        self.assertEqual(set(kept), {"the_urchin"})

        me["hand"] = ["the_musician", "cthulhu"]
        self.assertTrue(bad(state, pid, {"card_id": "the_musician", "mode": "sane", "target": pid}))
        self.assertTrue(bad(state, pid, {"card_id": "cthulhu", "mode": "sane"}))
        me["discards"] = ["nightgaunt", "cultists"]  # two insane cards: insane 辞职信 now wins
        self.assertFalse(bad(state, pid, {"card_id": "cthulhu", "mode": "insane"}))

        me["elimination_immune"] = True  # after 老板的把柄 (insane) nothing can knock the player out
        me["hand"] = ["the_dilettante", "the_urchin"]
        self.assertFalse(bad(state, pid, {"card_id": "the_dilettante", "mode": "sane"}))
        mask = legal_action_mask(state, pid)
        self.assertEqual(block_self_defeating(state, pid, mask, CURRENT), mask)
        me["elimination_immune"] = False

        me["discards"] = []
        me["hand"] = ["the_dilettante", "stowaway_eggs"]  # nothing safe to play: leave the mask alone
        mask = legal_action_mask(state, pid)
        self.assertEqual(block_self_defeating(state, pid, mask, CURRENT), mask)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestPyTorchMLPAndPPO(unittest.TestCase):
    def test_model_forward_save_load_and_mini_ppo_step(self) -> None:
        import torch
        from rl.model import PolicyValueMLP
        from rl.train_ppo import collect_rollout, ppo_update

        model = PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=64)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch = collect_rollout(
            model,
            [],
            min_steps=64,
            gamma=0.99,
            gae_lambda=0.95,
            rng=random.Random(1),
            infer_device=torch.device("cpu"),
        )
        metrics = ppo_update(model, opt, batch, train_device=torch.device("cpu"), epochs=1, minibatch_size=32)
        self.assertIn("pi_loss", metrics)
        self.assertIn("vf_loss", metrics)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test_model.pt"
            model.save(ckpt, {"test": True})
            loaded = PolicyValueMLP.load(ckpt, device="cpu")
            env = YearEndReviewEnv(seed=5)
            env.reset(seed=5)
            obs, mask = env.observe()
            act, _, _ = loaded.act(obs, mask, device="cpu", greedy=True)
            self.assertTrue(mask[act])
            mv = action_idx_to_move(env.state, env.current_player_id(), act)
            self.assertIsInstance(mv, dict)

    def test_nn_agent_factory_drives_referee_controller(self) -> None:
        from game_session import GameSession
        from referee_runner import RefereeController
        from rl.model import PolicyValueMLP
        from rl.nn_agent import make_nn_agent_factory

        def _run(coro):
            try:
                while True:
                    coro.send(None)
            except StopIteration as stop:
                return stop.value

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=64).save(models_dir / "ppo.pt")

            session = GameSession()
            factory = make_nn_agent_factory(models_dir=models_dir)
            ctrl = RefereeController(
                agent_factory=factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
            cpus = [
                {"id": "cpu-1", "name": "张阿姨", "model": "nn_hard"},
                {"id": "cpu-2", "name": "李哥", "model": "nn_medium"},
                {"id": "cpu-3", "name": "赵总", "model": "nn_easy"},
            ]
            resp = _run(
                ctrl.handle_event(
                    {"type": "new_game", "payload": {"human_name": "老王", "cpus": cpus}},
                    seed=21,
                )
            )
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["awaiting"], "human")
            self.assertEqual(session.committed_state, ctrl.state)

    def test_nn_agent_plays_every_table_size_with_a_current_model_and_4p_with_a_legacy_one(self) -> None:
        import asyncio
        from rl.model import PolicyValueMLP
        from rl.nn_agent import DIFFICULTY_DEFAULTS, make_nn_agent_factory

        with tempfile.TemporaryDirectory() as tmp:
            for layout, sizes in ((CURRENT, TABLE_SIZES), (LEGACY, (3, 4))):
                models_dir = Path(tmp) / f"m{layout.max_seats}"
                PolicyValueMLP(layout.obs_dim, layout.num_actions, hidden_dim=32).save(models_dir / "ppo.pt")
                for difficulty in DIFFICULTY_DEFAULTS:
                    agent = make_nn_agent_factory(models_dir=models_dir, seed=1)("x", difficulty)
                    for n in sizes:
                        seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": "nn_hard"} for i in range(1, n + 1)]
                        state = engine.create_match({"seats": seats}, seed=n)
                        for _ in range(30):
                            engine.advance_until_input(state)
                            if state["phase"] not in ("awaiting_move", "awaiting_rlyeh_decision", "awaiting_tillinghast_redistribute"):
                                break
                            pid = state["players"][state["current_player_idx"]]["id"]
                            move = asyncio.run(agent(state, pid))
                            self.assertTrue(engine.apply_move(state, pid, move)["ok"], (layout, n, move))

    def test_per_size_evaluation_reports_every_table_size(self) -> None:
        from rl.model import PolicyValueMLP
        from rl.train_ppo import evaluate_by_table_size, format_eval

        results = evaluate_by_table_size(PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=32), num_matches=1)
        self.assertEqual(set(results), set(TABLE_SIZES))
        self.assertTrue(all(set(r) == {"random", "heuristic"} for r in results.values()))
        self.assertEqual(len(format_eval(results).splitlines()), len(TABLE_SIZES))

    def test_long_run_checkpoints_eval_log_and_comparison(self) -> None:
        import json
        from rl.compare_checkpoints import compare, format_table
        from rl.model import PolicyValueMLP
        from rl.train_ppo import train

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            train(iterations=2, steps_per_iter=64, hidden_dim=16, save_dir=run, eval_every=100, eval_matches=1,
                  checkpoint_every=1, force_cpu=True)
            ckpts = sorted(run.glob("ckpt_iter*.pt"))
            self.assertEqual([c.name for c in ckpts], ["ckpt_iter0001.pt", "ckpt_iter0002.pt"])
            log = [json.loads(line) for line in (run / "eval_log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([entry["iteration"] for entry in log], [1, 2])
            self.assertEqual(set(log[0]["win_rates"]), {str(n) for n in TABLE_SIZES})

            legacy = Path(tmp) / "legacy.pt"
            PolicyValueMLP(LEGACY.obs_dim, LEGACY.num_actions, hidden_dim=16).save(legacy)
            results = compare([*ckpts, legacy], matches=1, workers=1)
            self.assertEqual(set(results[str(ckpts[0])]), set(TABLE_SIZES))
            self.assertEqual(set(results[str(legacy)]), {3, 4})  # the 4-seat layout only plays what it covers
            # Same seeds: the same model twice gives the same numbers.
            again = compare([ckpts[0]], matches=1, workers=1)
            self.assertEqual(again[str(ckpts[0])], results[str(ckpts[0])])
            table = format_table(results, TABLE_SIZES, 1)
            self.assertIn("ckpt_iter0002.pt", table)
            self.assertIn("6p", table)

    def test_shipped_model_loads_with_weights_only_true_and_covers_six_seats(self) -> None:
        from rl.model import PolicyValueMLP
        from rl.nn_agent import MODEL_FILE, MODELS_DIR

        ckpt = MODELS_DIR / MODEL_FILE
        if not ckpt.exists():
            self.skipTest(f"{ckpt} not present")
        model = PolicyValueMLP.load(ckpt, device="cpu")
        self.assertIs(layout_for_dims(model.obs_dim, model.num_actions), CURRENT)

    def test_play_styles_random_moves_block_and_greedy(self) -> None:
        import random
        from rl.model import PolicyValueMLP
        from rl.nn_agent import PlayStyle, choose_action

        net = PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=16)
        all_random_blocked = PlayStyle(random_move_share=1.0, block_self_defeating=True)
        checked = 0
        for seed in range(40):
            seats = [{"id": f"p{i}", "name": f"P{i}", "is_human": False, "model": "nn_hard"} for i in range(1, 5)]
            state = engine.create_match({"seats": seats}, seed=seed)
            engine.advance_until_input(state)
            if state["phase"] != "awaiting_move":
                continue
            pid = state["players"][state["current_player_idx"]]["id"]
            moves = [action_idx_to_move(state, pid, i, CURRENT)
                     for i, ok in enumerate(legal_action_mask(state, pid, CURRENT)) if ok]
            has_safe = any(not rule_policy.is_self_defeating(state, pid, m) for m in moves)
            rng = random.Random(seed)
            for _ in range(10):
                move = choose_action(net, CURRENT, state, pid, all_random_blocked, rng)
                self.assertIn(move, moves)
                if has_safe:
                    self.assertFalse(rule_policy.is_self_defeating(state, pid, move))
                    checked += 1
            greedy = [choose_action(net, CURRENT, state, pid, PlayStyle(greedy=True), random.Random(s)) for s in range(3)]
            self.assertTrue(all(m == greedy[0] for m in greedy))
        self.assertGreater(checked, 0)

    def test_difficulty_calibration_reports_each_style(self) -> None:
        from rl.calibrate_difficulty import calibrate, format_results, parse_style
        from rl.model import PolicyValueMLP
        from rl.nn_agent import PlayStyle

        self.assertEqual(parse_style("t1.5,r0.3,b"),
                         PlayStyle(temperature=1.5, random_move_share=0.3, block_self_defeating=True))
        self.assertEqual(parse_style("greedy"), PlayStyle(greedy=True))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.pt"
            PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=16).save(path)
            styles = {"g": PlayStyle(greedy=True), "r": PlayStyle(random_move_share=0.5, block_self_defeating=True)}
            results = calibrate(styles, model_path=path, matches=1, workers=1)
            self.assertEqual({n: set(r) for n, r in results.items()}, {"g": set(TABLE_SIZES), "r": set(TABLE_SIZES)})
            self.assertTrue(all(moves > 0 for r in results.values() for _, moves, _ in r.values()))
            self.assertEqual(results, calibrate(styles, model_path=path, matches=1, workers=1))  # reproducible
            self.assertIn("self-KO", format_results(results, TABLE_SIZES, 1))


if __name__ == "__main__":
    unittest.main()
